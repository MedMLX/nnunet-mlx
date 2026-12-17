"""Run native training and resume from the last committed epoch."""

from __future__ import annotations

import fcntl
from collections.abc import Callable, Mapping
from contextlib import ExitStack, closing
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from statistics import fmean
from time import perf_counter
from typing import TYPE_CHECKING, Literal, TypedDict
from uuid import uuid4

from nnunet_mlx.contracts import (
    parse_boolean,
    parse_integer,
    parse_mapping,
    parse_number,
    parse_sequence,
    parse_string,
)
from nnunet_mlx.data.labels import parse_dataset_label_semantics
from nnunet_mlx.errors import ContractError
from nnunet_mlx.model.factory import build_model_from_plans, network_spec_from_plans
from nnunet_mlx.model.metadata import model_input_channel_count
from nnunet_mlx.plans import PlansContract, read_json_object
from nnunet_mlx.runtime import import_mlx, runtime_info, validate_inference_execution
from nnunet_mlx.storage.checkpoint import load_inference_checkpoint
from nnunet_mlx.storage.filesystem import write_new_directory
from nnunet_mlx.training.data import PatchSampler, PreparedDataset

if TYPE_CHECKING:
    from mlx.optimizers import AdamW

    from nnunet_mlx.model.network import Network
    from nnunet_mlx.storage.checkpoint import InferenceCheckpointState
    from nnunet_mlx.training.checkpoint import History
    from nnunet_mlx.training.step import TrainingStep

type Precision = Literal["float32", "bfloat16"]

_RUN_SCHEMA = "nnunet-mlx.training-run.v1"
_CHECKPOINT = "training.safetensors"


class TrainingOverrides(TypedDict, total=False):
    """Options that remain fixed across restarts of a run."""

    batch_size: int
    steps_per_epoch: int
    validate_every: int
    seed: int
    learning_rate: float
    precision: Precision
    recompute: bool
    recompute_stages: int
    augment: bool
    spatial_augment: bool
    focus_label: int
    best_label: int
    cosine_lr: bool
    compile_step: bool


@dataclass(frozen=True, slots=True)
class TrainingSettings:
    batch_size: int
    steps_per_epoch: int
    validate_every: int
    seed: int
    learning_rate: float
    precision: Precision
    recompute: bool
    augment: bool
    compile_step: bool
    recompute_stages: int
    spatial_augment: bool
    focus_label: int | None
    best_label: int | None
    balanced_ce: bool
    cosine_lr: bool

    @classmethod
    def from_payload(cls, payload: Mapping[str, object]) -> TrainingSettings:
        batch = _positive_int(payload.get("batch_size"), name="batch_size")
        steps = _positive_int(payload.get("steps_per_epoch"), name="steps_per_epoch")
        validate_every = _positive_int(payload.get("validate_every"), name="validate_every")
        seed = parse_integer(payload.get("seed"), name="seed")
        if not 0 <= seed < 2**64:
            raise ContractError("seed must fit in uint64")
        rate = parse_number(payload.get("learning_rate"), name="learning_rate")
        if rate <= 0:
            raise ContractError("learning_rate must be positive")
        precision = payload.get("precision")
        if precision not in ("float32", "bfloat16"):
            raise ContractError("precision must be float32 or bfloat16")
        recompute = parse_boolean(payload.get("recompute"), name="recompute")
        stages = parse_integer(payload.get("recompute_stages", 0), name="recompute_stages")
        if stages < 0 or (recompute and stages):
            raise ContractError("choose full recomputation or a nonnegative recompute_stages count")
        augment = parse_boolean(payload.get("augment"), name="augment")
        spatial = parse_boolean(payload.get("spatial_augment", False), name="spatial_augment")
        if spatial and not augment:
            raise ContractError("spatial augmentation requires augmentation to be enabled")
        focus = payload.get("focus_label")
        best_label = payload.get("best_label")
        return cls(
            batch,
            steps,
            validate_every,
            seed,
            rate,
            precision,
            recompute,
            augment,
            parse_boolean(payload.get("compile_step"), name="compile_step"),
            stages,
            spatial,
            None if focus is None else _positive_int(focus, name="focus_label"),
            None if best_label is None else _positive_int(best_label, name="best_label"),
            parse_boolean(payload.get("balanced_ce", False), name="balanced_ce"),
            parse_boolean(payload.get("cosine_lr", False), name="cosine_lr"),
        )


def train_model(
    prepared_folder: PreparedDataset | str | Path,
    destination: str | Path,
    *,
    epochs: int | None = None,
    options: TrainingOverrides | None = None,
    resume: bool = False,
    initialize_from: str | Path | None = None,
    progress: Callable[[Mapping[str, object]], None] | None = None,
    stop_requested: Callable[[], bool] | None = None,
) -> Path:
    """Train on Metal and return the final inference checkpoint directory.

    Pass a prepared dataset or its folder, and a total epoch target that
    includes completed epochs when resuming.
    A new run can start from a compatible checkpoint or model folder.
    The progress callback receives the metrics after each epoch is committed.
    When ``stop_requested`` returns true before or after an epoch, training
    stops cleanly after the last committed epoch.
    """
    overrides = dict(options or {})
    if unknown := overrides.keys() - TrainingOverrides.__optional_keys__:
        raise ContractError(f"unknown training options: {', '.join(sorted(unknown))}")
    runtime = runtime_info()
    from nnunet_mlx.training.checkpoint import save_training_state, write_training_json

    data = (
        prepared_folder
        if isinstance(prepared_folder, PreparedDataset)
        else PreparedDataset.load(prepared_folder)
    )
    destination = Path(destination)
    with ExitStack() as run_lock:
        if resume:
            if initialize_from is not None:
                raise ContractError("initialize_from starts a new run")
            if not (destination / "training.json").is_file():
                raise ContractError(f"no training run to resume at {destination}")
            _lock_run(run_lock, destination)
            return _resume_training(
                destination,
                data,
                epochs,
                overrides,
                progress,
                stop_requested=stop_requested,
            )

        if destination.exists() or destination.is_symlink():
            raise ContractError(f"training destination exists: {destination}. Use --resume")
        settings = TrainingSettings.from_payload(
            {
                "batch_size": data.plans.configuration.batch_size,
                "steps_per_epoch": 250,
                "validate_every": 5,
                "seed": 0,
                "learning_rate": 1e-3,
                "precision": "float32",
                "recompute": False,
                "augment": True,
                "compile_step": True,
                "balanced_ce": not data.semantics.has_regions,
            }
            | overrides
        )
        target = 100 if epochs is None else _positive_int(epochs, name="epochs")
        schedule_steps = target * settings.steps_per_epoch if settings.cosine_lr else None
        model, optimizer = _build(
            data,
            settings,
            initialize_from=None if initialize_from is None else Path(initialize_from),
            schedule_steps=schedule_steps,
        )

        run_id = uuid4().hex

        def initialize(folder: Path) -> None:
            # Keep the lock across the rename that exposes the new run to other processes.
            _lock_run(run_lock, folder)
            fold_folder = folder / f"fold_{data.fold}"
            fold_folder.mkdir()
            write_training_json(folder / "plans.json", data.plans.raw)
            write_training_json(folder / "dataset.json", data.dataset)
            recorded_settings = asdict(settings)
            if settings.best_label is None:
                recorded_settings.pop("best_label")
            write_training_json(
                folder / "training.json",
                {
                    "schema": _RUN_SCHEMA,
                    "run_id": run_id,
                    "prepared_dataset": data.identifier,
                    "settings": recorded_settings,
                    "target_epochs": target,
                    "schedule_steps": schedule_steps,
                    "runtime": runtime.to_payload() | {"dtype": settings.precision},
                },
            )
            save_training_state(fold_folder / _CHECKPOINT, model, optimizer, [], run_id=run_id)

        return _run_epochs(
            destination,
            data,
            settings,
            target,
            model,
            optimizer,
            [],
            progress,
            run_id=run_id,
            initialize=initialize,
            stop_requested=stop_requested,
        )


def _lock_run(stack: ExitStack, folder: Path) -> None:
    lock = stack.enter_context((folder / ".training.lock").open("a"))
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise ContractError(f"a training process is already using {folder}") from error


def _build(
    data: PreparedDataset,
    settings: TrainingSettings,
    *,
    initialize_from: Path | None = None,
    schedule_steps: int | None = None,
) -> tuple[Network, AdamW]:
    from mlx import core as mx
    from mlx.optimizers import AdamW, cosine_decay, join_schedules, linear_schedule

    from nnunet_mlx.model.network import configure_training_forward

    config = data.plans.configuration
    if config.previous_stage_name is not None:
        raise ContractError("training requires a single-stage configuration")
    if (
        settings.focus_label is not None
        and settings.focus_label not in data.semantics.all_labels[1:]
    ):
        raise ContractError("focus_label must be a foreground label in dataset.json")
    if settings.best_label is not None:
        if data.semantics.has_regions:
            raise ContractError("best_label requires mutually exclusive class targets")
        if settings.best_label not in data.semantics.all_labels[1:]:
            raise ContractError("best_label must be a foreground label in dataset.json")
        if not data.split.val:
            raise ContractError("best_label requires one or more validation cases")
    if settings.balanced_ce and data.semantics.has_regions:
        raise ContractError("balanced cross-entropy requires mutually exclusive class targets")
    mx.random.seed(settings.seed)
    model = build_model_from_plans(
        data.plans.topology_payload(),
        configuration=config.name,
        input_channels=data.channels,
        output_channels=data.semantics.output_channels,
    )
    rank = len(config.patch_size)
    if model.spec.spatial_dims != rank or model.spec.strides[0] != (1,) * rank:
        raise ContractError("training requires a network that emits logits at the patch resolution")
    validate_inference_execution(model)
    if initialize_from is not None:
        _initialize_weights(initialize_from, model, data)
    configure_training_forward(
        model,
        recompute=settings.recompute,
        recompute_stages=settings.recompute_stages,
    )
    model.train()
    rate: float | Callable[[mx.array], mx.array] = settings.learning_rate
    if schedule_steps == 1:
        rate = cosine_decay(settings.learning_rate, 1, 0.05 * settings.learning_rate)
    elif schedule_steps is not None:
        warmup = max(1, schedule_steps // 20)
        rate = join_schedules(
            (
                linear_schedule(0.1 * settings.learning_rate, settings.learning_rate, warmup),
                cosine_decay(
                    settings.learning_rate,
                    schedule_steps - warmup,
                    0.05 * settings.learning_rate,
                ),
            ),
            (warmup,),
        )
    optimizer = AdamW(learning_rate=rate, weight_decay=1e-4, bias_correction=True)
    optimizer.init(model.trainable_parameters())
    return model, optimizer


def _initialize_weights(checkpoint: Path, model: Network, data: PreparedDataset) -> None:
    """Require the source plans and output channel semantics for a warm start."""
    from mlx import core as mx

    from nnunet_mlx.model.folder import auto_detect_folds, resolve_fold_checkpoint
    from nnunet_mlx.storage.radnn_checkpoint import (
        read_radnn_checkpoint,
        read_radnn_checkpoint_metadata,
    )
    from nnunet_mlx.storage.weights import convert_state_dict, load_converted_state

    checkpoint = checkpoint.resolve()
    if (checkpoint / "plans.json").is_file() and (checkpoint / "dataset.json").is_file():
        folder = checkpoint
        candidate_fold = folder / f"fold_{data.fold}"
        if candidate_fold.is_dir():
            checkpoint, kind = resolve_fold_checkpoint(candidate_fold, "checkpoint_final")
        else:
            first_fold = auto_detect_folds(folder, checkpoint_name="checkpoint_final")[0]
            checkpoint, kind = resolve_fold_checkpoint(
                folder / f"fold_{first_fold}", "checkpoint_final"
            )
    else:
        folder = checkpoint.parent.parent
        kind = (
            "radnn"
            if checkpoint.is_file() and checkpoint.suffix.lower() == ".safetensors"
            else "mlx"
        )

    source_dataset = read_json_object(folder / "dataset.json")
    semantics = parse_dataset_label_semantics(source_dataset)
    if replace(semantics, ignore_label=data.semantics.ignore_label) != data.semantics:
        raise ContractError("initialization checkpoint labels do not match the prepared dataset")

    def validate_configuration(config: str, spatial_dims: int | None = None) -> None:
        source_plans = PlansContract.from_payload(
            read_json_object(folder / "plans.json"), configuration=config
        )
        if source_plans.configuration.previous_stage_name is not None:
            raise ContractError("initialization checkpoint requires a single-stage configuration")
        if source_plans.transpose_forward != data.plans.transpose_forward:
            raise ContractError(
                "initialization checkpoint axis order does not match the prepared plans"
            )
        if (
            source_plans.configuration.normalization_schemes
            != data.plans.configuration.normalization_schemes
        ):
            raise ContractError(
                "initialization checkpoint normalization schemes do not match the prepared plans"
            )
        spec = network_spec_from_plans(
            source_plans.topology_payload(),
            configuration=config,
            input_channels=model_input_channel_count(source_dataset, source_plans, semantics),
            output_channels=semantics.output_channels,
        )
        if spec != model.spec or (
            spatial_dims is not None and spatial_dims != model.spec.spatial_dims
        ):
            raise ContractError(
                "initialization checkpoint topology does not match the prepared plans"
            )

    if kind == "radnn":
        meta = read_radnn_checkpoint_metadata(checkpoint)
        init_args = parse_mapping(meta.get("init_args"), name="checkpoint init_args")
        validate_configuration(parse_string(init_args.get("configuration"), name="configuration"))
        raw = read_radnn_checkpoint(checkpoint)
        network_weights = parse_mapping(raw.get("network_weights"), name="network_weights")
        converted = convert_state_dict(network_weights)
        try:
            load_converted_state(model, converted)
        except ValueError as error:
            raise ContractError(
                f"initialization checkpoint weights do not match the network: {error}"
            ) from error
    else:
        def validate_topology(state: InferenceCheckpointState) -> None:
            validate_configuration(state.identity.configuration, state.spatial_dims)

        load_inference_checkpoint(checkpoint, model=model, validate_state=validate_topology)
    # AdamW initializes its moments from the parameter dtype.
    model.set_dtype(mx.float32)


def _resume_training(
    destination: Path,
    data: PreparedDataset,
    epochs: int | None,
    overrides: Mapping[str, object],
    progress: Callable[[Mapping[str, object]], None] | None,
    *,
    stop_requested: Callable[[], bool] | None = None,
) -> Path:
    from nnunet_mlx.training.checkpoint import load_training_state, write_training_json

    run_path = destination / "training.json"
    run = read_json_object(run_path)
    if run.get("schema") != _RUN_SCHEMA or run.get("prepared_dataset") != data.identifier:
        raise ContractError("resume requires the prepared dataset used to start this run")
    saved_dataset = read_json_object(destination / "dataset.json")
    if (
        read_json_object(destination / "plans.json") != data.plans.raw
        or saved_dataset != data.dataset
        or parse_dataset_label_semantics(saved_dataset) != data.semantics
    ):
        raise ContractError("prepared plans or dataset metadata changed since training started")
    saved = parse_mapping(run.get("settings"), name="training settings")
    settings = TrainingSettings.from_payload(saved)
    resolved = asdict(settings)
    if changed := [key for key, value in overrides.items() if resolved.get(key) != value]:
        raise ContractError(f"resume cannot change training settings: {', '.join(sorted(changed))}")
    recorded_target = run.get("target_epochs")
    target = _positive_int(recorded_target if epochs is None else epochs, name="epochs")
    schedule_steps = (
        _positive_int(run.get("schedule_steps"), name="schedule_steps")
        if settings.cosine_lr
        else None
    )
    model, optimizer = _build(data, settings, schedule_steps=schedule_steps)
    fold = destination / f"fold_{data.fold}"
    run_id = parse_string(run["run_id"], name="training run ID") if "run_id" in run else None
    history = load_training_state(
        fold / _CHECKPOINT, model, optimizer,
        run_id=run_id, steps_per_epoch=settings.steps_per_epoch,
    )
    if target < len(history):
        raise ContractError(f"this run already completed {len(history)} epochs")
    if type(recorded_target) is not int or target != recorded_target:
        write_training_json(run_path, run | {"target_epochs": target})
    return _run_epochs(
        destination,
        data,
        settings,
        target,
        model,
        optimizer,
        history,
        progress,
        run_id=run_id,
        stop_requested=stop_requested,
    )


def _run_epochs(
    destination: Path,
    data: PreparedDataset,
    settings: TrainingSettings,
    target: int,
    model: Network,
    optimizer: AdamW,
    history: History,
    progress: Callable[[Mapping[str, object]], None] | None,
    *,
    run_id: str | None,
    initialize: Callable[[Path], None] | None = None,
    stop_requested: Callable[[], bool] | None = None,
) -> Path:
    from nnunet_mlx.training.checkpoint import (
        export_checkpoint,
        save_training_state,
        write_training_json,
    )
    fold = destination / f"fold_{data.fold}"

    def publish(
        epoch: int,
        name: Literal["checkpoint_best", "checkpoint_final"],
    ) -> Path:
        return export_checkpoint(
            fold,
            model if epoch == len(history) else None,
            configuration=data.plans.configuration.name,
            fold=data.fold,
            epoch=epoch,
            augment=settings.augment and not settings.spatial_augment,
            name=name,
        )

    foreground = data.semantics.all_labels[1:]
    best_label = settings.best_label
    best_index = None if best_label is None else foreground.index(best_label)

    def selection_score(record: Mapping[str, object]) -> object:
        """Read the selected score from a new or previously committed epoch."""
        if best_index is None:
            return record.get("validation_dice")
        values = record.get("validation_per_output")
        if values is None:
            return None
        scores = parse_sequence(values, name="foreground validation Dice scores")
        if len(scores) != len(foreground):
            raise ContractError("validation Dice scores do not match foreground classes")
        return scores[best_index]

    best = float("-inf")
    previous_best = next((record for record in reversed(history) if record.get("best")), None)
    if previous_best is not None:
        score_name = "best validation Dice"
        if best_label is not None:
            score_name += f" for label {best_label}"
        best = parse_number(selection_score(previous_best), name=score_name)
        publish(parse_integer(previous_best.get("epoch"), name="best epoch"), "checkpoint_best")

    metrics_path = destination / "metrics.json"
    if history:
        write_training_json(metrics_path, history)
    if target == len(history):
        return publish(target, "checkpoint_final")

    sampler = PatchSampler(
        data,
        batch_size=settings.batch_size,
        augment=settings.augment,
        focus_label=settings.focus_label,
        spatial_augment=settings.spatial_augment,
    )
    if initialize is not None:
        write_new_directory(destination, initialize)

    from nnunet_mlx.training.step import TrainingStep

    step = TrainingStep(
        model,
        optimizer,
        data.semantics,
        precision=settings.precision,
        compile_step=settings.compile_step,
        balanced_ce=settings.balanced_ce,
        batch_dice=data.plans.configuration.batch_dice,
    )
    for epoch in range(len(history) + 1, target + 1):
        if stop_requested is not None and stop_requested():
            break
        metrics = _run_epoch(epoch, target, settings, sampler, step, model, data)
        score = selection_score(metrics)
        if isinstance(score, float) and score > best:
            best = score
            metrics["best"] = True
        history.append(metrics)
        save_training_state(fold / _CHECKPOINT, model, optimizer, history, run_id=run_id)
        if metrics.get("best"):
            publish(epoch, "checkpoint_best")
        write_training_json(metrics_path, history)
        if progress is not None:
            progress(metrics)
        if stop_requested is not None and stop_requested():
            break
    if history:
        return publish(len(history), "checkpoint_final")
    return fold / "checkpoint_final"


def _run_epoch(
    epoch: int,
    target: int,
    settings: TrainingSettings,
    sampler: PatchSampler,
    step: TrainingStep,
    model: Network,
    data: PreparedDataset,
) -> dict[str, object]:
    start = perf_counter()
    with closing(
        sampler.batches(
            seed=settings.seed,
            epoch=epoch,
            steps=settings.steps_per_epoch,
        )
    ) as batches:
        loss = fmean(step(batch) for batch in batches)
    record: dict[str, object] = {
        "epoch": epoch,
        "loss": loss,
        "training_seconds": perf_counter() - start,
    }
    if data.split.val and (epoch % settings.validate_every == 0 or epoch == target):
        from nnunet_mlx.training.validation import validate_cases

        mx, _ = import_mlx()
        mx.clear_cache()
        try:
            validation = validate_cases(model, data)
        finally:
            mx.clear_cache()
        record.update(validation_dice=validation.dice, validation_per_output=validation.per_output)
    return record


def _positive_int(value: object, *, name: str) -> int:
    result = parse_integer(value, name=name)
    if result < 1:
        raise ContractError(f"{name} must be positive")
    return result
