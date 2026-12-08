"""Hosted MLX training orchestration for the generic ``nnunet`` model entry point."""

from __future__ import annotations

import json
import math
import shutil
from collections.abc import Callable, Iterable, Mapping
from contextlib import suppress
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Literal, cast

from medmlx_core.errors import InvalidInputError, MissingDependencyError, ModelExecutionError
from medmlx_core.files import PathLike

from nnunet_mlx.contracts import parse_integer, parse_mapping, parse_sequence, parse_string
from nnunet_mlx.errors import ContractError
from nnunet_mlx.model.metadata import validate_folds
from nnunet_mlx.plans import read_json_object
from nnunet_mlx.runtime import import_mlx, runtime_info
from nnunet_mlx.training.data import PreparedDataset, prepare_training_data
from nnunet_mlx.training.runner import Precision, TrainingOverrides, train_model

type Configuration = Literal["2d", "3d_fullres"]
type FoldId = int | Literal["all"]


def train_folder(
    *,
    dataset_dir: PathLike,
    model_dir: PathLike,
    work_dir: PathLike,
    device: str,
    split: Mapping[str, object],
    epochs: int,
    progress: Callable[..., None],
    stop_requested: Callable[[], bool],
    initial_model_path: PathLike | None = None,
    resume: bool = False,
    configuration: Configuration = "3d_fullres",
    steps_per_epoch: int = 250,
    batch_size: int | None = None,
    learning_rate: float = 1e-3,
    validate_every: int = 5,
    seed: int = 0,
    precision: Precision = "float32",
    recompute: bool = False,
    recompute_stages: int = 0,
    augment: bool = True,
    spatial_augment: bool = False,
    focus_label: int | None = None,
    best_label: int | None = None,
    cosine_lr: bool = False,
    compile_step: bool = True,
) -> dict[str, object]:
    """Prepare cases, run Metal training with cooperative stop/resume, and export ``model_dir``."""
    if device.strip().lower() != "mlx":
        raise InvalidInputError(f"nnunet-mlx training requires device='mlx', got {device!r}")
    if isinstance(epochs, bool) or epochs < 1:
        raise InvalidInputError(f"epochs must be a positive integer, got {epochs!r}")
    if configuration not in {"2d", "3d_fullres"}:
        raise InvalidInputError(f"unsupported configuration {configuration!r}")

    dataset = Path(dataset_dir).expanduser().resolve()
    model_root = Path(model_dir).expanduser().resolve()
    work_root = Path(work_dir).expanduser().resolve()
    work_root.mkdir(parents=True, exist_ok=True)

    try:
        folds, splits_file = _resolve_split(split, dataset=dataset, work_root=work_root)
    except ContractError as error:
        raise InvalidInputError(str(error)) from error

    try:
        runtime = runtime_info()
        mx, _ = import_mlx()
    except ContractError as error:
        raise MissingDependencyError(str(error)) from error

    overrides = _training_overrides(
        steps_per_epoch=steps_per_epoch,
        batch_size=batch_size,
        learning_rate=learning_rate,
        validate_every=validate_every,
        seed=seed,
        precision=precision,
        recompute=recompute,
        recompute_stages=recompute_stages,
        augment=augment,
        spatial_augment=spatial_augment,
        focus_label=focus_label,
        best_label=best_label,
        cosine_lr=cosine_lr,
        compile_step=compile_step,
    )
    initial_path = None if initial_model_path is None else Path(initial_model_path).expanduser()

    mx.reset_peak_memory()
    started = perf_counter()
    status: Literal["completed", "stopped"] = "completed"
    written: list[FoldId] = []
    fold_results: dict[str, dict[str, object]] = {}
    shared_plans: Path | None = None

    for fold in folds:
        if stop_requested():
            status = "stopped"
            break
        prepared_dir = work_root / f"prepared_fold_{fold}"
        run_dir = work_root / f"run_fold_{fold}"
        try:
            if resume and (prepared_dir / "prepared.json").is_file():
                progress(
                    stage="preparing",
                    fold=fold,
                    message=f"Reusing prepared dataset for fold {fold}",
                )
                prepared = PreparedDataset.load(prepared_dir)
                if prepared.plans.configuration.name != configuration:
                    raise ContractError(
                        f"resume cannot change configuration from "
                        f"{prepared.plans.configuration.name!r} to {configuration!r}"
                    )
            else:
                progress(
                    stage="preprocessing",
                    fold=fold,
                    message=f"Preparing fold {fold} ({configuration})",
                )
                prepared = prepare_training_data(
                    dataset,
                    prepared_dir,
                    plans_file=shared_plans,
                    configuration=configuration,
                    splits_file=splits_file,
                    fold=fold,
                    refit_ct_intensities=shared_plans is not None,
                )
            if shared_plans is None:
                shared_plans = prepared_dir / "plans.json"
        except ContractError as error:
            raise ModelExecutionError(str(error)) from error

        if stop_requested():
            status = "stopped"
            break

        label_names = _foreground_label_names(prepared)
        existing_history = _read_history(run_dir / "metrics.json") if resume else []
        reporter = _EpochReporter(
            progress,
            fold=fold,
            epochs=epochs,
            label_names=label_names,
            history=existing_history,
        )
        fold_resume = resume and (run_dir / "training.json").is_file()
        try:
            train_model(
                prepared,
                run_dir,
                epochs=epochs,
                options=overrides,
                resume=fold_resume,
                initialize_from=None if fold_resume else initial_path,
                progress=reporter,
                stop_requested=stop_requested,
            )
        except ContractError as error:
            raise ModelExecutionError(str(error)) from error

        history = _read_history(run_dir / "metrics.json")
        completed_epochs = len(history)
        fold_stopped = completed_epochs < epochs
        if completed_epochs > 0:
            progress(stage="exporting", fold=fold, message=f"Exporting fold {fold} checkpoints")
            _export_fold_to_model_dir(
                run_dir,
                model_root,
                fold=fold,
                update_root_plans=fold == folds[0],
            )
            written.append(fold)
            fold_results[str(fold)] = _fold_summary(
                history=history,
                label_names=label_names,
                stopped=fold_stopped,
            )
        if fold_stopped:
            status = "stopped"
            break

    elapsed = perf_counter() - started
    peak_gb = round(int(mx.get_peak_memory()) / 1024**3, 3)
    runtime_versions: dict[str, object] = {"mlx": runtime.mlx_version}
    with suppress(PackageNotFoundError):
        runtime_versions["nnunet-mlx"] = version("nnunet-mlx")

    result: dict[str, object] = {
        "status": status,
        "folds": list(written),
        "epochs_completed": {
            key: value["epochs_completed"] for key, value in fold_results.items()
        },
        "checkpoint_name": "checkpoint_final",
        "details": {
            "configuration": configuration,
            "seed": seed,
            "precision": precision,
            "steps_per_epoch": steps_per_epoch,
            "folds": fold_results,
        },
        "execution": {
            "device": "mlx",
            "effective_device": "mlx",
            "elapsed_seconds": round(elapsed, 3),
            "peak_memory_gb": peak_gb,
            "runtime_versions": runtime_versions,
        },
    }
    scored = [
        cast(float, entry["final_validation_dice"])
        for entry in fold_results.values()
        if "final_validation_dice" in entry
    ]
    if scored:
        result["final_metrics"] = {"mean_dice": round(fmean(scored), 6)}
    combined_labels = _combined_label_metrics(fold_results.values())
    if combined_labels:
        result["final_label_metrics"] = combined_labels
    if len(fold_results) == 1:
        (only,) = fold_results.values()
        if "best_validation_dice" in only and "best_epoch" in only:
            result["best_metrics"] = {
                "validation_dice": only["best_validation_dice"],
                "epoch": only["best_epoch"],
            }
    return result


def _training_overrides(
    *,
    steps_per_epoch: int,
    batch_size: int | None,
    learning_rate: float,
    validate_every: int,
    seed: int,
    precision: Precision,
    recompute: bool,
    recompute_stages: int,
    augment: bool,
    spatial_augment: bool,
    focus_label: int | None,
    best_label: int | None,
    cosine_lr: bool,
    compile_step: bool,
) -> TrainingOverrides:
    overrides: TrainingOverrides = {
        "steps_per_epoch": steps_per_epoch,
        "learning_rate": learning_rate,
        "validate_every": validate_every,
        "seed": seed,
        "precision": precision,
        "recompute": recompute,
        "recompute_stages": recompute_stages,
        "augment": augment,
        "spatial_augment": spatial_augment,
        "cosine_lr": cosine_lr,
        "compile_step": compile_step,
    }
    if batch_size is not None:
        overrides["batch_size"] = batch_size
    if focus_label is not None:
        overrides["focus_label"] = focus_label
    if best_label is not None:
        overrides["best_label"] = best_label
    return overrides


def _resolve_split(
    split: Mapping[str, object], *, dataset: Path, work_root: Path
) -> tuple[tuple[FoldId, ...], Path | None]:
    mode = split.get("mode")
    if mode == "explicit":
        train_ids = [
            parse_string(item, name="training_case_ids")
            for item in parse_sequence(split.get("training_case_ids"), name="training_case_ids")
        ]
        val_ids = [
            parse_string(item, name="validation_case_ids")
            for item in parse_sequence(split.get("validation_case_ids"), name="validation_case_ids")
        ]
        splits_file = work_root / "splits_final.json"
        payload = json.dumps([{"train": train_ids, "val": val_ids}], indent=2) + "\n"
        with TemporaryDirectory(dir=work_root, prefix=".splits-") as temporary:
            staged = Path(temporary) / splits_file.name
            staged.write_text(payload, encoding="utf-8")
            staged.replace(splits_file)
        return (0,), splits_file

    raw_folds = parse_sequence(split.get("folds"), name="split folds")
    validated = validate_folds(cast(list[int | str], raw_folds))
    folds: list[FoldId] = []
    for fold in validated:
        if fold == "all":
            folds.append("all")
        elif isinstance(fold, int):
            folds.append(fold)
    dataset_splits = dataset / "splits_final.json"
    return tuple(folds), dataset_splits if dataset_splits.is_file() else None


def _foreground_label_names(prepared: PreparedDataset) -> tuple[str, ...]:
    table = prepared.semantics.label_table
    return tuple(entry.name for entry in table if entry.value != 0)


def _read_history(metrics_path: Path) -> list[dict[str, object]]:
    if not metrics_path.is_file():
        return []
    raw: object = json.loads(metrics_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        return []
    return [parse_mapping(item, name="epoch metrics") for item in cast(list[object], raw)]


def _finite(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


class _EpochReporter:
    """Translate ``train_model`` epoch metrics into structured progress updates."""

    def __init__(
        self,
        progress: Callable[..., None],
        *,
        fold: FoldId,
        epochs: int,
        label_names: tuple[str, ...],
        history: list[dict[str, object]],
    ) -> None:
        self._progress = progress
        self._fold = fold
        self._epochs = epochs
        self._label_names = label_names
        self._best: tuple[float, int] | None = None
        for row in history:
            score = _finite(row.get("validation_dice"))
            epoch = row.get("epoch")
            if (
                score is not None
                and isinstance(epoch, int)
                and not isinstance(epoch, bool)
                and (self._best is None or score > self._best[0])
            ):
                self._best = (score, epoch)

    def __call__(self, summary: Mapping[str, object]) -> None:
        epoch = parse_integer(summary.get("epoch"), name="epoch")
        fields: dict[str, object] = {
            "stage": "training",
            "fold": self._fold,
            "epoch": epoch,
            "epochs": self._epochs,
        }
        train_loss = _finite(summary.get("loss"))
        if train_loss is not None:
            fields["train_loss"] = train_loss
        seconds = _finite(summary.get("training_seconds"))
        if seconds is not None:
            fields["epoch_seconds"] = seconds
        val_dice = _finite(summary.get("validation_dice"))
        if val_dice is not None:
            fields["metrics"] = {"validation_dice": val_dice}
            if self._best is None or val_dice > self._best[0]:
                self._best = (val_dice, epoch)
        per_output = summary.get("validation_per_output")
        if isinstance(per_output, list):
            label_metrics: dict[str, dict[str, float]] = {}
            for name, raw_score in zip(
                self._label_names, cast(list[object], per_output), strict=False
            ):
                score = _finite(raw_score)
                if score is not None:
                    label_metrics[name] = {"dice": score}
            if label_metrics:
                fields["label_metrics"] = label_metrics
        if self._best is not None:
            fields["best"] = {
                "name": "validation_dice",
                "value": self._best[0],
                "epoch": self._best[1],
                "fold": self._fold,
            }
        self._progress(**fields)


def _write_json_atomic(destination: Path, payload: Mapping[str, object]) -> None:
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    with TemporaryDirectory(dir=destination.parent, prefix=".meta-") as temporary:
        staged = Path(temporary) / destination.name
        staged.write_text(text, encoding="utf-8")
        staged.replace(destination)


def _export_fold_to_model_dir(
    run_dir: Path,
    model_dir: Path,
    *,
    fold: FoldId,
    update_root_plans: bool = True,
) -> None:
    """Copy plans, dataset metadata and resolved MLX checkpoints into ``model_dir``."""
    model_dir.mkdir(parents=True, exist_ok=True)
    plans_payload = read_json_object(run_dir / "plans.json")
    plans_target = model_dir / "plans.json"
    if update_root_plans or not plans_target.exists():
        _write_json_atomic(plans_target, plans_payload)
    _write_json_atomic(model_dir / "dataset.json", read_json_object(run_dir / "dataset.json"))
    source_fold = run_dir / f"fold_{fold}"
    dest_fold = model_dir / f"fold_{fold}"
    dest_fold.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(dest_fold / "plans.json", plans_payload)
    for name in ("checkpoint_final", "checkpoint_best"):
        source = source_fold / name
        if not source.exists():
            continue
        resolved = source.resolve()
        destination = dest_fold / name
        with TemporaryDirectory(dir=dest_fold, prefix=f".{name}-") as temporary:
            staged = Path(temporary) / name
            shutil.copytree(resolved, staged)
            if destination.is_symlink() or destination.is_file():
                destination.unlink()
            elif destination.is_dir():
                shutil.rmtree(destination)
            staged.replace(destination)


def _fold_summary(
    *,
    history: list[dict[str, object]],
    label_names: tuple[str, ...],
    stopped: bool,
) -> dict[str, object]:
    summary: dict[str, object] = {
        "epochs_completed": len(history),
        "stopped": stopped,
    }
    best: tuple[float, int] | None = None
    last_val: float | None = None
    last_per_output: list[object] | None = None
    for row in history:
        score = _finite(row.get("validation_dice"))
        epoch = row.get("epoch")
        if score is not None:
            last_val = score
            if isinstance(row.get("validation_per_output"), list):
                last_per_output = cast(list[object], row["validation_per_output"])
            if (
                isinstance(epoch, int)
                and not isinstance(epoch, bool)
                and (best is None or score > best[0])
            ):
                best = (score, epoch)
    if last_val is not None:
        summary["final_validation_dice"] = round(last_val, 6)
    if best is not None:
        summary["best_validation_dice"] = round(best[0], 6)
        summary["best_epoch"] = best[1]
    if last_per_output is not None:
        per_label: dict[str, dict[str, float]] = {}
        for name, raw_score in zip(label_names, last_per_output, strict=False):
            score = _finite(raw_score)
            if score is not None:
                per_label[name] = {"dice": round(score, 6)}
        if per_label:
            summary["label_metrics"] = per_label
    return summary


def _combined_label_metrics(
    fold_entries: Iterable[Mapping[str, object]],
) -> dict[str, dict[str, float]]:
    buckets: dict[str, list[float]] = {}
    for entry in fold_entries:
        raw = entry.get("label_metrics")
        if not isinstance(raw, dict):
            continue
        for label, metrics in cast(dict[str, object], raw).items():
            if isinstance(metrics, dict):
                score = _finite(cast(dict[str, object], metrics).get("dice"))
                if score is not None:
                    buckets.setdefault(label, []).append(score)
    return {label: {"dice": round(fmean(values), 6)} for label, values in buckets.items()}
