"""MLX-native nnU-Net model-folder loading and checkpoint validation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from nnunet_mlx.contracts import parse_integer, parse_mapping, parse_sequence
from nnunet_mlx.contracts import parse_string as _string
from nnunet_mlx.data.labels import LabelSemantics, parse_dataset_label_semantics
from nnunet_mlx.errors import ContractError
from nnunet_mlx.model import factory as model_factory
from nnunet_mlx.model import metadata as model_metadata
from nnunet_mlx.model.residency import (
    CheckpointBackedFoldModel,
    CheckpointFileStamp,
    FoldActivation,
    checkpoint_file_stamp,
    load_fold_weights,
    load_radnn_fold_weights,
)
from nnunet_mlx.model.source_plans import normalize_inference_plans
from nnunet_mlx.plans import PlansContract, read_json_object
from nnunet_mlx.prediction.source import (
    DEFAULT_INFERENCE_SOURCE_PROFILE,
    SMILE_SOURCE_PROFILE,
    TOTALSEGMENTATOR_CT_SOURCE_PROFILE,
    InferenceSourceProfile,
    resolve_inference_source_profile,
    validate_inference_model_identity,
)
from nnunet_mlx.storage.checkpoint import (
    CheckpointIdentity,
    InferenceCheckpointState,
    load_inference_checkpoint,
    read_inference_checkpoint_state,
)
from nnunet_mlx.storage.imageio import resolve_image_reader
from nnunet_mlx.storage.radnn_checkpoint import (
    read_radnn_checkpoint,
    read_radnn_checkpoint_metadata,
)
from nnunet_mlx.storage.weights import convert_state_dict, load_converted_state

if TYPE_CHECKING:
    from nnunet_mlx.model.network import Network
    from nnunet_mlx.model.types import InferenceModel

RADNN_CHECKPOINT_SUFFIX = ".safetensors"
type CheckpointFormat = Literal["mlx", "radnn"]


@dataclass(frozen=True, slots=True)
class ModelBundle:
    """A loaded MLX model folder, ready for ``ModelFolderPredictor``.

    ``models`` holds one callable per entry of ``folds`` (all sharing one resident
    network when several folds are selected). ``image_channels`` is the number of
    input modalities in dataset.json; ``input_channels`` additionally counts the
    one-hot previous-stage channels of a cascade model. ``mirroring_axes`` are the
    spatial axes (plans axis order) used for test-time mirroring; the empty tuple
    disables it. ``precision`` is ``"fast-fp32"``, ``"fast-fp16"``, or ``"source-fp32"``.
    """

    folder: Path
    plans: PlansContract
    dataset_json: dict[str, object]
    semantics: LabelSemantics
    models: tuple[InferenceModel, ...]
    folds: tuple[int | str, ...]
    checkpoints: tuple[CheckpointProvenance, ...]
    mirroring_axes: tuple[int, ...]
    file_ending: str
    image_channels: int
    input_channels: int
    image_reader_writer: str
    precision: str = "fast-fp32"
    fold_plans: tuple[PlansContract, ...] = ()


@dataclass(frozen=True, slots=True)
class CheckpointProvenance:
    """Recorded checkpoint identity behind one fold of a model bundle.

    ``weights_signature`` is ``[size_bytes, mtime_ns]`` of ``weights.safetensors``.
    It is a file-change indicator, not a content digest or a guarantee that the
    file contents are unchanged.
    """

    fold: int | str
    checkpoint: str
    weights_signature: list[int]
    # The file-instance stamp is deliberately omitted from to_payload().
    local_weights_identity: tuple[int, int, int] | None = field(
        default=None, repr=False, compare=False,
    )

    def to_payload(self) -> dict[str, object]:
        """Serialize checkpoint fold, identity and file-change metadata."""
        return {
            "fold": self.fold,
            "checkpoint": self.checkpoint,
            "weights_signature": self.weights_signature,
        }


def load_model_bundle(
    model_folder: str | Path,
    *,
    configuration: str | None = None,
    folds: Sequence[int | str] | None = None,
    checkpoint_name: str = "checkpoint_final",
    source_profile: str = DEFAULT_INFERENCE_SOURCE_PROFILE,
    precision: str = "fast-fp32",
) -> ModelBundle:
    """Load and verify a native MLX or v1 SafeTensors nnU-Net model folder.

    Args:
        model_folder: Folder with ``plans.json``, ``dataset.json`` and either
            ``fold_<n>/<checkpoint_name>/{state.json,weights.safetensors}`` MLX
            checkpoints or ``fold_<n>/<checkpoint_name>.safetensors`` v1
            SafeTensors checkpoints. Conversion receipts are not required.
        configuration: Plans configuration to run, e.g. ``"3d_fullres"``. When
            omitted, read from the first selected fold's checkpoint metadata.
        folds: Folds to load (non-negative integers or ``"all"``); ``None`` detects
            every numeric fold that has ``checkpoint_name``, or ``("all",)`` when
            only ``fold_all`` is present.
        checkpoint_name: Checkpoint stem inside each fold folder.
        source_profile: Name of the admitted model-identity profile the checkpoint
            identity is checked against.
        precision: ``"fast-fp32"``, ``"fast-fp16"``, or ``"source-fp32"`` to follow
            the pinned PyTorch CPU float32 operation order on Metal.

    Raises:
        ContractError: If the folder, plans or dataset metadata are missing or
            inconsistent, a checkpoint does not match the requested
            fold, configuration or profile, an upstream ``.pth`` file is given,
            a fold contains both checkpoint formats, or folds disagree.
    """
    if precision not in {"fast-fp32", "fast-fp16", "source-fp32"}:
        raise ContractError(f"unsupported inference precision {precision!r}")
    folder = Path(model_folder)
    profile = resolve_inference_source_profile(source_profile)
    if not folder.is_dir():
        raise ContractError(f"model folder does not exist: {folder}")
    plans_json = read_json_object(folder / "plans.json")
    dataset_json = read_json_object(folder / "dataset.json")
    selected_folds = (
        auto_detect_folds(folder, checkpoint_name=checkpoint_name)
        if folds is None
        else model_metadata.validate_folds(folds)
    )
    resolved_configuration = (
        detect_configuration(folder, folds=selected_folds, checkpoint_name=checkpoint_name)
        if configuration is None
        else configuration
    )
    plans = PlansContract.from_payload(plans_json, configuration=resolved_configuration)
    semantics = parse_dataset_label_semantics(dataset_json)
    image_channels = model_metadata.input_channel_count(dataset_json)
    input_channels = model_metadata.model_input_channel_count(dataset_json, plans, semantics)
    if profile.name == SMILE_SOURCE_PROFILE and selected_folds != ("all",):
        raise ContractError("SMILE inference is qualified only for the single fold 'all'")
    if (
        profile.name == TOTALSEGMENTATOR_CT_SOURCE_PROFILE
        and "architecture" not in plans.configuration.raw
    ):
        plans = normalize_inference_plans(
            plans,
            source_profile=profile.name,
            trainer_name=_checkpoint_trainer_name(
                folder / f"fold_{selected_folds[0]}", checkpoint_name
            ),
            precision=precision,
        )
    topology_plans = plans.topology_payload()
    model = model_factory.build_model_from_plans(
        topology_plans,
        configuration=resolved_configuration,
        input_channels=input_channels,
        output_channels=semantics.output_channels,
    )
    activation = FoldActivation()
    models: list[InferenceModel] = []
    states: list[InferenceCheckpointState] = []
    provenance: list[CheckpointProvenance] = []
    resolved_fold_plans: list[PlansContract] = []
    bundle_format: CheckpointFormat | None = None
    for fold in selected_folds:
        fold_plans_path = folder / f"fold_{fold}" / "plans.json"
        if fold_plans_path.is_file():
            fold_plan = PlansContract.from_payload(
                read_json_object(fold_plans_path), configuration=resolved_configuration
            )
            if (
                profile.name == TOTALSEGMENTATOR_CT_SOURCE_PROFILE
                and "architecture" not in fold_plan.configuration.raw
            ):
                fold_plan = normalize_inference_plans(
                    fold_plan,
                    source_profile=profile.name,
                    trainer_name=_checkpoint_trainer_name(folder / f"fold_{fold}", checkpoint_name),
                    precision=precision,
                )
            if (
                fold_plan.configuration.raw != plans.configuration.raw
                or fold_plan.transpose_forward != plans.transpose_forward
                or fold_plan.transpose_backward != plans.transpose_backward
                or fold_plan.image_reader_writer != plans.image_reader_writer
            ):
                raise ContractError("fold plans disagree with model plans topology")
            resolved_fold_plans.append(fold_plan)
        else:
            resolved_fold_plans.append(plans)
        checkpoint, kind = resolve_fold_checkpoint(folder / f"fold_{fold}", checkpoint_name)
        if bundle_format is not None and kind != bundle_format:
            raise ContractError("model folds cannot mix MLX and SafeTensors checkpoint formats")
        bundle_format = kind
        if kind == "mlx":
            weights_file = checkpoint / "weights.safetensors"
            weights_before = _optional_weights_stamp(weights_file)
            state = load_inference_checkpoint(checkpoint, model=model)
            _validate_checkpoint_identity(
                state,
                configuration=resolved_configuration,
                fold=fold,
                plans_json=plans_json,
                source_profile=profile,
                precision=precision,
            )
            fold_loader = load_fold_weights
        else:
            weights_file = checkpoint
            weights_before = _optional_weights_stamp(weights_file)
            state = _load_radnn_checkpoint(
                checkpoint,
                fold=fold,
                plans=plans,
                plans_json=plans_json,
                configuration=resolved_configuration,
                source_profile=profile,
                precision=precision,
                model=model,
            )
            fold_loader = load_radnn_fold_weights
        if weights_before is None or _optional_weights_stamp(weights_file) != weights_before:
            raise ContractError(f"fold {fold} checkpoint weights changed during validation")
        size, mtime, device, inode, ctime = weights_before
        models.append(
            model
            if len(selected_folds) == 1
            else CheckpointBackedFoldModel(
                model,
                fold=fold,
                weights_file=weights_file,
                validated_stamp=weights_before,
                activation=activation,
                loader=fold_loader,
            )
        )
        states.append(state)
        provenance.append(
            CheckpointProvenance(
                fold=fold,
                checkpoint=checkpoint_name,
                weights_signature=[size, mtime],
                local_weights_identity=(device, inode, ctime),
            )
        )
        activation.fold = fold
    # All folds share one network: the loop above leaves the last fold's weights
    # resident, which ``activation`` records so the wrappers can skip a reload.
    model.eval()
    from nnunet_mlx.model.network import ResidualEncoderUNet

    if isinstance(model, ResidualEncoderUNet):
        model.inference_source_profile = profile.name
    if precision == "fast-fp16":
        from nnunet_mlx.model.network import configure_fast_fp16

        configure_fast_fp16(model)
    elif precision != "fast-fp32":
        from nnunet_mlx.prediction.arithmetic import apply_inference_arithmetic

        apply_inference_arithmetic(
            model,
            precision,
            source_profile=profile.name,
            patch_size=tuple(plans.configuration.patch_size),
        )
    mirroring_axes = states[0].inference_allowed_mirroring_axes
    if any(state.inference_allowed_mirroring_axes != mirroring_axes for state in states[1:]):
        raise ContractError("model folds disagree on inference mirroring axes")
    file_ending = _string(dataset_json.get("file_ending"), name="dataset file_ending")
    if not file_ending.startswith("."):
        raise ContractError("dataset file_ending must start with a dot")
    image_reader_writer = resolve_image_reader(plans.image_reader_writer, file_ending=file_ending)
    if len(resolved_fold_plans) == 1 or all(
        plan.intensity_properties == resolved_fold_plans[0].intensity_properties
        for plan in resolved_fold_plans[1:]
    ):
        bundle_plans = resolved_fold_plans[0]
        bundle_fold_plans: tuple[PlansContract, ...] = ()
    else:
        bundle_plans = plans
        bundle_fold_plans = tuple(resolved_fold_plans)
    return ModelBundle(
        folder=folder,
        plans=bundle_plans,
        dataset_json=dataset_json,
        semantics=semantics,
        models=tuple(models),
        folds=selected_folds,
        checkpoints=tuple(provenance),
        mirroring_axes=mirroring_axes,
        file_ending=file_ending,
        image_channels=image_channels,
        input_channels=input_channels,
        image_reader_writer=image_reader_writer,
        precision=precision,
        fold_plans=bundle_fold_plans,
    )


def _optional_weights_stamp(weights_file: Path) -> CheckpointFileStamp | None:
    """Collect a checkpoint stamp without replacing loader diagnostics."""
    try:
        return checkpoint_file_stamp(weights_file)
    except OSError:
        # Let load_inference_checkpoint retain its missing/malformed-file diagnostics.
        return None


def _validate_checkpoint_name(checkpoint_name: str) -> None:
    """Require a single non-empty checkpoint entry name without path separators."""
    if (
        not checkpoint_name
        or Path(checkpoint_name).name != checkpoint_name
        or checkpoint_name in {".", ".."}
    ):
        raise ContractError(f"checkpoint_name must name one entry, got {checkpoint_name!r}")


def _checkpoint_trainer_name(fold_dir: Path, checkpoint_name: str) -> str:
    """Read the trainer name recorded in one fold's MLX or RadNN checkpoint."""
    target, kind = resolve_fold_checkpoint(fold_dir, checkpoint_name)
    if kind == "mlx":
        return read_inference_checkpoint_state(target).identity.trainer_name
    root = read_radnn_checkpoint_metadata(target)
    return _string(root.get("trainer_name"), name="trainer_name")


def resolve_fold_checkpoint(
    fold_dir: Path, checkpoint_name: str
) -> tuple[Path, CheckpointFormat]:
    """Resolve one fold's MLX checkpoint directory or v1 SafeTensors checkpoint file."""
    _validate_checkpoint_name(checkpoint_name)
    mlx_dir = fold_dir / checkpoint_name
    if mlx_dir.suffix.lower() == ".pth":
        raise ContractError("checkpoint must be a native nnunet-mlx directory or v1 SafeTensors")
    if mlx_dir.is_file():
        if mlx_dir.suffix.lower() == RADNN_CHECKPOINT_SUFFIX:
            return mlx_dir.resolve(), "radnn"
        raise ContractError("checkpoint must be a native nnunet-mlx directory or v1 SafeTensors")
    radnn_file = fold_dir / f"{checkpoint_name}{RADNN_CHECKPOINT_SUFFIX}"
    if mlx_dir.is_dir() and radnn_file.is_file():
        raise ContractError(
            f"{fold_dir.name} contains both {checkpoint_name}/ and {radnn_file.name}; keep only one"
        )
    if radnn_file.is_file():
        return radnn_file.resolve(), "radnn"
    return mlx_dir.resolve(), "mlx"


def detect_configuration(
    model_folder: str | Path,
    *,
    folds: Sequence[int | str] | None = None,
    checkpoint_name: str = "checkpoint_final",
) -> str:
    """Read the plans configuration recorded in the first selected fold's checkpoint."""
    folder = Path(model_folder)
    selected = (
        auto_detect_folds(folder, checkpoint_name=checkpoint_name)
        if folds is None
        else model_metadata.validate_folds(folds)
    )
    target, kind = resolve_fold_checkpoint(folder / f"fold_{selected[0]}", checkpoint_name)
    if kind == "mlx":
        return read_inference_checkpoint_state(target).identity.configuration
    root = read_radnn_checkpoint_metadata(target)
    init_args = parse_mapping(root.get("init_args"), name="checkpoint init_args")
    return _string(init_args.get("configuration"), name="configuration")


def _has_fold_checkpoint(fold_dir: Path, checkpoint_name: str) -> bool:
    """Check the native directory and v1 file layouts without loading a checkpoint."""
    mlx_dir = fold_dir / checkpoint_name
    radnn_file = fold_dir / f"{checkpoint_name}{RADNN_CHECKPOINT_SUFFIX}"
    has_mlx = mlx_dir.is_dir()
    has_radnn = radnn_file.is_file() or (
        mlx_dir.is_file() and mlx_dir.suffix.lower() == RADNN_CHECKPOINT_SUFFIX
    )
    if has_mlx and has_radnn:
        raise ContractError(
            f"{fold_dir.name} contains both {checkpoint_name}/ and {radnn_file.name}; "
            "keep only one"
        )
    return has_mlx or has_radnn


def auto_detect_folds(
    model_folder: str | Path, *, checkpoint_name: str = "checkpoint_final",
) -> tuple[int | str, ...]:
    """List the folds selected by default for a native model folder.

    Returns sorted numeric IDs, or ``("all",)`` only when no numeric fold
    contains the requested checkpoint. This checks paths without reading
    weights. Loading the model validates the checkpoint contents.
    """
    _validate_checkpoint_name(checkpoint_name)
    folder = Path(model_folder)
    numeric: list[int] = []
    for candidate in folder.glob("fold_*"):
        if not candidate.is_dir():
            continue
        suffix = candidate.name.removeprefix("fold_")
        is_numeric = suffix.isascii() and suffix.isdecimal() and str(int(suffix)) == suffix
        if is_numeric and _has_fold_checkpoint(candidate, checkpoint_name):
            numeric.append(int(suffix))
    if numeric:
        return tuple(sorted(numeric))
    # An unused fold_all may be a separate conversion with a different layout.
    if _has_fold_checkpoint(folder / "fold_all", checkpoint_name):
        return ("all",)
    raise ContractError(f"no fold contains checkpoint {checkpoint_name!r}")


def _load_radnn_checkpoint(
    source: Path,
    *,
    fold: int | str,
    plans: PlansContract,
    plans_json: Mapping[str, object],
    configuration: str,
    source_profile: InferenceSourceProfile,
    precision: str,
    model: Network,
) -> InferenceCheckpointState:
    """Validate a RadNN v1 SafeTensors checkpoint and load its converted weights into ``model``."""
    raw = read_radnn_checkpoint(source)
    init_args = parse_mapping(raw.get("init_args"), name="checkpoint init_args")
    trainer_name = _string(raw.get("trainer_name"), name="trainer_name")
    recorded_configuration = _string(init_args.get("configuration"), name="configuration")
    recorded_fold = init_args.get("fold")
    if recorded_fold is not None:
        parsed_fold: int | str = (
            "all"
            if recorded_fold == "all"
            else parse_integer(recorded_fold, name="checkpoint fold")
        )
        if parsed_fold != fold:
            raise ContractError(f"checkpoint records fold {parsed_fold}, not fold {fold}")
    axes_raw = raw.get("inference_allowed_mirroring_axes")
    mirroring_axes = (
        ()
        if axes_raw is None
        else tuple(
            parse_integer(axis, name="mirroring axis")
            for axis in parse_sequence(axes_raw, name="inference_allowed_mirroring_axes")
        )
    )
    epoch_raw = raw.get("current_epoch")
    current_epoch = (
        None if epoch_raw is None else parse_integer(epoch_raw, name="current_epoch")
    )
    network_weights = parse_mapping(raw.get("network_weights"), name="network_weights")
    converted = convert_state_dict(network_weights)
    state = InferenceCheckpointState(
        identity=CheckpointIdentity(
            trainer_name=trainer_name,
            configuration=recorded_configuration,
            fold=fold,
        ),
        current_epoch=current_epoch,
        spatial_dims=len(plans.configuration.patch_size),
        inference_allowed_mirroring_axes=mirroring_axes,
        dropped_source_keys=converted.dropped_keys,
    )
    _validate_checkpoint_identity(
        state,
        configuration=configuration,
        fold=fold,
        plans_json=plans_json,
        source_profile=source_profile,
        precision=precision,
    )
    try:
        load_converted_state(model, converted)
    except ValueError as error:
        raise ContractError(f"checkpoint weights do not match the network: {error}") from error
    return state


def _validate_checkpoint_identity(
    state: InferenceCheckpointState,
    *,
    configuration: str,
    fold: int | str,
    plans_json: Mapping[str, object],
    source_profile: InferenceSourceProfile,
    precision: str,
) -> None:
    """Require a checkpoint's identity to match its folder, source profile and precision."""
    identity = state.identity
    validate_inference_model_identity(
        source_profile,
        plans_json=plans_json,
        trainer_name=identity.trainer_name,
        configuration=identity.configuration,
        precision=precision,
    )
    if identity.configuration != configuration or identity.fold != fold:
        raise ContractError("checkpoint configuration or fold does not match its folder")
