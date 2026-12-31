"""One-shot and reusable prediction for native MLX model folders.

The released models in ``nnunet_mlx.named_models`` run through the same path.
Prediction uses :class:`ModelFolderPredictor` with nnU-Net v2.8.1's
sliding-window accumulation and checkpoint mirroring. Label metadata uses the
package's shared dataset contract. Importing this module does not initialize MLX.

The operation reports failures as ``medmlx_core`` errors, whose type names reach
MCP clients. Each step re-raises the package's :class:`ContractError` as the
error for its kind of failure, with the same message and the ``ContractError``
as ``__cause__``.
"""

from __future__ import annotations

import gc
import math
import os
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Literal, cast

from medmlx_core.declarations import EstimateImage
from medmlx_core.files import PathLike
from medmlx_core.outputs import Artifact, OutputLabel, artifact
from medmlx_core.timing import record_seconds
from medmlx_core.weights import weights_revision

from nnunet_mlx.contracts import parse_boolean, parse_number, parse_sequence
from nnunet_mlx.errors import ContractError
from nnunet_mlx.medmlx_types import CaseAdapter, RunResult

if TYPE_CHECKING:
    from nnunet_mlx.model.folder import ModelBundle
    from nnunet_mlx.named_models._hub import NamedModel
    from nnunet_mlx.prediction.pipeline import ModelFolderPredictor

Failure = Literal["input", "asset", "dependency", "execution"]

# MedMLX runs and the prediction CLI accumulate windows in float16, as nnU-Net v2.8.1 does.
ACCUMULATION = "nnunet-fp16"

SEGMENTATION_STEM = "mask"
_PROBABILITY_STEM = "probabilities"
PROBABILITIES = f"{_PROBABILITY_STEM}.npz"
PROBABILITY_PROPERTIES = f"{_PROBABILITY_STEM}.pkl"
NIFTI_ENDINGS = (".nii.gz", ".nii")
SOURCE_FLOAT32 = "source-fp32"
_WEIGHTS_HINT = (
    "download a compatible native safetensors model folder from MedMLX "
    "and pass it as weights_path"
)


def dataset_labels(dataset_json: Mapping[str, object]) -> list[OutputLabel]:
    """Return the checkpoint's label table, including region-based label order."""

    from nnunet_mlx.data.labels import parse_dataset_label_semantics

    semantics = parse_dataset_label_semantics(dataset_json)
    return [label.to_payload() for label in semantics.label_table]


def output_kind(labels: Sequence[Mapping[str, object]]) -> str:
    """The label vocabulary defines the output kind even when a case is empty."""

    values = {cast(int, item["value"]) for item in labels}
    return "binary_mask" if labels and values == {0, 1} else "label_map"


@contextmanager
def _reported_as(failure: Failure) -> Generator[None]:
    """Re-raise the package's ContractError as the medmlx_core error for ``failure``.

    Error-class imports are deferred until a failure is reported, keeping request
    validation free of compute imports.
    """

    try:
        yield
    except ContractError as error:
        from medmlx_core.errors import (
            AssetNotReadyError,
            InvalidInputError,
            MissingDependencyError,
            ModelExecutionError,
        )

        kinds: dict[Failure, type[Exception]] = {
            "input": InvalidInputError,
            "asset": AssetNotReadyError,
            "dependency": MissingDependencyError,
            "execution": ModelExecutionError,
        }
        raise kinds[failure](str(error)) from error


def readiness() -> dict[str, object]:
    """Report whether the installed MLX satisfies the range every nnU-Net run requires.

    MedMLX checks Metal and run arguments itself and accepts any MLX from 0.32.4 below
    0.34; nnU-Net runs require ``>=0.32.5,<0.34``. This reads package metadata
    only and imports no MLX.
    """
    from nnunet_mlx.runtime import MLX_VERSION_SPEC, is_supported_mlx_version

    try:
        installed = version("mlx")
    except PackageNotFoundError:
        installed = None
    if not is_supported_mlx_version(installed):
        return {
            "ready": False,
            "reason": (
                f"nnunet-mlx runs require MLX {MLX_VERSION_SPEC}, found {installed or 'none'}"
            ),
            "setup_hint": f"Install 'mlx{MLX_VERSION_SPEC}' in this environment, for example by "
            "reinstalling medmlx[segment].",
        }
    return {"ready": True, "reason": None, "setup_hint": None}


def _validate_checkpoint_name(checkpoint_name: object) -> str:
    """Reject empty strings, path separators, NUL bytes, and relative directory components."""
    if (
        not isinstance(checkpoint_name, str)
        or not checkpoint_name
        or checkpoint_name in {".", ".."}
        or "/" in checkpoint_name
        or "\\" in checkpoint_name
        or "\x00" in checkpoint_name
    ):
        raise ContractError("checkpoint_name must name a checkpoint directory or file")
    return checkpoint_name


def _validate_nifti_file_ending(dataset_json: Mapping[str, object]) -> str:
    """Require a NIfTI dataset ``file_ending`` (case-insensitive) and return it verbatim."""
    file_ending = dataset_json.get("file_ending")
    if not isinstance(file_ending, str) or file_ending.casefold() not in NIFTI_ENDINGS:
        raise ContractError(
            f"MedMLX nnU-Net runs write NIfTI; dataset.json file_ending is {file_ending!r}"
        )
    return file_ending


def _check_preparation(
    folds: Sequence[int | str] | None, source_profile: str | None, precision: str,
    step_fraction: object, use_mirroring: object,
) -> tuple[int | str, ...] | None:
    """Check shared predictor options before either entry point resolves weights."""
    from nnunet_mlx.model.metadata import validate_folds
    from nnunet_mlx.prediction.source import resolve_inference_source_profile

    parse_boolean(use_mirroring, name="use_mirroring")
    selected = (
        None
        if folds is None
        else validate_folds(cast(Sequence[int | str], parse_sequence(folds, name="folds")))
    )
    step = parse_number(step_fraction, name="step_fraction")
    if not 0 < step <= 1:
        raise ContractError(f"step_fraction must be in (0, 1], got {step_fraction}")
    if precision not in ("fast-fp32", "fast-fp16", SOURCE_FLOAT32):
        raise ContractError(f"unsupported precision {precision!r}")
    if source_profile is not None:
        resolve_inference_source_profile(source_profile)
    return selected


def estimate_peak_bytes(
    *, arguments: Mapping[str, object], images: Sequence[EstimateImage],
    device: Mapping[str, object], reference_peak_bytes: int | None = None,
) -> int | None:
    """Allow room for the full uncropped inputs in addition to the measured peak.

    Named nnU-Net models have different folding, resampling and patch plans. Use
    their own reference peaks as the tile budget and reserve one FP32 grid per
    channel for the input stack. This intentionally overcounts the reference
    input and does not predict the nonzero crop from intensities.
    """
    if not reference_peak_bytes or not images or arguments.get("weights_path") is not None:
        return None
    if arguments.get("save_probabilities") or any(
        len(image["shape"]) != 3 or min(image["shape"]) <= 0 for image in images
    ):
        return None
    return reference_peak_bytes + 4 * sum(math.prod(image["shape"]) for image in images)


def validate_arguments(
    *, overwrite: object = False, use_mirroring: object = True, step_fraction: object = 0.5,
    precision: str = "fast-fp32", folds: Sequence[int | str] | None = None,
    fold: int | None = None, checkpoint_name: object = "checkpoint_final",
    save_probabilities: object = False, **_: object,
) -> None:
    """Apply the predictor's option checks before opening images or resolving weights."""
    with _reported_as("input"):
        parse_boolean(overwrite, name="overwrite")
        parse_boolean(save_probabilities, name="save_probabilities")
        _validate_checkpoint_name(checkpoint_name)
        _check_preparation(
            [fold] if fold is not None else folds, None, precision, step_fraction, use_mirroring,
        )


def check_request(
    image_paths: Sequence[PathLike],
    *,
    output_dir: PathLike,
    overwrite: object = False,
    folds: Sequence[int | str] | None = None,
    source_profile: str | None = None,
    precision: str = "fast-fp32",
    step_fraction: object = 0.5,
    use_mirroring: object = True,
    save_probabilities: object = False,
) -> tuple[list[Path], tuple[int | str, ...] | None]:
    """Check the arguments that need no model folder, before weights are resolved.

    Named models call this before downloading their model folder, so a typo fails
    at once. Returns the image paths and the validated folds.

    Raises:
        InvalidInputError: Missing or non-NIfTI images; non-boolean flags; invalid
            folds, ``step_fraction``, ``precision`` or ``source_profile``; or an
            ``output_dir`` that is not a directory.
    """
    with _reported_as("input"):
        paths = cast(object, image_paths)
        if not isinstance(paths, list | tuple) or not paths or not all(
            isinstance(path, str | os.PathLike) for path in cast(Sequence[object], paths)
        ):
            raise ContractError(
                "image_paths must be a non-empty list of NIfTI images, one per modality "
                "in channel order"
            )
        images = [Path(path).expanduser() for path in image_paths]
        for image in images:
            if not image.is_file():
                raise ContractError(f"Missing input image: {image}")
            if not image.name.lower().endswith(NIFTI_ENDINGS):
                raise ContractError(
                    f"nnU-Net input must be a NIfTI image (.nii or .nii.gz): {image}"
                )
        parse_boolean(overwrite, name="overwrite")
        parse_boolean(save_probabilities, name="save_probabilities")
        selected_folds = _check_preparation(
            folds, source_profile, precision, step_fraction, use_mirroring,
        )
        output = Path(output_dir).expanduser()
        if output.exists() and not output.is_dir():
            raise ContractError(f"output_dir must be a directory: {output}")
    return images, selected_folds


def run(
    *,
    weights_path: PathLike,
    image_paths: Sequence[PathLike],
    output_dir: PathLike,
    overwrite: bool = False,
    configuration: str | None = None,
    folds: Sequence[int | str] | None = None,
    checkpoint_name: str = "checkpoint_final",
    source_profile: str | None = None,
    precision: Literal["fast-fp32", "fast-fp16", "source-fp32"] = "fast-fp32",
    step_fraction: float = 0.5,
    use_mirroring: bool = True,
    save_probabilities: bool = False,
) -> RunResult:
    """Segment one case and restore the label map to the input image's grid.

    Args:
        weights_path: Local native MLX model folder. The released models in
            ``nnunet_mlx.named_models`` download theirs automatically. A folder
            such as the published ``MedMLX/nnunet-liver-mlx`` bundle contains
            ``plans.json``, ``dataset.json`` and
            ``fold_<n>/checkpoint_final/{state.json,weights.safetensors}`` for the
            selected folds. Pass the folder root as ``weights_path``.
            Conversion receipts are optional export metadata, not inference inputs.
        image_paths: NIfTI images (``.nii`` or ``.nii.gz``), one per channel in
            ``dataset.json`` channel-index order; released channel names are not
            unique (AutoPET's are CT and CT), so order identifies the channel.
            Filenames are unrestricted apart from the NIfTI ending.
        output_dir: Directory for the outputs; created if missing.
        overwrite: Replace existing outputs; input/output aliases are always refused.
        configuration: Plans configuration; when omitted, read from the first
            selected fold's checkpoint metadata.
        folds: Folds to ensemble; ``None`` discovers every numeric fold with the
            checkpoint, or ``["all"]`` when only ``fold_all`` is present.
        checkpoint_name: Checkpoint directory or v1 SafeTensors stem inside each
            fold; defaults to ``checkpoint_final``.
        source_profile: Compatibility profile; defaults to the nnU-Net v2.8.1 profile.
        precision: ``fast-fp32`` (default), ``fast-fp16``, or ``source-fp32`` to run MLX kernels
            on Metal in the pinned PyTorch CPU float32 operation order (only for
            the model profiles that admit it).
        step_fraction: Sliding-window step as a fraction of the patch, in (0, 1].
        use_mirroring: Apply the checkpoint's mirroring test-time augmentation.
        save_probabilities: Also write class or region probabilities and their properties.

    Returns:
        ``outputs`` maps ``mask`` to ``mask.nii.gz`` (or ``mask.nii``,
        following ``dataset.json``), a label map with the input's shape and
        geometry, and, with ``save_probabilities``, ``probabilities`` and
        ``probability_properties`` to ``probabilities.npz`` and
        ``probabilities.pkl``. ``artifacts`` describes the mask as a
        ``label_map`` (``binary_mask`` for a 0/1 label table) with the
        checkpoint's labels on the input grid, and the probabilities as a
        ``scalar_field`` on the image reader's array grid. ``details`` holds the
        label table, selected options, checkpoint signatures and timings.

    Raises:
        InvalidInputError: Missing or non-NIfTI images; non-boolean flags; invalid
            folds, ``step_fraction``, ``precision`` or ``source_profile``; an
            ``output_dir`` that is a file; existing outputs without ``overwrite``.
        AssetNotReadyError: A missing model folder, or one whose files,
            configuration, folds or checkpoints are missing, malformed,
            unsupported, or inconsistent with the selected configuration and profile.
        MissingDependencyError: MLX is missing, is outside >=0.32.5,<0.34, or has
            no usable accelerator.
        ModelExecutionError: Reading, predicting or publishing the case failed,
            including images that do not give the model's channel count.
    """

    return segment_case(
        weights_path=weights_path, image_paths=image_paths, output_dir=output_dir,
        overwrite=overwrite, configuration=configuration, folds=folds,
        checkpoint_name=checkpoint_name, source_profile=source_profile, precision=precision,
        step_fraction=step_fraction, use_mirroring=use_mirroring,
        save_probabilities=save_probabilities,
    )


def segment_case(
    *,
    prepared: ModelFolderPredictor | None = None,
    case_adapter: CaseAdapter | None = None,
    named_model: NamedModel | None = None,
    download_id: str | None = None,
    patch_size: tuple[int, ...] | None = None,
    grid_of: str = "image_paths",
    weights_path: PathLike | Callable[[], PathLike],
    image_paths: Sequence[PathLike],
    output_dir: PathLike,
    overwrite: bool = False,
    configuration: str | None = None,
    folds: Sequence[int | str] | None = None,
    checkpoint_name: str = "checkpoint_final",
    source_profile: str | None = None,
    precision: Literal["fast-fp32", "fast-fp16", "source-fp32"] = "fast-fp32",
    step_fraction: float = 0.5,
    use_mirroring: bool = True,
    save_probabilities: bool = False,
) -> RunResult:
    """Segment one case through the shared publication path, optionally with loaded state.

    ``grid_of`` names the caller's input argument whose grid the mask is on.
    A callable ``weights_path`` resolves the model folder after request validation.
    """
    from nnunet_mlx.plans import read_json_object
    from nnunet_mlx.prediction.source import DEFAULT_INFERENCE_SOURCE_PROFILE

    images, selected_folds = check_request(
        image_paths,
        output_dir=output_dir,
        overwrite=overwrite,
        folds=folds,
        source_profile=source_profile,
        precision=precision,
        step_fraction=step_fraction,
        use_mirroring=use_mirroring,
        save_probabilities=save_probabilities,
    )
    with _reported_as("input"):
        _validate_checkpoint_name(checkpoint_name)
        if case_adapter is not None and (len(images) != 1 or save_probabilities):
            raise ContractError("Case adapters require one image and label-only output")
    output = Path(output_dir).expanduser()
    from nnunet_mlx.prediction.export import (
        ExportedFiles,
        completion_receipt_path,
        require_prediction_destination,
    )

    prefix = output / SEGMENTATION_STEM

    def check_destination(ending: str) -> ExportedFiles:
        files = ExportedFiles(
            output / f"{SEGMENTATION_STEM}{ending}", probabilities=output / PROBABILITIES,
            properties=output / PROBABILITY_PROPERTIES,
        )
        with _reported_as("input"):
            require_prediction_destination(
                files, overwrite=overwrite, input_files=images,
                extra_paths=(completion_receipt_path(prefix),),
            )
        return files

    if not isinstance(weights_path, str | os.PathLike):
        import numpy as np
        from medmlx_core.volumes import inspect_volume, read_volume
        from medmlx_core.weights import cached_weights

        # Released models write compressed NIfTI. Recheck the actual dataset
        # ending below for local overrides and changes during the download.
        check_destination(".nii.gz")
        # Avoid a second voxel read unless the case would trigger a download.
        downloading = download_id is not None and cached_weights(download_id) is None
        for image in images:
            if downloading:
                read_volume(image, role="image_path", dtype=np.float32)
            else:
                inspect_volume(image)
        weights_path = weights_path()
    folder = Path(cast(PathLike, weights_path)).expanduser()
    with _reported_as("asset"):
        if prepared is None:
            if not folder.is_dir():
                raise ContractError(
                    f"nnU-Net model folder does not exist: {folder}; {_WEIGHTS_HINT}"
                )
            if not (folder / "dataset.json").is_file():
                raise ContractError(f"model folder lacks dataset.json: {folder}; {_WEIGHTS_HINT}")
            dataset_json = read_json_object(folder / "dataset.json")
        else:
            dataset_json = prepared.bundle.dataset_json
        file_ending = _validate_nifti_file_ending(dataset_json)
    if configuration is None:
        from nnunet_mlx.model.folder import detect_configuration

        with _reported_as("asset"):
            configuration = (
                prepared.bundle.plans.configuration.name
                if prepared is not None
                else detect_configuration(
                    folder, folds=selected_folds, checkpoint_name=checkpoint_name
                )
            )
    if source_profile is None:
        source_profile = DEFAULT_INFERENCE_SOURCE_PROFILE
    generation = check_destination(file_ending)
    targets = {"mask": generation.segmentation}
    if save_probabilities:
        targets["probabilities"] = output / PROBABILITIES
        targets["probability_properties"] = output / PROBABILITY_PROPERTIES

    from nnunet_mlx.runtime import import_mlx, runtime_info

    with _reported_as("dependency"):
        backend = runtime_info().backend
        mx, _ = import_mlx()
    started = perf_counter()
    bundle: ModelBundle | None = None
    case_predictor: ModelFolderPredictor | None = None
    try:
        if prepared is None:
            from nnunet_mlx.model.folder import load_model_bundle

            mx.reset_peak_memory()
            with _reported_as("asset"):
                bundle = load_model_bundle(
                    folder,
                    configuration=configuration,
                    folds=selected_folds,
                    checkpoint_name=checkpoint_name,
                    source_profile=source_profile,
                    precision=precision,
                )
                if bundle.dataset_json != dataset_json:
                    raise ContractError("Model dataset changed while loading; load the model again")
        else:
            bundle = prepared.bundle

        with _reported_as("asset"):
            # Bind labels to the loaded head order. Dictionary equality ignores order.
            if named_model is None:
                labels = dataset_labels(bundle.dataset_json)
            else:
                from nnunet_mlx.named_models._hub import exported_labels

                labels = exported_labels(named_model, bundle.dataset_json)
        if prepared is None:
            from nnunet_mlx.prediction.pipeline import ModelFolderPredictor

            if not use_mirroring:
                bundle = replace(bundle, mirroring_axes=())
            model_load_s = perf_counter() - started
            record_seconds("loading", model_load_s)
            with _reported_as("execution"):
                case_predictor = ModelFolderPredictor(
                    bundle, step_fraction=step_fraction, accumulation=ACCUMULATION,
                    patch_size=patch_size,
                )
        else:
            case_predictor = prepared
            model_load_s = 0.0
        mask_metadata: dict[str, object] = {}
        with _reported_as("execution"):
            if case_adapter is None:
                result = case_predictor.predict_case(
                    images,
                    prefix,
                    save_probabilities=save_probabilities,
                    overwrite=overwrite,
                    probability_stem=_PROBABILITY_STEM,
                )
            else:
                result, mask_shape, mask_dtype = case_predictor.predict_checked_case(
                    images[0], prefix, generation, case_adapter, overwrite=overwrite,
                )
                mask_metadata.update(shape=list(mask_shape), dtype=mask_dtype)
        metrics: dict[str, object] = {}
        if result.metrics is not None:
            record_seconds("preprocessing", result.metrics.preprocessing_s)
            record_seconds("inference", result.metrics.tile_inference_s)
            metrics = {
                key: list(cast(tuple[int, ...], value)) if isinstance(value, tuple) else value
                for key, value in result.metrics.to_payload().items()
            }
        metrics.update(
            model_load_s=model_load_s,
            total_wall_s=perf_counter() - started,
            peak_memory_bytes=int(mx.get_peak_memory()),
        )
        artifacts: dict[str, Artifact] = {
            "mask": artifact(
                kind=output_kind(labels), coordinate_space="image_physical", grid_of=grid_of,
                labels=labels,
            ),
        }
        if save_probabilities:
            # nnU-Net's preprocessed (cropped, resampled) grid, which is not written.
            artifacts["probabilities"] = artifact(
                kind="scalar_field", coordinate_space="unresolved",
            )
        payload: RunResult = {
            "outputs": {role: path.resolve().as_posix() for role, path in targets.items()},
            "artifacts": artifacts,
            "details": {
                "weights_revision": weights_revision(folder),
                "labels": labels,
                "configuration": configuration,
                "source_profile": source_profile,
                "precision": precision,
                "folds": list(bundle.folds),
                "checkpoints": [item.to_payload() for item in bundle.checkpoints],
                "mirroring_axes": list(bundle.mirroring_axes),
                "step_fraction": step_fraction,
                "accumulation": result.accumulation,
                "decoding": result.decoding,
                "save_probabilities": save_probabilities,
                "backend": backend,
                "preprocessed_shape": list(result.preprocessed_shape),
                "metrics": metrics,
            },
        }
        if case_adapter is not None:
            cast(dict[str, object], artifacts["mask"]).update(mask_metadata)
            payload["details"]["tensor_adapter"] = case_adapter.__name__
        if named_model is not None:
            from copy import deepcopy

            # Do not let callers mutate the resident predictor's training metadata.
            payload["details"]["training_labels"] = deepcopy(
                cast(dict[str, object], bundle.dataset_json["labels"])
            )
            if named_model.regions_class_order is not None:
                payload["details"]["regions_class_order"] = list(named_model.regions_class_order)
        return payload
    finally:
        if prepared is None:
            case_predictor = None
            bundle = None
            gc.collect()
            mx.clear_cache()



def _source_signature(
    folder: Path, checkpoint_name: str, folds: Sequence[int | str],
) -> tuple[tuple[str, int, int, int, int, int], ...]:
    """Detect ordinary model/configuration edits for selected folds without hashing weights."""
    paths = [folder / "plans.json", folder / "dataset.json"]
    for fold in folds:
        fold_dir = folder / f"fold_{fold}"
        if not fold_dir.is_dir():
            continue
        fold_plans = fold_dir / "plans.json"
        if fold_plans.is_file():
            paths.append(fold_plans)
        mlx_dir = fold_dir / checkpoint_name
        radnn_file = fold_dir / f"{checkpoint_name}.safetensors"
        if mlx_dir.is_dir():
            paths.extend((mlx_dir / "state.json", mlx_dir / "weights.safetensors"))
        elif mlx_dir.is_file() and mlx_dir.suffix.lower() == ".safetensors":
            paths.append(mlx_dir)
        if radnn_file != mlx_dir and radnn_file.is_file():
            paths.append(radnn_file)
    result: list[tuple[str, int, int, int, int, int]] = []
    for path in paths:
        try:
            info = path.stat()
        except OSError as error:
            raise ContractError(f"Model source is unavailable: {path}") from error
        result.append((str(path.relative_to(folder)), info.st_dev, info.st_ino,
                       info.st_size, info.st_mtime_ns, info.st_ctime_ns))
    return tuple(result)


@dataclass(frozen=True)
class _Preparation:
    """Immutable admitted model and inference choices for a prepared lifetime."""

    folder: Path
    configuration: str
    folds: tuple[int | str, ...] | None
    checkpoint_name: str
    source_profile: str
    precision: Literal["fast-fp32", "fast-fp16", "source-fp32"]
    step_fraction: float
    use_mirroring: bool


class NnUNetModel:
    """One loaded model and configuration reused for serial cases until closed.

    :meth:`run` has the :func:`run` contract for the per-case arguments.
    Model files must remain unchanged while loaded. Metadata signatures detect
    ordinary replacements/edits before each case; load again after changing
    weights or configuration. Inputs, predictions and output staging belong to
    each call, and no per-case tensor is stored on this object. Per-case
    ``model_load_s`` is zero; ``peak_memory_bytes`` covers loading through that
    case rather than resetting the MLX peak between cases.
    """

    def __init__(
        self, *, weights_path: PathLike | Callable[[], PathLike], configuration: str | None = None,
        folds: Sequence[int | str] | None = None, checkpoint_name: str = "checkpoint_final",
        source_profile: str | None = None,
        precision: Literal["fast-fp32", "fast-fp16", "source-fp32"] = "fast-fp32",
        step_fraction: float = 0.5, use_mirroring: bool = True,
        patch_size: tuple[int, ...] | None = None,
    ) -> None:
        """Load and bind the selected model once; cases are supplied to :meth:`run`."""
        from nnunet_mlx.model.folder import (
            auto_detect_folds,
            detect_configuration,
            load_model_bundle,
        )
        from nnunet_mlx.plans import read_json_object
        from nnunet_mlx.prediction.pipeline import ModelFolderPredictor
        from nnunet_mlx.prediction.source import DEFAULT_INFERENCE_SOURCE_PROFILE
        from nnunet_mlx.runtime import import_mlx, runtime_info

        resolved_profile = (
            DEFAULT_INFERENCE_SOURCE_PROFILE if source_profile is None else source_profile
        )
        with _reported_as("input"):
            _validate_checkpoint_name(checkpoint_name)
            selected_folds = _check_preparation(
                folds, source_profile, precision, step_fraction, use_mirroring,
            )
        if not isinstance(weights_path, str | os.PathLike):
            weights_path = weights_path()
        folder = Path(cast(PathLike, weights_path)).expanduser().absolute()
        with _reported_as("asset"):
            if not folder.is_dir():
                raise ContractError(
                    f"nnU-Net model folder does not exist: {folder}; {_WEIGHTS_HINT}"
                )
            if not (folder / "dataset.json").is_file():
                raise ContractError(f"model folder lacks dataset.json: {folder}; {_WEIGHTS_HINT}")
            dataset_json = read_json_object(folder / "dataset.json")
            dataset_labels(dataset_json)
            _validate_nifti_file_ending(dataset_json)
            monitored_folds = (
                auto_detect_folds(folder, checkpoint_name=checkpoint_name)
                if selected_folds is None
                else selected_folds
            )
            resolved_configuration = (
                detect_configuration(
                    folder, folds=monitored_folds, checkpoint_name=checkpoint_name
                )
                if configuration is None
                else configuration
            )
        self._options = _Preparation(
            folder, resolved_configuration, selected_folds, checkpoint_name,
            resolved_profile, precision, step_fraction, use_mirroring,
        )
        self._monitored_folds = monitored_folds
        options = self._options
        with _reported_as("dependency"):
            runtime_info()
            mx, _ = import_mlx()
        mx.reset_peak_memory()
        with _reported_as("asset"):
            self._signature = _source_signature(
                options.folder, checkpoint_name, self._monitored_folds
            )
            bundle = load_model_bundle(
                options.folder, configuration=options.configuration, folds=options.folds,
                checkpoint_name=checkpoint_name, source_profile=options.source_profile,
                precision=precision,
            )
            if (
                _source_signature(options.folder, checkpoint_name, self._monitored_folds)
                != self._signature
            ):
                raise ContractError("Model files changed while loading; load the model again")
        if not use_mirroring:
            bundle = replace(bundle, mirroring_axes=())
        with _reported_as("execution"):
            self._state: ModelFolderPredictor | None = ModelFolderPredictor(
                bundle, step_fraction=step_fraction, accumulation=ACCUMULATION,
                patch_size=patch_size,
            )

    def run(
        self, *, image_paths: Sequence[PathLike], output_dir: PathLike,
        overwrite: bool = False, save_probabilities: bool = False,
    ) -> RunResult:
        """Segment one case with the one-shot geometry and publication checks."""
        return self.segment_case(
            image_paths=image_paths, output_dir=output_dir, overwrite=overwrite,
            save_probabilities=save_probabilities,
        )

    def segment_case(
        self, *, image_paths: Sequence[PathLike], output_dir: PathLike, overwrite: bool,
        save_probabilities: bool = False, grid_of: str = "image_paths",
        case_adapter: CaseAdapter | None = None,
        named_model: NamedModel | None = None,
    ) -> RunResult:
        """Segment one case; ``grid_of`` names the caller's input argument for the mask grid.

        Raises:
            RuntimeError: The model is closed.
        """
        options = self._options
        state = self._state
        if state is None:
            raise RuntimeError("nnU-Net model is closed")
        with _reported_as("asset"):
            if (
                _source_signature(options.folder, options.checkpoint_name, self._monitored_folds)
                != self._signature
            ):
                raise ContractError("Model files changed after loading; load the model again")
        return segment_case(
            prepared=state, named_model=named_model, grid_of=grid_of, weights_path=options.folder,
            case_adapter=case_adapter,
            image_paths=image_paths,
            output_dir=output_dir, overwrite=overwrite, save_probabilities=save_probabilities,
            configuration=options.configuration, folds=options.folds,
            checkpoint_name=options.checkpoint_name,
            source_profile=options.source_profile, precision=options.precision,
            step_fraction=options.step_fraction, use_mirroring=options.use_mirroring,
        )

    def close(self) -> None:
        """Release the model; later :meth:`run` calls raise ``RuntimeError``."""
        self._state = None

    def __enter__(self) -> NnUNetModel:
        """Return this model for a ``with`` block that closes it on exit."""
        return self

    def __exit__(self, *args: object) -> None:
        """Close the model."""
        self.close()


def load_model(
    *, weights_path: PathLike | Callable[[], PathLike], configuration: str | None = None,
    folds: Sequence[int | str] | None = None, checkpoint_name: str = "checkpoint_final",
    source_profile: str | None = None,
    precision: Literal["fast-fp32", "fast-fp16", "source-fp32"] = "fast-fp32",
    step_fraction: float = 0.5,
    use_mirroring: bool = True, patch_size: tuple[int, ...] | None = None,
) -> NnUNetModel:
    """Load a converted model folder once to segment several cases.

    A callable ``weights_path`` resolves the folder after option validation.
    Other arguments mean what they mean in :func:`run`. The returned model's
    ``run`` takes the per-case ones. Close it, or use it as a context manager.
    """
    return NnUNetModel(
        weights_path=weights_path, configuration=configuration, folds=folds,
        checkpoint_name=checkpoint_name, source_profile=source_profile, precision=precision,
        step_fraction=step_fraction, use_mirroring=use_mirroring, patch_size=patch_size,
    )
