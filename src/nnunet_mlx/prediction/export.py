"""nnU-Net probability restoration and geometry-aware prediction export."""

from __future__ import annotations

import json
import pickle
import platform
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from importlib.metadata import PackageNotFoundError, version
from itertools import product
from math import prod
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, cast

import numpy as np
import numpy.typing as npt
from medmlx_core.timing import measure_stage
from medmlx_core.volume_workspace import VolumeWorkspace

from nnunet_mlx import __version__
from nnunet_mlx.contracts import parse_mapping, parse_number
from nnunet_mlx.data.labels import LabelSemantics, parse_dataset_label_semantics
from nnunet_mlx.data.resampling import resample_probabilities_or_data
from nnunet_mlx.errors import ContractError
from nnunet_mlx.kernels.metal_restore import (
    FusedRestoreRangeError,
    device_class_restore_supported,
    resample_class_logits_argmax_optimized,
    resample_device_logits_argmax,
    restore_mapped_logits,
)
from nnunet_mlx.plans import PlansContract
from nnunet_mlx.prediction.inference import (
    ArrayPredictor,
    LogitArray,
    accumulate_mapped_folds,
    device_logits_to_host,
    logits_to_probabilities,
    probabilities_to_segmentation,
)
from nnunet_mlx.prediction.sliding_window import (
    InputArray,
    predict_labels,
    predict_restored_labels,
)
from nnunet_mlx.storage.filesystem import publish_files
from nnunet_mlx.storage.imageio import (
    image_reader_output_sidecar,
    validate_segmentation_geometry,
    write_segmentation,
)
from nnunet_mlx.storage.probability_archive import write_probability_archive
from nnunet_mlx.storage.properties import load_properties_pickle

if TYPE_CHECKING:
    from mlx.core import array

type FloatArray = npt.NDArray[np.float32]

# Bump only when prediction, export, or continuation equivalence changes.
PREDICTION_CONTRACT_VERSION = 6
COMPLETION_RECEIPT_SCHEMA_VERSION = 3
_PROBABILITY_CHUNK_BYTES = 16 * 1024 * 1024
_ENSEMBLE_SLAB_BYTES = 256 << 20


@dataclass(frozen=True, slots=True)
class RestoredPrediction:
    """Prediction in the selected reader's array grid, before file writing.

    ``segmentation`` is ``(D, H, W)`` uint16 labels (a singleton leading axis for
    2-D images); ``probabilities`` is ``(C, D, H, W)`` float32 or ``None``. For
    ``NibabelIOWithReorient`` this is the reoriented reader grid; the segmentation
    writer restores the source orientation, while saved probabilities retain the
    reader grid and its geometry in the properties sidecar.
    """

    segmentation: npt.NDArray[np.uint16]
    probabilities: FloatArray | None


@dataclass(frozen=True, slots=True)
class ExportedFiles:
    """Paths of one prediction's outputs; a path is ``None`` when that file is not written.

    ``image_properties`` is the geometry sidecar some writers emit (TIFF);
    ``probabilities`` (``.npz``) and ``properties`` (``.pkl``) exist only when
    probabilities are saved.
    """

    segmentation: Path
    image_properties: Path | None = None
    probabilities: Path | None = None
    properties: Path | None = None

    @property
    def paths(self) -> tuple[Path, ...]:
        """Return all nonempty paths belonging to the prediction output."""
        return tuple(
            path
            for path in (
                self.segmentation,
                self.image_properties,
                self.probabilities,
                self.properties,
            )
            if path is not None
        )

    def to_payload(self) -> dict[str, object]:
        """Serialize output paths, retaining None for omitted artifacts."""
        return {
            "segmentation": str(self.segmentation),
            "image_properties": (
                None if self.image_properties is None else str(self.image_properties)
            ),
            "probabilities": (
                None if self.probabilities is None else str(self.probabilities)
            ),
            "properties": None if self.properties is None else str(self.properties),
        }


def prediction_output_files(
    output_prefix: str | Path,
    *,
    file_ending: str,
    image_reader_writer: str,
    save_probabilities: bool,
    probability_stem: str | None = None,
) -> ExportedFiles:
    """Return the complete output-file contract for one raw prediction."""

    prefix = Path(output_prefix)
    if not file_ending.startswith("."):
        raise ContractError("dataset file ending must start with a dot")
    segmentation = Path(f"{prefix}{file_ending}")
    probability_prefix = prefix
    if probability_stem is not None:
        if Path(probability_stem).name != probability_stem or probability_stem in {"", ".", ".."}:
            raise ContractError("probability_stem must be a filename stem")
        probability_prefix = prefix.with_name(probability_stem)
    return ExportedFiles(
        segmentation=segmentation,
        image_properties=image_reader_output_sidecar(
            image_reader_writer, segmentation
        ),
        probabilities=Path(f"{probability_prefix}.npz") if save_probabilities else None,
        properties=Path(f"{probability_prefix}.pkl") if save_probabilities else None,
    )


def restore_prediction(
    logits: npt.NDArray[np.generic],
    properties: Mapping[str, object],
    plans: PlansContract,
    semantics: LabelSemantics,
    *,
    return_probabilities: bool,
) -> RestoredPrediction:
    """Reverse nnU-Net preprocessing: resample, uncrop, then transpose.

    Args:
        logits: Finite ``(C, S0, S1, S2)`` float logits at the plans' spacing and axis
            order, with ``C == semantics.output_channels``.
        properties: Preprocessing properties; needs ``spacing`` (mm, raw axis order),
            ``shape_before_cropping``, ``bbox_used_for_cropping`` and
            ``shape_after_cropping_and_before_resampling``.
        plans: Parsed plans supplying the transposes, target spacing and the
            probability-resampling settings.
        semantics: Dataset label semantics (class or region based).
        return_probabilities: Also return softmax (class) or sigmoid (region)
            probabilities on the reader's grid. For class models the uncropped
            border is background (channel 0 = 1); for region models it is 0.
            For class models, this option also selects argmax after float32
            softmax rather than argmax of logits; rounding at near ties can
            therefore change the segmentation, matching the upstream paths.

    Raises:
        ContractError: If the logits or properties violate the contract.
    """

    values = np.asarray(logits)
    if (
        values.ndim != 4
        or any(dim < 1 for dim in values.shape)
        or int(values.shape[0]) != semantics.output_channels
    ):
        raise ContractError("prediction logits do not match the nnU-Net output contract")
    if not np.issubdtype(values.dtype, np.floating):
        raise ContractError("prediction logits must be finite floating-point values")
    shape_before, crop_shape, bounding_box = _crop_geometry(properties)
    decode_probabilities = return_probabilities or semantics.has_regions
    if decode_probabilities and not np.isfinite(values).all():
        raise ContractError("prediction logits must be finite floating-point values")
    current, original = _prediction_resampling_spacings(properties, plans)
    resampling = (crop_shape, current, original, plans.configuration.probability_resampling)

    restored_probabilities = None
    if not decode_probabilities:
        cropped_segmentation = resample_class_logits_argmax_optimized(values, *resampling)
    else:
        restored_values = resample_probabilities_or_data(values, *resampling)
        cropped_segmentation, restored_probabilities = _restore_probability_chunks(
            restored_values, shape_before, bounding_box, plans, semantics,
            return_probabilities=return_probabilities,
        )

    segmentation = _uncrop_segmentation(cropped_segmentation, shape_before, bounding_box, plans)
    return RestoredPrediction(
        segmentation=segmentation,
        probabilities=restored_probabilities,
    )


def _restore_probability_chunks(
    values: FloatArray,
    shape_before: tuple[int, int, int],
    bounding_box: Sequence[tuple[int, int]],
    plans: PlansContract,
    semantics: LabelSemantics,
    *,
    return_probabilities: bool,
) -> tuple[npt.NDArray[np.uint16], FloatArray | None]:
    """Normalize all-class spatial blocks directly into the final reader grid.

    Resampling supplies C-contiguous logits but may alias the caller; each block
    therefore owns its normalization buffer. Only the requested final probability
    array is volume-sized. Region label-only requests keep no probability volume.
    """
    crop_shape = values.shape[1:]
    _validate_crop_shape(crop_shape, bounding_box)
    segmentation = np.empty(crop_shape, dtype=np.uint16)
    probabilities = None
    destination = None
    if return_probabilities:
        reader_shape = tuple(shape_before[axis] for axis in plans.transpose_backward)
        probabilities = np.zeros((semantics.output_channels, *reader_shape), dtype=np.float32)
        if not semantics.has_regions:
            probabilities[0] = 1
        # Inverse-transpose views let blocks land directly in the one contiguous
        # reader-order result, without a second uncropped probability allocation.
        uncropped = probabilities.transpose((0, *(axis + 1 for axis in plans.transpose_forward)))
        destination = uncropped[
            (slice(None), *(slice(start, stop) for start, stop in bounding_box))
        ]
    remaining = max(1, _PROBABILITY_CHUNK_BYTES // (semantics.output_channels * values.itemsize))
    block = [1, 1, 1]
    for axis in (2, 1, 0):
        block[axis] = min(crop_shape[axis], remaining)
        remaining = max(1, remaining // block[axis])
    for starts in product(*(
        range(0, size, step) for size, step in zip(crop_shape, block, strict=True)
    )):
        slices = tuple(
            slice(start, min(start + step, size))
            for start, step, size in zip(starts, block, crop_shape, strict=True)
        )
        selected = values[(slice(None), *slices)]
        singleton = not semantics.has_regions and selected.size == semantics.output_channels
        if singleton and prod(crop_shape) > 1:
            # The full C-order source sums classes along a non-fast axis. Two
            # spatial lanes preserve that reduction order even at a one-voxel tail.
            selected = np.concatenate((selected, selected), axis=-1)
        current = logits_to_probabilities(selected, has_regions=semantics.has_regions)
        if singleton:
            current = current[..., :1]
        segmentation[slices] = probabilities_to_segmentation(
            current, regions_class_order=semantics.regions_class_order,
        )
        if destination is not None:
            destination[(slice(None), *slices)] = current
    return segmentation, probabilities


def predict_same_grid_segmentation(
    predictor: ArrayPredictor,
    data: InputArray,
    properties: Mapping[str, object],
    plans: PlansContract,
    semantics: LabelSemantics,
) -> RestoredPrediction | None:
    """Stream labels for one 3-D class fold with no logit-grid resampling.

    Return ``None`` for ensembles, regions, 2-D models or changed spatial grids;
    those cases must restore or average scores before choosing labels. Call only
    when neither probabilities nor host logits were requested. Tile arithmetic,
    crop restoration and inverse transposition match the existing logit path.
    """
    if (
        len(predictor.models) != 1
        or len(predictor.patch_size) != 3
        or semantics.has_regions
        or semantics.output_channels > np.iinfo(np.uint16).max
    ):
        return None
    if data.shape[1:] != _crop_shape(properties):
        return None
    shape_before = _shape(properties.get("shape_before_cropping"), name="shape_before_cropping")
    bounding_box = _bounding_box(properties.get("bbox_used_for_cropping"), shape_before)
    cropped = predict_labels(
        predictor.models[0], data, patch_size=predictor.patch_size,
        num_classes=predictor.num_outputs, mirroring_axes=predictor.mirroring_axes,
        step_fraction=predictor.step_fraction, accumulation=predictor.accumulation,
    )
    return RestoredPrediction(
        segmentation=_uncrop_segmentation(cropped, shape_before, bounding_box, plans),
        probabilities=None,
    )


def predict_streaming_restored_segmentation(
    predictor: ArrayPredictor,
    data: InputArray,
    properties: Mapping[str, object],
    plans: PlansContract,
    semantics: LabelSemantics,
    *,
    background_override: float | None = None,
) -> RestoredPrediction | None:
    """Stream order-1 restored labels for one 3-D class fold without full device logits."""
    if (
        len(predictor.models) != 1
        or len(predictor.patch_size) != 3
        or semantics.has_regions
        or semantics.output_channels > np.iinfo(np.uint16).max
    ):
        return None
    shape_before = _shape(properties.get("shape_before_cropping"), name="shape_before_cropping")
    crop_shape = _crop_shape(properties)
    bounding_box = _bounding_box(properties.get("bbox_used_for_cropping"), shape_before)
    if data.shape[1:] == crop_shape:
        if background_override is not None:
            return None
        return predict_same_grid_segmentation(predictor, data, properties, plans, semantics)
    current, original = _prediction_resampling_spacings(properties, plans)
    if not device_class_restore_supported(
        data.shape[1:], crop_shape, current, original,
        plans.configuration.probability_resampling, classes=semantics.output_channels,
    ):
        return None
    try:
        cropped = predict_restored_labels(
            predictor.models[0], data, patch_size=predictor.patch_size,
            num_classes=predictor.num_outputs, target_shape=crop_shape,
            mirroring_axes=predictor.mirroring_axes, step_fraction=predictor.step_fraction,
            accumulation=predictor.accumulation, background_override=background_override,
        )
    except FusedRestoreRangeError:
        return None
    return RestoredPrediction(
        segmentation=_uncrop_segmentation(cropped, shape_before, bounding_box, plans),
        probabilities=None,
    )


def infer_prediction(
    predictor: ArrayPredictor, data: InputArray, properties: Mapping[str, object],
    plans: PlansContract, semantics: LabelSemantics, *, host_logits: bool,
) -> tuple[LogitArray | RestoredPrediction, float]:
    """Return host logits or restore 3-D class labels on Metal.

    Use bounded slabs for unsupported device restoration and requests that
    need scores. Timing covers device restoration after the fold average.
    """
    if host_logits or semantics.has_regions or len(predictor.patch_size) != 3:
        return predictor.predict_logits_from_preprocessed_data(data), 0.0
    crop_shape = _crop_shape(properties)
    current, original = _prediction_resampling_spacings(properties, plans)
    if not device_class_restore_supported(
        data.shape[1:], crop_shape, current, original,
        plans.configuration.probability_resampling, classes=semantics.output_channels,
    ):
        return predictor.predict_logits_from_preprocessed_data(data), 0.0
    streamed = predict_streaming_restored_segmentation(
        predictor, data, properties, plans, semantics,
    )
    if streamed is not None:
        return streamed, 0.0
    if len(predictor.models) > 1 and should_map_fold_scores(predictor, data):
        return predict_mapped_ensemble(predictor, data, properties, plans, semantics)
    # Fold averaging synchronizes the device logits before the restoration timer.
    device_logits = predictor.predict_device_logits_from_preprocessed_data(data)
    restoring = perf_counter()
    restored = restore_device_segmentation(device_logits, properties, plans, semantics)
    restoration_s = perf_counter() - restoring
    return (restored if restored is not None else device_logits_to_host(device_logits),
            restoration_s)


def should_map_fold_scores(predictor: ArrayPredictor, data: InputArray) -> bool:
    """Reserve most of the MLX budget for the current network, tile buffers and restoration."""
    from nnunet_mlx.runtime import import_mlx

    mx, _ = import_mlx()
    headroom = max(0, mx.get_memory_limit() - mx.get_active_memory())
    itemsize = 2 if predictor.accumulation == "nnunet-fp16" else 4
    total_bytes = prod(data.shape[1:]) * predictor.num_outputs * itemsize
    # The score volume can coexist with a second copy during slice updates.
    # Leave at least three quarters of the headroom for the model and stitching.
    return total_bytes > headroom // 8


def predict_mapped_ensemble(
    predictor: ArrayPredictor, data: InputArray, properties: Mapping[str, object],
    plans: PlansContract, semantics: LabelSemantics,
    *, background_override: float | None = None,
) -> tuple[RestoredPrediction, float]:
    """Restore a large class ensemble while the per-case score map is open."""
    if semantics.has_regions:
        raise ContractError("mapped ensemble restoration requires a class model")
    if len(predictor.patch_size) != 3 or data.ndim != 4:
        raise ContractError("mapped ensemble restoration requires 3-D volume data")
    if (
        semantics.output_channels != predictor.num_outputs
        or semantics.output_channels > np.iinfo(np.uint16).max + 1
    ):
        raise ContractError("mapped ensemble restoration does not match output channels")
    shape_before, target, bounding_box = _crop_geometry(properties)
    current, original = _prediction_resampling_spacings(properties, plans)
    labels = np.empty(target, dtype=np.uint16) if data.shape[1:] == target else None
    dtype = np.float16 if predictor.accumulation == "nnunet-fp16" else np.float32
    with VolumeWorkspace() as workspace:
        totals = workspace.empty((*data.shape[1:], predictor.num_outputs), dtype=dtype)
        accumulate_mapped_folds(
            predictor, data, totals, labels=labels, background_override=background_override,
        )
        restoring = perf_counter()
        if labels is None:
            if device_class_restore_supported(
                data.shape[1:], target, current, original,
                plans.configuration.probability_resampling, classes=semantics.output_channels,
            ):
                labels = restore_mapped_logits(totals, target, slab_bytes=_ENSEMBLE_SLAB_BYTES)
            if labels is None:
                restored = restore_prediction(
                    np.moveaxis(totals, -1, 0), properties, plans, semantics,
                    return_probabilities=False,
                )
                return restored, perf_counter() - restoring
        segmentation = _uncrop_segmentation(labels, shape_before, bounding_box, plans)
    return RestoredPrediction(segmentation, None), perf_counter() - restoring


def restore_inference(
    inference: LogitArray | RestoredPrediction, properties: Mapping[str, object],
    plans: PlansContract, semantics: LabelSemantics, *, return_probabilities: bool,
) -> RestoredPrediction:
    """Restore host logits, or return the labels already restored on Metal."""
    if isinstance(inference, RestoredPrediction):
        return inference
    return restore_prediction(
        inference, properties, plans, semantics, return_probabilities=return_probabilities,
    )


def restore_device_segmentation(
    logits: array,
    properties: Mapping[str, object],
    plans: PlansContract,
    semantics: LabelSemantics,
    *,
    background_override: float | None = None,
) -> RestoredPrediction | None:
    """Restore class labels from Metal-resident channels-last ``(*spatial,C)`` logits.

    Matches ``restore_prediction(..., return_probabilities=False)`` for class
    models: logits are resampled and reduced on Metal and only uint16 labels
    cross to the host before uncropping and inverse transposition. Returns
    ``None`` when the fused Metal restoration does not support the case.
    """
    if (
        semantics.has_regions
        or logits.ndim != 4
        or int(logits.shape[-1]) != semantics.output_channels
    ):
        raise ContractError("device restoration requires class logits matching the output contract")
    shape_before, crop_shape, bounding_box = _crop_geometry(properties)
    current_spacing, spacing_transposed = _prediction_resampling_spacings(properties, plans)
    cropped = resample_device_logits_argmax(
        logits, crop_shape, current_spacing, spacing_transposed,
        plans.configuration.probability_resampling,
        background_override=background_override,
    )
    if cropped is None:
        return None
    return RestoredPrediction(
        segmentation=_uncrop_segmentation(cropped, shape_before, bounding_box, plans),
        probabilities=None,
    )


def _uncrop_segmentation(
    cropped: npt.NDArray[np.uint16],
    shape_before: tuple[int, int, int],
    bounding_box: Sequence[tuple[int, int]],
    plans: PlansContract,
) -> npt.NDArray[np.uint16]:
    """Restore a cropped label map to the original shape and axis order."""
    _validate_crop_shape(cropped.shape, bounding_box)
    axes = plans.transpose_backward
    cropped_reader = cropped.transpose(axes)
    if cropped.shape == shape_before:
        if cropped.flags.owndata and cropped.flags.writeable:
            return np.ascontiguousarray(cropped_reader, dtype=np.uint16)
        # A device result can share its MLX allocation through a NumPy view.
        return np.array(cropped_reader, dtype=np.uint16, order="C", copy=True)

    # Place the crop in reader order instead of transposing the whole uncropped volume.
    reader_shape = tuple(shape_before[axis] for axis in axes)
    reader_crop = tuple(slice(*bounding_box[axis]) for axis in axes)
    segmentation = np.zeros(reader_shape, dtype=np.uint16)
    segmentation[reader_crop] = cropped_reader
    return segmentation


def _prediction_resampling_spacings(
    properties: Mapping[str, object], plans: PlansContract,
) -> tuple[tuple[float, ...], tuple[float, float, float]]:
    """Resolve plans and original-grid spacings for prediction restoration."""
    spacing = _positive_float_tuple(properties.get("spacing"), name="spacing")
    if len(spacing) != 3:
        raise ContractError("prediction properties spacing must contain three values")
    spacing_transposed = cast(
        tuple[float, float, float],
        tuple(spacing[axis] for axis in plans.transpose_forward),
    )
    return plans.configuration.resolve_spacing(spacing_transposed), spacing_transposed


@measure_stage("writing")
def export_prediction(
    prediction: RestoredPrediction,
    properties: Mapping[str, object],
    output_prefix: str | Path,
    *,
    file_ending: str,
    image_reader_writer: str,
    overwrite: bool,
    completion_identity: Mapping[str, object] | None = None,
    input_files: Sequence[str | Path] = (),
    probability_stem: str | None = None,
) -> ExportedFiles:
    """Write a prediction and its completion receipt using staged outputs.

    Outputs are first written and verified as non-empty files in a temporary
    directory beside the target; they replace the destination files only after
    that check passes. The
    previous receipt is removed before any existing output is replaced and the new
    one is written last, so ``prediction_is_complete`` is true only for a whole,
    matching generation. Replacement is per file, not an atomic group; an interruption
    can leave mixed files without a valid receipt. Outputs of an earlier run that
    this call does not write (for example stale probability files) are deleted.

    Args:
        prediction: Restored labels and optional probabilities.
        properties: Image geometry properties from reading the input (written to
            the ``.pkl`` sidecar when probabilities are saved).
        output_prefix: Output path without the file ending.
        file_ending: Dataset file ending including the dot, e.g. ``".nii.gz"``.
        image_reader_writer: Reader/writer class name from the plans.
        overwrite: Replace existing outputs instead of raising.
        completion_identity: JSON-native identity recorded in the receipt;
            ``inputs``, ``labels`` and ``regions_class_order`` are also copied into
            the ``.pkl`` sidecar.
        input_files: Additional input artifacts protected from output aliases,
            including ensemble probability files and their properties sidecars.
        probability_stem: Use this basename for probabilities and their sidecar
            in the same directory as the segmentation.

    Raises:
        ContractError: If outputs exist and ``overwrite`` is false, the identity is
            not JSON-native, or a staged file is missing or empty.
    """
    prefix = Path(output_prefix)
    generation = prediction_output_files(
        prefix, file_ending=file_ending, image_reader_writer=image_reader_writer,
        save_probabilities=True, probability_stem=probability_stem,
    )
    files = (generation if prediction.probabilities is not None
             else replace(generation, probabilities=None, properties=None))
    inputs = (*_identity_inputs(completion_identity), *input_files)
    require_prediction_destination(generation, overwrite=overwrite, input_files=inputs,
                                   extra_paths=(completion_receipt_path(prefix),))
    if completion_identity is not None and "labels" in completion_identity:
        # Validate decoded uint16 values in memory, before replacing any previous
        # generation. An ignore label belongs to training data, never to the mask.
        semantics = parse_dataset_label_semantics(completion_identity)
        allowed = {label.value for label in semantics.label_table}
        maximum = int(prediction.segmentation.max(initial=0))
        if maximum > max(allowed):
            raise ContractError(f"Unmapped output label {maximum}; expected {sorted(allowed)}")
        if len(allowed) != max(allowed) + 1:
            # Only sparse region exports need a membership check below the maximum.
            for plane in prediction.segmentation:
                unknown = set(np.unique(plane).tolist()) - allowed
                if unknown:
                    raise ContractError(f"Unmapped output labels {sorted(unknown)}")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{prefix.name}.", dir=prefix.parent) as staging:
        staged = prediction_output_files(
            Path(staging) / prefix.name, file_ending=file_ending,
            image_reader_writer=image_reader_writer,
            save_probabilities=prediction.probabilities is not None,
        )
        validate_segmentation_geometry(
            image_reader_writer, prediction.segmentation.shape, properties,
        )
        write_segmentation(
            image_reader_writer, prediction.segmentation, staged.segmentation,
            properties, overwrite=False,
        )
        if (staged.probabilities is not None and staged.properties is not None
                and prediction.probabilities is not None):
            write_probability_archive(staged.probabilities, prediction.probabilities)
            sidecar_properties = dict(properties)
            sidecar_properties["probability_grid"] = {
                "shape": list(prediction.probabilities.shape[1:]),
                "axis_order": "ZYX", "image_reader_writer": image_reader_writer,
            }
            if "nibabel_stuff" in properties:
                geometry = parse_mapping(properties["nibabel_stuff"], name="nibabel_stuff")
                affine = np.asarray(geometry.get("reoriented_affine",
                                                geometry["original_affine"]), dtype=np.float64)
                grid = cast(dict[str, object], sidecar_properties["probability_grid"])
                # Saved probabilities retain ZYX reader axes, even when labels are
                # reoriented back to the source NIfTI's XYZ grid during writing.
                grid["affine"] = affine[:, [2, 1, 0, 3]]
            for key in ("inputs", "labels", "regions_class_order"):
                if completion_identity is not None and key in completion_identity:
                    sidecar_properties[key] = completion_identity[key]
            sidecar_properties["completion_receipt"] = completion_receipt_path(prefix).name
            with staged.properties.open("wb") as handle:
                pickle.dump(sidecar_properties, handle)
        _validate_staged_prediction(staged, prediction)
        publish_prediction(
            staged,
            files,
            generation=generation,
            output_prefix=prefix,
            overwrite=overwrite,
            input_files=inputs,
            completion_identity=completion_identity,
            verify_destination=False,
            finalize_properties_receipt=False,
        )
    return files


def require_prediction_destination(
    files: ExportedFiles, *, overwrite: bool, input_files: Sequence[str | Path] = (),
    extra_paths: Sequence[Path] = (),
) -> None:
    """Protect existing generation members and reject input aliases, including hardlinks."""
    paths = (*files.paths, *extra_paths)
    directories = [path for path in paths if path.is_dir() and not path.is_symlink()]
    if directories:
        raise ContractError(f"prediction outputs cannot replace directories: {directories}")
    for target in paths:
        for source in input_files:
            image = Path(source)
            if target.resolve() == image.resolve() or (
                target.exists() and image.exists() and target.samefile(image)
            ):
                raise ContractError("prediction outputs must differ from every input image")
    existing = [path for path in paths if path.exists() or path.is_symlink()]
    if existing and not overwrite:
        raise ContractError(f"prediction outputs already exist: {existing}")


def publish_prediction(
    staged: ExportedFiles, files: ExportedFiles, *, generation: ExportedFiles,
    output_prefix: Path, overwrite: bool, input_files: Sequence[str | Path] = (),
    completion_identity: Mapping[str, object] | None = None,
    verify_destination: bool = True,
    finalize_properties_receipt: bool = True,
) -> None:
    """Publish validated staged files under final names, then commit their receipt.

    All entry points supply their complete generation, including optional artifacts
    to retire on overwrite. No-clobber publication enforces overwrite=False for each
    file, even when another process creates a target during inference.
    Interrupted overwrites have no receipt; failed no-clobber publications remove
    only files this call created. File replacement is atomic, the group is not.
    """
    receipt_path = completion_receipt_path(output_prefix)
    if verify_destination:
        require_prediction_destination(generation, overwrite=overwrite, input_files=input_files,
                                       extra_paths=(receipt_path,))
    pairs = tuple(zip(staged.paths, files.paths, strict=True))
    if finalize_properties_receipt and staged.properties is not None:
        properties = load_properties_pickle(staged.properties)
        properties["completion_receipt"] = receipt_path.name
        with staged.properties.open("wb") as handle:
            pickle.dump(properties, handle)
    receipt = {
        "schema_version": COMPLETION_RECEIPT_SCHEMA_VERSION,
        "prediction_contract_version": PREDICTION_CONTRACT_VERSION,
        "execution_provenance": _execution_provenance(),
        "identity": canonical_prediction_identity(completion_identity or {}),
        "outputs": {target.name: file_signature(source) for source, target in pairs},
    }
    staged_receipt = staged.segmentation.parent / ".publication.complete.json"
    staged_receipt.write_text(
        json.dumps(receipt, sort_keys=True, allow_nan=False), encoding="utf-8",
    )
    if overwrite:
        # A mixed generation after interruption must never retain a valid receipt.
        receipt_path.unlink(missing_ok=True)
        for source, target in pairs:
            source.replace(target)
        for path in set(generation.paths) - set(files.paths):
            path.unlink(missing_ok=True)
        staged_receipt.replace(receipt_path)
        return
    publish_files(
        (*pairs, (staged_receipt, receipt_path)), overwrite=False, name="prediction",
    )


def _identity_inputs(identity: Mapping[str, object] | None) -> tuple[Path, ...]:
    """Recover recorded input paths for publication-time alias protection."""
    if identity is None:
        return ()
    inputs = identity.get("inputs", [])
    if not isinstance(inputs, list | tuple):
        return ()
    result: list[Path] = []
    for item in cast(Sequence[object], inputs):
        if isinstance(item, str):
            result.append(Path(item))
    previous = identity.get("previous_stage")
    if isinstance(previous, str):
        result.append(Path(previous))
    return tuple(result)


def canonical_prediction_identity(identity: Mapping[str, object]) -> dict[str, object]:
    """Return the JSON-native identity stored in completion receipts."""

    try:
        return cast(
            dict[str, object],
            json.loads(json.dumps(dict(identity), allow_nan=False)),
        )
    except (TypeError, ValueError) as error:
        raise ContractError(f"prediction identity must be JSON-native: {error}") from error


def completion_receipt_path(output_prefix: str | Path) -> Path:
    """Return ``<output_prefix>.complete.json``, the marker written after all outputs."""
    return Path(f"{output_prefix}.complete.json")


def prediction_is_complete(
    output_prefix: str | Path, files: ExportedFiles, identity: Mapping[str, object],
) -> bool:
    """Return whether a valid receipt matches ``identity`` and the current output files.

    Files are compared by size and modification time, not content. Any unreadable or
    mismatched receipt yields ``False`` rather than an error.
    """
    receipt_path = completion_receipt_path(output_prefix)
    try:
        if not receipt_path.is_file() or not all(path.is_file() for path in files.paths):
            return False
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if not isinstance(receipt, dict):
            return False
        receipt = cast(dict[str, object], receipt)
        return (
            type(receipt.get("schema_version")) is int
            and receipt.get("schema_version") == COMPLETION_RECEIPT_SCHEMA_VERSION
            and type(receipt.get("prediction_contract_version")) is int
            and receipt.get("prediction_contract_version") == PREDICTION_CONTRACT_VERSION
            and isinstance(receipt.get("execution_provenance"), dict)
            and receipt.get("identity") == canonical_prediction_identity(identity)
            and receipt.get("outputs") == {path.name: file_signature(path) for path in files.paths}
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False


def file_signature(path: Path) -> list[int]:
    """Return ``[size_bytes, mtime_ns]``; a change detector, not a content digest."""
    metadata = path.stat()
    return [metadata.st_size, metadata.st_mtime_ns]


def _execution_provenance() -> dict[str, str | None]:
    """Record versions, with null MLX metadata for host-only export environments.

    This descriptive metadata does not invalidate semantically equivalent predictions.
    """
    try:
        mlx_version = version("mlx")
    except PackageNotFoundError:
        mlx_version = None
    return {
        "package_version": __version__,
        "mlx_distribution_version": mlx_version,
        "python_version": platform.python_version(),
    }


def _validate_staged_prediction(
    files: ExportedFiles, prediction: RestoredPrediction,
) -> None:
    """Validate staged output files exist and are non-empty without re-reading them."""
    if files.image_properties is not None and not files.image_properties.is_file():
        raise ContractError("staged segmentation geometry sidecar is missing")
    if not files.segmentation.is_file() or files.segmentation.stat().st_size == 0:
        raise ContractError("staged segmentation is missing")
    if (
        files.probabilities is not None
        and prediction.probabilities is not None
        and (not files.probabilities.is_file() or files.probabilities.stat().st_size == 0)
    ):
        raise ContractError("staged probabilities file is missing")
    if (
        files.properties is not None
        and prediction.probabilities is not None
        and (not files.properties.is_file() or files.properties.stat().st_size == 0)
    ):
        raise ContractError("staged properties sidecar is missing")


def _crop_geometry(
    properties: Mapping[str, object],
) -> tuple[tuple[int, int, int], tuple[int, int, int], tuple[tuple[int, int], ...]]:
    """Parse the source shape, target crop and placement in the plans' axis order."""
    shape = _shape(properties.get("shape_before_cropping"), name="shape_before_cropping")
    crop = _crop_shape(properties)
    return shape, crop, _bounding_box(properties.get("bbox_used_for_cropping"), shape)


def _crop_shape(properties: Mapping[str, object]) -> tuple[int, int, int]:
    """Read the target crop shape before logits are resampled."""
    name = "shape_after_cropping_and_before_resampling"
    return _shape(properties.get(name), name=name)


def _shape(value: object, *, name: str) -> tuple[int, int, int]:
    """Parse a positive three-dimensional output shape."""
    if not isinstance(value, list | tuple):
        raise ContractError(f"{name} must be an array")
    result: list[int] = []
    for item in cast(Sequence[object], value):
        if isinstance(item, bool) or not isinstance(item, int) or item < 1:
            raise ContractError(f"{name} must contain positive integers")
        result.append(item)
    if len(result) != 3:
        raise ContractError(f"{name} must contain three dimensions")
    return cast(tuple[int, int, int], tuple(result))


def _bounding_box(
    value: object, shape: tuple[int, int, int]
) -> tuple[tuple[int, int], ...]:
    """Validate ``bbox_used_for_cropping`` as three half-open index pairs inside ``shape``."""
    if not isinstance(value, list | tuple):
        raise ContractError("bbox_used_for_cropping must contain three pairs")
    pairs = cast(Sequence[object], value)
    if len(pairs) != 3:
        raise ContractError("bbox_used_for_cropping must contain three pairs")
    result: list[tuple[int, int]] = []
    for axis, raw_pair in enumerate(pairs):
        if not isinstance(raw_pair, list | tuple):
            raise ContractError("bbox_used_for_cropping must contain three pairs")
        pair = cast(Sequence[object], raw_pair)
        if len(pair) != 2:
            raise ContractError("bbox_used_for_cropping must contain three pairs")
        start, stop = pair
        if (
            isinstance(start, bool)
            or not isinstance(start, int)
            or isinstance(stop, bool)
            or not isinstance(stop, int)
            or not 0 <= start < stop <= shape[axis]
        ):
            raise ContractError("bbox_used_for_cropping is outside the original shape")
        result.append((start, stop))
    return tuple(result)


def _validate_crop_shape(
    crop_shape: Sequence[int], bounding_box: Sequence[tuple[int, int]]
) -> None:
    """Require a restored crop to match its bounding-box extents."""
    expected = tuple(stop - start for start, stop in bounding_box)
    if tuple(crop_shape) != expected:
        raise ContractError(
            f"restored crop shape {tuple(crop_shape)} does not match bbox {expected}"
        )


def _positive_float_tuple(value: object, *, name: str) -> tuple[float, ...]:
    """Parse a sequence of positive finite numeric values."""
    if not isinstance(value, list | tuple):
        raise ContractError(f"{name} must be an array")
    result: list[float] = []
    for item in cast(Sequence[object], value):
        if isinstance(item, bool) or not isinstance(item, int | float) or item <= 0:
            raise ContractError(f"{name} must contain positive numbers")
        result.append(parse_number(item, name=name))
    return tuple(result)
