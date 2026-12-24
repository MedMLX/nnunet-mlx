"""In-memory NIfTI preparation, labels and probabilities for one 3-D class model."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from copy import deepcopy
from dataclasses import dataclass
from importlib import import_module
from time import perf_counter
from typing import TYPE_CHECKING, cast

import nibabel as nib
import numpy as np
import numpy.typing as npt

from nnunet_mlx.data.preprocessing import preprocess_raw_case
from nnunet_mlx.errors import ContractError
from nnunet_mlx.prediction.export import RestoredPrediction, infer_prediction, restore_inference
from nnunet_mlx.prediction.inference import LogitArray, average_fold_logits, combine_fold_logits
from nnunet_mlx.storage.imageio import nifti_label_image, resolve_image_reader

if TYPE_CHECKING:
    from nnunet_mlx.prediction.pipeline import ModelFolderPredictor


@dataclass(frozen=True)
class NiftiPrediction:
    """Source-grid labels, reader-grid probabilities and their verified geometry.

    ``probabilities`` is float32 ``(C, Z, Y, X)`` in the selected reader's grid;
    NibabelIOWithReorient retains canonical reader axes here. ``properties``
    carries reader geometry, crop, label metadata and an empty ``inputs`` list
    because no file was read. Labels retain the supplied image's shape/header.
    Returned arrays and metadata do not borrow mutable model state.
    """

    segmentation: nib.Nifti1Image
    probabilities: npt.NDArray[np.float32]
    properties: dict[str, object]


@dataclass(slots=True)
class CaseTiming:
    """Phase measurements for an in-memory prediction published as a file."""

    shape: tuple[int, ...] = ()
    preprocessing_s: float = 0.0
    inference_s: float = 0.0


def predict_nifti(
    predictor: ModelFolderPredictor, image: nib.Nifti1Image, *, timing: CaseTiming | None = None,
) -> nib.Nifti1Image:
    """Return labels without probability storage; see ModelFolderPredictor.predict_nifti."""
    return _predict_nifti(predictor, image, return_probabilities=False, timing=timing)[0]


def predict_nifti_probabilities(
    predictor: ModelFolderPredictor, image: nib.Nifti1Image,
) -> NiftiPrediction:
    """Return probability-path labels and reader-grid probabilities without file I/O."""
    segmentation, probabilities, properties = _predict_nifti(
        predictor, image, return_probabilities=True,
    )
    if probabilities is None:
        raise ContractError("probability prediction failed to produce array output")
    return NiftiPrediction(segmentation, probabilities, properties)


def _predict_nifti(
    predictor: ModelFolderPredictor, image: nib.Nifti1Image, *, return_probabilities: bool,
    timing: CaseTiming | None = None,
) -> tuple[nib.Nifti1Image, npt.NDArray[np.float32] | None, dict[str, object]]:
    """Prepare finite real voxels and restore on the existing reader/crop boundaries."""
    started = perf_counter()
    bundle = predictor.bundle
    runner = predictor.predictor
    reader = resolve_image_reader(bundle.image_reader_writer)
    if reader not in (
        "SimpleITKIO", "SimpleITKIOWithReorient", "NibabelIO", "NibabelIOWithReorient"
    ):
        raise ContractError("in-memory NIfTI inference requires a medical-image reader")
    if bundle.image_channels != 1 or bundle.input_channels != 1:
        raise ContractError("in-memory NIfTI inference requires one image channel")
    if bundle.plans.configuration.previous_stage_name is not None:
        raise ContractError("in-memory NIfTI inference does not support cascade models")
    if bundle.semantics.has_regions:
        raise ContractError("in-memory NIfTI inference requires a class model")
    if len(runner.patch_size) != 3:
        raise ContractError("in-memory NIfTI inference requires a three-dimensional model")
    if bundle.semantics.output_channels > np.iinfo(np.uint16).max:
        raise ContractError("in-memory NIfTI inference exceeds the uint16 class range")
    if image.ndim != 3 or not image.shape or min(image.shape) < 1:
        raise ContractError("in-memory NIfTI inference requires a nonempty three-dimensional image")
    affine = image.affine
    if affine is None or not np.isfinite(affine).all():
        raise ContractError("in-memory NIfTI inference requires a finite spatial affine")

    # Reorienting readers canonicalize voxel axes first. Both readers then feed
    # preprocessing a (C, Z, Y, X) array with spacing reversed to match, as imageio does.
    reorient = reader in ("NibabelIOWithReorient", "SimpleITKIOWithReorient")
    canonical = cast(
        "Callable[[nib.Nifti1Image], nib.Nifti1Image]", vars(nib)["as_closest_canonical"],
    )
    active = canonical(image) if reorient else image
    values = np.asanyarray(active.dataobj)
    if values.dtype.kind not in "iuf" or not np.isfinite(values).all():
        raise ContractError("in-memory NIfTI voxels must be finite real values in float32 range")
    with np.errstate(over="ignore"):
        data = np.ascontiguousarray(values.transpose(2, 1, 0)[None], dtype=np.float32)
    if not np.isfinite(data).all():
        raise ContractError("in-memory NIfTI voxels must be finite real values in float32 range")
    spacing = tuple(float(value) for value in active.header.get_zooms()[:3][::-1])
    if reader in ("SimpleITKIO", "SimpleITKIOWithReorient"):
        # ITK expresses NIfTI spacing in mm; NiBabel readers retain declared units.
        unit = active.header.get_xyzt_units()[0]
        scale = 1000.0 if unit == "meter" else 0.001 if unit == "micron" else 1.0
        spacing = tuple(value * scale for value in spacing)
    properties: dict[str, object] = {"spacing": spacing}
    if return_probabilities:
        properties.update(_reader_geometry(image, active, reader))
    reoriented_affine = active.affine if reorient else None
    if bundle.fold_plans:
        if timing is not None:
            timing.preprocessing_s = perf_counter() - started
        fold_properties: dict[str, object] | None = None

        def _fold_logits() -> Iterator[LogitArray]:
            nonlocal fold_properties
            for model, fold_plan in zip(runner.models, bundle.fold_plans, strict=True):
                before = perf_counter()
                prepared = preprocess_raw_case(data, properties, fold_plan, prefer_mlx=True)
                if timing is not None:
                    timing.preprocessing_s += perf_counter() - before
                    timing.shape = tuple(prepared.data.shape)
                if fold_properties is None:
                    fold_properties = prepared.properties
                logits = average_fold_logits(
                    (model,),
                    prepared.data,
                    patch_size=runner.patch_size,
                    num_outputs=runner.num_outputs,
                    mirroring_axes=runner.mirroring_axes,
                    step_fraction=runner.step_fraction,
                    accumulation=runner.accumulation,
                )
                del prepared
                yield logits

        inference: LogitArray | RestoredPrediction = combine_fold_logits(
            _fold_logits(),
            count=len(bundle.fold_plans),
            accumulation=runner.accumulation,
        )
        del values, data, active
        if fold_properties is None:
            raise ContractError("in-memory NIfTI ensemble requires at least one fold")
        properties = fold_properties
        if timing is not None:
            timing.inference_s = perf_counter() - started - timing.preprocessing_s
    else:
        prepared = preprocess_raw_case(data, properties, bundle.plans, prefer_mlx=True)
        del values, data, active
        before = perf_counter()
        inference, restoration_s = infer_prediction(
            runner, prepared.data, prepared.properties, bundle.plans, bundle.semantics,
            host_logits=return_probabilities,
        )
        if timing is not None:
            timing.shape = tuple(prepared.data.shape)
            timing.preprocessing_s = before - started
            timing.inference_s = perf_counter() - before - restoration_s
        properties = prepared.properties
        del prepared
    restored = restore_inference(
        inference, properties, bundle.plans, bundle.semantics,
        return_probabilities=return_probabilities,
    )
    del inference
    result = nifti_label_image(restored.segmentation, affine, reoriented_affine=reoriented_affine)
    result_affine = result.affine
    if (result.shape != image.shape or result_affine is None
            or not np.allclose(result_affine, affine, rtol=0, atol=1e-5)):
        raise ContractError("in-memory prediction geometry differs from its NIfTI input")
    restored_labels = np.asanyarray(result.dataobj)
    result = nib.Nifti1Image(
        restored_labels, affine, image.header.copy(), dtype=result.get_data_dtype(),
    )
    if return_probabilities:
        properties.update(inputs=[], labels=deepcopy(bundle.dataset_json["labels"]),
                          regions_class_order=None)
    return result, restored.probabilities, properties


def _reader_geometry(
    image: nib.Nifti1Image, active: nib.Nifti1Image, reader: str,
) -> dict[str, object]:
    """Preserve NIfTI header geometry; convert RAS to ITK's LPS millimeter convention.

    The header carries the same float32 sform/qform geometry a NIfTI-1 file
    would serialize. Conflicting coded forms or sheared ITK axes are rejected
    rather than choosing a different geometry from the file reader.
    """
    affine = np.asarray(image.header.get_best_affine(), dtype=np.float64)
    if image.affine is None or not np.allclose(affine, image.affine, rtol=0, atol=1e-5):
        raise ContractError("in-memory probability geometry differs from its NIfTI header")
    if reader not in ("SimpleITKIO", "SimpleITKIOWithReorient"):
        geometry: dict[str, object] = {"original_affine": affine}
        if reader == "NibabelIOWithReorient":
            geometry["reoriented_affine"] = np.asarray(active.header.get_best_affine(),
                                                       dtype=np.float64)
        return {"nibabel_stuff": geometry}
    qform, qcode = image.header.get_qform(coded=True)
    if qcode and (qform is None or not np.allclose(qform, affine, rtol=0, atol=1e-5)):
        raise ContractError("in-memory SimpleITK probabilities require consistent NIfTI forms")
    geom_image = active if reader == "SimpleITKIOWithReorient" else image
    geom_affine = np.asarray(geom_image.header.get_best_affine(), dtype=np.float64)
    unit = geom_image.header.get_xyzt_units()[0]
    scale = 1000.0 if unit == "meter" else 0.001 if unit == "micron" else 1.0
    spacing = np.asarray(geom_image.header.get_zooms()[:3], dtype=np.float64)
    if np.any(spacing <= 0) or not np.isfinite(spacing).all():
        raise ContractError("in-memory probabilities require positive finite spacing")
    lps = np.diag([-1.0, -1.0, 1.0])
    direction = lps @ geom_affine[:3, :3] / spacing
    if not np.allclose(direction.T @ direction, np.eye(3), rtol=0, atol=1e-5):
        raise ContractError("in-memory SimpleITK probabilities require orthonormal NIfTI axes")
    sitk_stuff: dict[str, object] = {
        "spacing": tuple(float(value) for value in spacing * scale),
        "origin": tuple(float(value) for value in lps @ geom_affine[:3, 3] * scale),
        "direction": tuple(float(value) for value in direction.ravel()),
    }
    if reader == "SimpleITKIOWithReorient":
        orig_spacing = np.asarray(image.header.get_zooms()[:3], dtype=np.float64)
        orig_direction = lps @ affine[:3, :3] / orig_spacing
        sitk = import_module("SimpleITK")
        sitk_stuff["original_orientation"] = str(
            sitk.DICOMOrientImageFilter_GetOrientationFromDirectionCosines(
                tuple(float(value) for value in orig_direction.ravel())
            )
        )
    return {"sitk_stuff": sitk_stuff}
