"""MLX-native stage execution, caching, cascade, and subregion orchestration for SIAM v4."""

from __future__ import annotations

import gc
import json
import tempfile
from collections.abc import Callable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, replace
from math import prod
from pathlib import Path
from time import perf_counter
from typing import cast

import numpy as np
import numpy.typing as npt
from medmlx_core.errors import AssetNotReadyError
from medmlx_core.files import write_atomic

from nnunet_mlx.data.preprocessing import preprocess_raw_case
from nnunet_mlx.errors import ContractError
from nnunet_mlx.kernels.metal_restore import device_class_restore_supported
from nnunet_mlx.model.folder import ModelBundle, load_model_bundle
from nnunet_mlx.plans import read_json_object
from nnunet_mlx.prediction.export import (
    PREDICTION_CONTRACT_VERSION,
    ExportedFiles,
    RestoredPrediction,
    canonical_prediction_identity,
    completion_receipt_path,
    file_signature,
    infer_prediction,
    predict_mapped_ensemble,
    predict_streaming_restored_segmentation,
    require_prediction_destination,
    restore_device_segmentation,
    restore_inference,
    restore_prediction,
    should_map_fold_scores,
)
from nnunet_mlx.prediction.inference import ArrayPredictor, LogitArray, device_logits_to_host
from nnunet_mlx.prediction.sliding_window import CascadeInput, InputArray, compute_steps
from nnunet_mlx.prediction.source import SIAM_V4_SOURCE_PROFILE
from nnunet_mlx.runtime import import_mlx
from nnunet_mlx.siam_v4 import CaseInputError, nifti_stem
from nnunet_mlx.siam_v4.catalog import ModelPlan, ModelSpec, regroupable_regions
from nnunet_mlx.siam_v4.geometry import (
    CanonicalGeometry,
    canonical_proba_czyx_to_original_xyz1c,
    canonical_seg_zyx_to_original_xyz,
    canonicalize_xyz,
    crop_region_xyz,
    effective_stage_spacing,
    load_label_nifti_xyz,
    load_nifti_xyz,
    mask_region_probabilities,
    place_label_on_target_grid,
    save_nifti_array,
    validate_zoom,
)
from nnunet_mlx.siam_v4.regroup import RegroupResult, all_lab_prefix, regroup_case
from nnunet_mlx.siam_v4.slicer_scene import (
    SlicerSceneResult,
    validate_slicer_scene_destinations,
    write_slicer_scenes,
)
from nnunet_mlx.storage.filesystem import publish_files

ACCUMULATION = "nnunet-fp16"
BG_LOGIT = -1e4
MIN_REGION_VOXELS = 1000


# A supervised call can retain earlier stages even if a later stage raises.
before_peak_reset = ContextVar[Callable[[], object] | None]("before_peak_reset", default=None)


@dataclass(frozen=True, slots=True)
class StageMetrics:
    """Recorded wall-clock timings and MLX peak memory for one SIAM v4 model stage."""

    stage_key: str
    cached: bool
    folds: tuple[int, ...]
    preprocessed_shape: tuple[int, ...]
    tile_count: int
    model_load_s: float
    preprocessing_s: float
    tile_inference_s: float
    restoration_export_s: float
    total_wall_s: float
    peak_memory_bytes: int

    def to_payload(self) -> dict[str, object]:
        """Serialize stage metrics to JSON-native values."""
        return {
            "stage_key": self.stage_key,
            "cached": self.cached,
            "folds": list(self.folds),
            "preprocessed_shape": list(self.preprocessed_shape),
            "tile_count": self.tile_count,
            "model_load_s": self.model_load_s,
            "preprocessing_s": self.preprocessing_s,
            "tile_inference_s": self.tile_inference_s,
            "restoration_export_s": self.restoration_export_s,
            "total_wall_s": self.total_wall_s,
            "peak_memory_bytes": self.peak_memory_bytes,
        }


@dataclass(frozen=True, slots=True)
class StageResult:
    """Outputs and provenance of one completed model stage."""

    seg_path: Path
    proba_path: Path | None
    highres_path: Path | None
    dataset_json_path: Path
    metrics: StageMetrics


@dataclass(frozen=True, slots=True)
class PipelineResult:
    """All outputs and stage diagnostics produced by one SIAM v4 case run."""

    tissue_path: Path
    first_stage_path: Path | None
    probabilities_path: Path | None
    highres_path: Path | None
    region_paths: dict[str, Path]
    region_probabilities_paths: dict[str, Path]
    region_highres_paths: dict[str, Path]
    skipped_small_regions: tuple[str, ...]
    regroup: RegroupResult | None
    slicer_scene: SlicerSceneResult | None
    stages: tuple[StageMetrics, ...]
    total_wall_s: float
    peak_memory_bytes: int


def _highres_prefix(spacing: Sequence[float]) -> str:
    return "r" + f"{min(spacing):g}".replace(".", "") + "_"


def _stage_output_prefix(seg_path: Path) -> Path:
    return seg_path.with_name(nifti_stem(seg_path))


def _receipt_matches(
    output_prefix: Path,
    expected_files: Sequence[Path],
    identity: Mapping[str, object],
) -> bool:
    receipt_path = completion_receipt_path(output_prefix)
    if not receipt_path.is_file() or not all(path.is_file() for path in expected_files):
        return False
    try:
        payload = json.loads(receipt_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            return False
        data = cast(dict[str, object], payload)
        expected_outputs = {path.name: file_signature(path) for path in expected_files}
        return (
            data.get("contract_version") == PREDICTION_CONTRACT_VERSION
            and data.get("identity") == canonical_prediction_identity(identity)
            and data.get("outputs") == expected_outputs
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ContractError):
        return False


def _write_receipt(
    output_prefix: Path,
    written_files: Sequence[Path],
    identity: Mapping[str, object],
) -> None:
    receipt_path = completion_receipt_path(output_prefix)
    payload = {
        "contract_version": PREDICTION_CONTRACT_VERSION,
        "identity": canonical_prediction_identity(identity),
        "outputs": {path.name: file_signature(path) for path in written_files},
    }
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    write_atomic(receipt_path, lambda staged: staged.write_text(text, encoding="utf-8"))


def _check_destination_files(
    paths: Sequence[Path],
    *,
    input_files: Sequence[Path],
    overwrite: bool,
    extra_paths: Sequence[Path] = (),
) -> None:
    if not paths and not extra_paths:
        return
    primary = paths[0] if paths else extra_paths[0]
    rest = (*paths[1:], *extra_paths) if paths else extra_paths[1:]
    try:
        require_prediction_destination(
            ExportedFiles(primary),
            overwrite=overwrite,
            input_files=input_files,
            extra_paths=rest,
        )
    except ContractError as error:
        raise CaseInputError(str(error)) from error


def write_highres_from_logits(
    logits: LogitArray,
    properties: Mapping[str, object],
    bundle: ModelBundle,
    geom: CanonicalGeometry,
    output_path: Path,
    highres_mask_info: tuple[Path, tuple[int, ...]] | None,
) -> bool:
    """Export model-resolution canonical segmentation matching upstream ``_export_highres``."""
    if highres_mask_info is not None and not highres_mask_info[0].is_file():
        return False
    # Argmax slice-by-slice to avoid a full float32 copy of many-class logits.
    depth = int(logits.shape[1])
    seg = np.empty(logits.shape[1:], dtype=np.int16)
    for z in range(depth):
        seg[z] = np.argmax(logits[:, z].astype(np.float32, copy=False), axis=0).astype(np.int16)

    n_crop = np.asarray(
        properties["shape_after_cropping_and_before_resampling"], dtype=np.float64
    )
    full = np.asarray(properties["shape_before_cropping"], dtype=np.float64)
    raw_bbox = cast(Sequence[Sequence[int]], properties["bbox_used_for_cropping"])
    bbox_start = np.asarray([pair[0] for pair in raw_bbox], dtype=np.float64)
    m = np.asarray(seg.shape, dtype=np.float64)
    r = n_crop / m
    start_hr = np.round(bbox_start / r).astype(np.int64)
    full_hr = np.maximum(np.ceil(full / r).astype(np.int64), start_hr + seg.shape)
    t = 0.5 * r - 0.5 + bbox_start - start_hr * r

    max_val = int(seg.max()) if seg.size else 0
    out_dtype = np.uint8 if max_val < 256 else np.int16
    seg_full = np.zeros(tuple(int(v) for v in full_hr), dtype=out_dtype)
    slices = tuple(slice(int(s), int(s) + int(k)) for s, k in zip(start_hr, seg.shape, strict=True))
    seg_full[slices] = seg.astype(out_dtype)

    tb = list(bundle.plans.transpose_backward)
    seg_full = seg_full.transpose(tb)
    r_tb = r[tb]
    t_tb = t[tb]
    seg_xyz = np.ascontiguousarray(seg_full.transpose((2, 1, 0)))

    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = np.diag(r_tb[::-1])
    transform[:3, 3] = t_tb[::-1]
    hr_affine = geom.canonical_affine @ transform

    if highres_mask_info is not None:
        hr_tissue_path, labels = highres_mask_info
        hr_tissue_xyz, hr_tissue_affine = load_label_nifti_xyz(hr_tissue_path)
        tissue_mask = np.isin(hr_tissue_xyz, labels).astype(np.int16)
        aligned = place_label_on_target_grid(
            tissue_mask, hr_tissue_affine,
            (int(seg_xyz.shape[0]), int(seg_xyz.shape[1]), int(seg_xyz.shape[2])),
            hr_affine,
        )
        seg_xyz = (seg_xyz * (aligned > 0)).astype(out_dtype)

    save_nifti_array(seg_xyz, hr_affine, output_path)
    return True


def _infer_stage_prediction(
    predictor: ArrayPredictor,
    network_input: InputArray,
    properties: Mapping[str, object],
    bundle: ModelBundle,
    *,
    force_no_background: bool,
    save_probabilities: bool,
    save_highres_path: Path | None,
    geom: CanonicalGeometry,
    highres_mask_info: tuple[Path, tuple[int, ...]] | None,
) -> tuple[RestoredPrediction, float]:
    """Run sliding-window inference and restoration, honoring ``force_no_background``."""
    need_host_logits = save_probabilities or save_highres_path is not None
    if not force_no_background and not need_host_logits:
        inference, device_restore_s = infer_prediction(
            predictor,
            network_input,
            properties,
            bundle.plans,
            bundle.semantics,
            host_logits=False,
        )
        restored = restore_inference(
            inference, properties, bundle.plans, bundle.semantics, return_probabilities=False
        )
        return restored, device_restore_s

    if force_no_background and not need_host_logits:
        if bundle.semantics.has_regions:
            raise ContractError("force_no_background is incompatible with region-based models")
        # Bounded-memory routes come first: they do not need on-device class restoration.
        if len(predictor.patch_size) == 3:
            streamed = predict_streaming_restored_segmentation(
                predictor,
                network_input,
                properties,
                bundle.plans,
                bundle.semantics,
                background_override=BG_LOGIT,
            )
            if streamed is not None:
                return streamed, 0.0
            if len(predictor.models) > 1 and should_map_fold_scores(predictor, network_input):
                return predict_mapped_ensemble(
                    predictor,
                    network_input,
                    properties,
                    bundle.plans,
                    bundle.semantics,
                    background_override=BG_LOGIT,
                )
        crop_shape = cast(
            tuple[int, int, int],
            tuple(
                int(v)
                for v in cast(
                    Sequence[int], properties["shape_after_cropping_and_before_resampling"]
                )
            ),
        )
        spacing_raw = cast(Sequence[float], properties["spacing"])
        original = tuple(float(spacing_raw[a]) for a in bundle.plans.transpose_forward)
        current = bundle.plans.configuration.resolve_spacing(original)
        if len(predictor.patch_size) == 3 and device_class_restore_supported(
            network_input.shape[1:],
            crop_shape,
            current,
            original,
            bundle.plans.configuration.probability_resampling,
            classes=bundle.semantics.output_channels,
        ):
            device_logits = predictor.predict_device_logits_from_preprocessed_data(network_input)
            restore_started = perf_counter()
            restored_dev = restore_device_segmentation(
                device_logits, properties, bundle.plans, bundle.semantics,
                background_override=BG_LOGIT,
            )
            device_restore_s = perf_counter() - restore_started
            if restored_dev is not None:
                return restored_dev, device_restore_s
            host_logits = device_logits_to_host(device_logits)
            del device_logits
            host_logits[0] = np.asarray(BG_LOGIT, dtype=host_logits.dtype)
            return (
                restore_prediction(
                    host_logits, properties, bundle.plans, bundle.semantics,
                    return_probabilities=False,
                ),
                device_restore_s,
            )

    host_logits = predictor.predict_logits_from_preprocessed_data(network_input)
    if force_no_background:
        if bundle.semantics.has_regions:
            raise ContractError("force_no_background is incompatible with region-based models")
        host_logits[0] = np.asarray(BG_LOGIT, dtype=host_logits.dtype)
    restored = restore_prediction(
        host_logits,
        properties,
        bundle.plans,
        bundle.semantics,
        return_probabilities=save_probabilities,
    )
    if save_highres_path is not None:
        write_highres_from_logits(
            host_logits, properties, bundle, geom, save_highres_path, highres_mask_info
        )
    return restored, 0.0


def _stage_weights_identity(
    weights_root: Path,
    spec: ModelSpec,
    folds: tuple[int, ...],
    weights_revision: str | None,
) -> dict[str, object]:
    if weights_revision is not None:
        return {"weights_revision": weights_revision}
    model_dir = weights_root / spec.rel_dir
    rel_candidates: list[str] = ["plans.json", "dataset.json"]
    for fold in folds:
        fold_prefix = f"fold_{fold}"
        rel_candidates.extend(
            (
                f"{fold_prefix}/checkpoint_final.safetensors",
                f"{fold_prefix}/checkpoint_final/weights.safetensors",
                f"{fold_prefix}/checkpoint_final/state.json",
                f"{fold_prefix}/checkpoint_final.pth",
            )
        )
    weights_files: dict[str, object] = {}
    for rel_path in rel_candidates:
        candidate = model_dir / rel_path
        if candidate.is_file():
            weights_files[rel_path] = file_signature(candidate)
    return {
        "weights_revision": None,
        "weights_root": str(weights_root.resolve()),
        "weights_files": weights_files,
    }


def load_stage(
    weights_root: Path,
    spec: ModelSpec,
    folds: tuple[int, ...],
    *,
    precision: str = "fast-fp32",
) -> tuple[ModelBundle, ArrayPredictor]:
    """Load one SIAM v4 stage bundle and construct its sliding-window predictor."""
    model_folder = weights_root / spec.rel_dir
    try:
        bundle = load_model_bundle(
            model_folder,
            configuration=spec.configuration,
            folds=folds,
            checkpoint_name="checkpoint_final",
            source_profile=SIAM_V4_SOURCE_PROFILE,
            precision=precision,
        )
    except (ContractError, OSError, ValueError, RuntimeError) as error:
        raise AssetNotReadyError(f"Failed to load SIAM v4 stage {spec.key}: {error}") from error
    bundle = replace(bundle, mirroring_axes=())
    predictor = ArrayPredictor(
        bundle.models,
        patch_size=bundle.plans.configuration.patch_size,
        num_outputs=bundle.semantics.output_channels,
        mirroring_axes=(),
        regions_class_order=bundle.semantics.regions_class_order,
        step_fraction=0.5,
        accumulation=ACCUMULATION,
    )
    return bundle, predictor


def run_model_stage(
    *,
    weights_root: Path,
    spec: ModelSpec,
    folds: tuple[int, ...],
    data_czyx: npt.NDArray[np.float32],
    geom: CanonicalGeometry,
    input_spacing_zyx: tuple[float, float, float],
    output_seg_path: Path,
    input_files: Sequence[Path],
    receipt_identity: dict[str, object],
    precision: str = "fast-fp32",
    previous_stage_zyx: npt.NDArray[np.int32] | None = None,
    tissue_mask_zyx: npt.NDArray[np.bool_] | None = None,
    save_probabilities: bool = False,
    output_proba_path: Path | None = None,
    save_highres_path: Path | None = None,
    highres_mask_info: tuple[Path, tuple[int, ...]] | None = None,
    loaded_stage: tuple[ModelBundle, ArrayPredictor] | None = None,
    stale_optional_paths: Sequence[Path] = (),
    overwrite: bool = False,
    continue_existing: bool = False,
) -> StageResult:
    """Execute or reuse one SIAM v4 nnU-Net model stage on Metal."""
    model_folder = weights_root / spec.rel_dir
    src_dataset_json = model_folder / "dataset.json"
    out_dir = output_seg_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    output_prefix = _stage_output_prefix(output_seg_path)

    expected_outputs = [output_seg_path]
    if save_probabilities and output_proba_path is not None:
        expected_outputs.append(output_proba_path)
    if save_highres_path is not None:
        expected_outputs.append(save_highres_path)

    if continue_existing and _receipt_matches(output_prefix, expected_outputs, receipt_identity):
        return StageResult(
            seg_path=output_seg_path,
            proba_path=(
                output_proba_path
                if (
                    save_probabilities
                    and output_proba_path is not None
                    and output_proba_path.is_file()
                )
                else None
            ),
            highres_path=(
                save_highres_path
                if (save_highres_path is not None and save_highres_path.is_file())
                else None
            ),
            dataset_json_path=src_dataset_json,
            metrics=StageMetrics(
                stage_key=spec.key,
                cached=True,
                folds=folds,
                preprocessed_shape=(),
                tile_count=0,
                model_load_s=0.0,
                preprocessing_s=0.0,
                tile_inference_s=0.0,
                restoration_export_s=0.0,
                total_wall_s=0.0,
                peak_memory_bytes=0,
            ),
        )

    _check_destination_files(
        expected_outputs,
        input_files=input_files,
        overwrite=overwrite or continue_existing,
        extra_paths=(completion_receipt_path(output_prefix),),
    )

    mx, _ = import_mlx()
    if observe := before_peak_reset.get():
        observe()
    mx.reset_peak_memory()
    started = perf_counter()

    bundle: ModelBundle | None = None
    predictor: ArrayPredictor | None = None
    network_input: InputArray | None = None
    restored: RestoredPrediction | None = None
    try:
        if loaded_stage is not None:
            bundle, predictor = loaded_stage
            model_load_s = 0.0
        else:
            load_started = perf_counter()
            bundle, predictor = load_stage(weights_root, spec, folds, precision=precision)
            model_load_s = perf_counter() - load_started

        prep_started = perf_counter()
        properties: dict[str, object] = {"spacing": [float(s) for s in input_spacing_zyx]}
        prev_4d = None if previous_stage_zyx is None else previous_stage_zyx[np.newaxis, ...]
        preprocessed = preprocess_raw_case(
            data_czyx,
            properties,
            bundle.plans,
            segmentation_previous_stage=prev_4d,
            prefer_mlx=previous_stage_zyx is None,
        )
        del prev_4d
        network_input = preprocessed.data
        if preprocessed.previous_stage is not None:
            network_input = CascadeInput.prepare(
                np.asarray(preprocessed.data, dtype=np.float32),
                preprocessed.previous_stage[0], bundle.semantics.all_labels,
            )
        prep_shape = tuple(int(v) for v in network_input.shape)
        prep_props = preprocessed.properties
        del preprocessed
        gc.collect()
        preprocessing_s = perf_counter() - prep_started

        with tempfile.TemporaryDirectory(
            prefix=f".{output_prefix.name}.", dir=out_dir
        ) as staging_name:
            staging_dir = Path(staging_name)
            staged_highres_path = (
                None
                if save_highres_path is None
                else staging_dir / save_highres_path.name
            )
            infer_started = perf_counter()
            restored, device_restore_s = _infer_stage_prediction(
                predictor,
                network_input,
                prep_props,
                bundle,
                force_no_background=spec.force_no_background,
                save_probabilities=save_probabilities,
                save_highres_path=staged_highres_path,
                geom=geom,
                highres_mask_info=highres_mask_info,
            )
            patch = tuple(bundle.plans.configuration.patch_size)
            padded = tuple(max(s, t) for s, t in zip(prep_shape[-3:], patch, strict=True))
            tile_count = prod(
                len(axis) for axis in compute_steps(padded, patch, step_fraction=0.5)
            ) * len(folds)
            network_input = None
            tile_inference_s = perf_counter() - infer_started - device_restore_s

            export_started = perf_counter()
            seg_zyx = restored.segmentation
            if tissue_mask_zyx is not None:
                if tissue_mask_zyx.shape != seg_zyx.shape:
                    raise ContractError(
                        f"tissue mask shape {tissue_mask_zyx.shape} != "
                        f"prediction shape {seg_zyx.shape}"
                    )
                bg_in_mask = int(((seg_zyx == 0) & tissue_mask_zyx).sum())
                if bg_in_mask > 0:
                    raise ContractError(
                        f"{bg_in_mask} background voxels predicted inside tissue mask for "
                        f"{spec.key}"
                    )
                seg_zyx = (seg_zyx * tissue_mask_zyx).astype(np.uint16, copy=False)

            staged_seg_path = staging_dir / output_seg_path.name
            seg_orig = canonical_seg_zyx_to_original_xyz(seg_zyx, geom)
            save_nifti_array(seg_orig, geom.original_affine, staged_seg_path)

            staged_pairs: list[tuple[Path, Path]] = [(staged_seg_path, output_seg_path)]
            proba_written: Path | None = None
            if (
                save_probabilities
                and output_proba_path is not None
                and restored.probabilities is not None
            ):
                proba_czyx = restored.probabilities
                if tissue_mask_zyx is not None:
                    proba_czyx = mask_region_probabilities(
                        proba_czyx, tissue_mask_zyx, stage_key=spec.key
                    )
                proba_orig = canonical_proba_czyx_to_original_xyz1c(proba_czyx, geom)
                staged_proba_path = staging_dir / output_proba_path.name
                save_nifti_array(proba_orig, geom.original_affine, staged_proba_path)
                staged_pairs.append((staged_proba_path, output_proba_path))
                proba_written = output_proba_path

            highres_written: Path | None = None
            if (
                save_highres_path is not None
                and staged_highres_path is not None
                and staged_highres_path.is_file()
            ):
                staged_pairs.append((staged_highres_path, save_highres_path))
                highres_written = save_highres_path

            written_outputs = [output_seg_path]
            if proba_written is not None:
                written_outputs.append(proba_written)
            if highres_written is not None:
                written_outputs.append(highres_written)

            replace_outputs = overwrite or continue_existing
            if replace_outputs:
                # Invalidate any prior receipt before mutating outputs on disk. Otherwise
                # a receipt here belongs to another run that finished first.
                completion_receipt_path(output_prefix).unlink(missing_ok=True)
            publish_files(staged_pairs, overwrite=replace_outputs, name="SIAM v4 output")
            if replace_outputs:
                for stale in stale_optional_paths:
                    if stale.exists() and not stale.is_symlink():
                        stale.unlink()
            _write_receipt(output_prefix, written_outputs, receipt_identity)
            restoration_export_s = perf_counter() - export_started + device_restore_s

        peak_bytes = int(mx.get_peak_memory())
    finally:
        restored = None
        network_input = None
        if loaded_stage is None:
            predictor = None
            bundle = None
        gc.collect()
        mx.clear_cache()

    total_wall_s = perf_counter() - started
    return StageResult(
        seg_path=output_seg_path,
        proba_path=proba_written,
        highres_path=highres_written,
        dataset_json_path=src_dataset_json,
        metrics=StageMetrics(
            stage_key=spec.key,
            cached=False,
            folds=folds,
            preprocessed_shape=prep_shape,
            tile_count=tile_count,
            model_load_s=model_load_s,
            preprocessing_s=preprocessing_s,
            tile_inference_s=tile_inference_s,
            restoration_export_s=restoration_export_s,
            total_wall_s=total_wall_s,
            peak_memory_bytes=peak_bytes,
        ),
    )


@dataclass(frozen=True, slots=True)
class _TissuePaths:
    tissue: Path
    first_stage: Path | None
    probabilities: Path | None
    highres: Path | None
    stale: tuple[Path, ...]


def check_pipeline_destinations(
    image_path: Path,
    output_dir: Path,
    plan: ModelPlan,
    *,
    save_probabilities: bool,
    save_highres: bool,
    regroup_regions: bool,
    slicer_scene: bool,
    overwrite: bool,
) -> _TissuePaths:
    """Check every destination known before the tissue segmentation is available."""
    stem = nifti_stem(image_path)
    out_prefix = plan.output_prefix
    final_spacing = plan.final_tissue_model.spacing_mm

    tissue_filename = f"{out_prefix}{stem}.nii.gz"
    tissue_path = output_dir / tissue_filename
    possible_tissue_proba = output_dir / f"proba_{out_prefix}{stem}.nii.gz"
    proba_path = possible_tissue_proba if save_probabilities else None
    possible_tissue_hr = (
        output_dir / f"{_highres_prefix(final_spacing)}{out_prefix}{stem}.nii.gz"
    )
    highres_tissue_path = possible_tissue_hr if save_highres else None
    stale_tissue_optionals = tuple(
        path for path in (possible_tissue_proba, possible_tissue_hr)
        if path not in (proba_path, highres_tissue_path)
    )
    first_stage_path: Path | None = (
        None
        if plan.lowres
        else output_dir / "first_stage_pred" / f"Pre_{out_prefix}{stem}.nii.gz"
    )

    deterministic_outputs: list[Path] = [tissue_path]
    deterministic_receipts: list[Path] = [
        completion_receipt_path(_stage_output_prefix(tissue_path))
    ]
    if proba_path is not None:
        deterministic_outputs.append(proba_path)
    if highres_tissue_path is not None:
        deterministic_outputs.append(highres_tissue_path)
    if first_stage_path is not None:
        deterministic_outputs.append(first_stage_path)
        deterministic_receipts.append(
            completion_receipt_path(_stage_output_prefix(first_stage_path))
        )
    if regroup_regions and plan.region_models:
        regroupable = regroupable_regions(plan.region_models)
        if not regroupable:
            raise ContractError(
                "regroup_regions=True requires at least one sub-region with a tissue label "
                "(Lesion stays separate)"
            )
        regroup_prefix = all_lab_prefix(regroupable)
        deterministic_outputs.append(
            output_dir / f"{regroup_prefix}{tissue_filename.removeprefix('pred_')}"
        )
    _check_destination_files(
        deterministic_outputs,
        input_files=(image_path,),
        overwrite=overwrite,
        extra_paths=deterministic_receipts,
    )
    if slicer_scene:
        validate_slicer_scene_destinations(
            image_path=image_path,
            tissue_seg_path=tissue_path,
            output_dir=output_dir,
            expect_regrouped=regroup_regions and bool(plan.region_models),
            overwrite=overwrite,
        )

    return _TissuePaths(
        tissue_path, first_stage_path, proba_path, highres_tissue_path, stale_tissue_optionals,
    )


def run_pipeline(
    *,
    image_path: Path,
    output_dir: Path,
    weights_root: Path,
    weights_revision: str | None,
    plan: ModelPlan,
    zoom: float = 0.0,
    zoom_highres_only: bool = False,
    save_probabilities: bool = False,
    save_highres: bool = False,
    regroup_regions: bool = False,
    slicer_scene: bool = False,
    precision: str = "fast-fp32",
    resident_stages: Mapping[str, tuple[ModelBundle, ArrayPredictor]] | None = None,
    overwrite: bool = False,
    continue_existing: bool = False,
) -> PipelineResult:
    """Execute the full SIAM v4 pipeline for one 3-D NIfTI head volume."""
    started = perf_counter()
    paths = check_pipeline_destinations(
        image_path, output_dir, plan, save_probabilities=save_probabilities,
        save_highres=save_highres, regroup_regions=regroup_regions,
        slicer_scene=slicer_scene, overwrite=overwrite or continue_existing,
    )
    tissue_path, first_stage_path = paths.tissue, paths.first_stage
    proba_path, highres_tissue_path = paths.probabilities, paths.highres
    stem = nifti_stem(image_path)
    out_prefix = plan.output_prefix
    final_spacing = plan.final_tissue_model.spacing_mm
    hr_prefix = _highres_prefix(final_spacing) if save_highres else None

    input_sig = file_signature(image_path)
    try:
        img_xyz, img_affine = load_nifti_xyz(image_path)
        data_czyx, geom = canonicalize_xyz([img_xyz], img_affine)
        validate_zoom(
            zoom,
            zoom_highres_only=zoom_highres_only,
            lowres=plan.lowres,
            native_spacing_zyx=geom.native_spacing_zyx,
            final_tissue_spacing_zyx=final_spacing,
            case_name=image_path.name,
        )
    except ContractError as error:
        raise CaseInputError(str(error)) from error
    output_dir.mkdir(parents=True, exist_ok=True)

    stages: list[StageMetrics] = []

    if plan.lowres:
        lowres_spec = plan.tissue_models[0]
        lowres_folds = lowres_spec.selected_folds(plan.nb_fold)
        stage_spacing = effective_stage_spacing(
            geom.native_spacing_zyx,
            model_spacing_zyx=lowres_spec.spacing_mm,
            final_tissue_spacing_zyx=final_spacing,
            zoom=zoom,
            zoom_highres_only=zoom_highres_only,
            case_name=image_path.name,
        )
        identity: dict[str, object] = {
            "mode": "lowres",
            "model_key": lowres_spec.key,
            "model_rel_dir": lowres_spec.rel_dir,
            "configuration": lowres_spec.configuration,
            "folds": list(lowres_folds),
            "precision": precision,
            "zoom": float(zoom),
            "zoom_highres_only": bool(zoom_highres_only),
            "save_probabilities": bool(save_probabilities),
            "save_highres": bool(save_highres),
            "input": str(image_path.resolve()),
            "input_signature": input_sig,
            **_stage_weights_identity(weights_root, lowres_spec, lowres_folds, weights_revision),
        }
        stage_res = run_model_stage(
            weights_root=weights_root,
            spec=lowres_spec,
            folds=lowres_folds,
            data_czyx=data_czyx,
            geom=geom,
            input_spacing_zyx=stage_spacing,
            output_seg_path=tissue_path,
            input_files=(image_path,),
            receipt_identity=identity,
            precision=precision,
            save_probabilities=save_probabilities,
            output_proba_path=proba_path,
            save_highres_path=highres_tissue_path,
            loaded_stage=(
                None if resident_stages is None else resident_stages.get(lowres_spec.key)
            ),
            stale_optional_paths=paths.stale,
            overwrite=overwrite,
            continue_existing=continue_existing,
        )
        stages.append(stage_res.metrics)
        tissue_dataset_json = stage_res.dataset_json_path
    else:
        lowres_spec, fullres_spec = plan.tissue_models
        lowres_folds = lowres_spec.selected_folds(plan.nb_fold)
        fullres_folds = fullres_spec.selected_folds(plan.nb_fold)

        # Stage 1: 1 mm lowres tissue (save_proba and save_highres disabled, matching upstream).
        if first_stage_path is None:
            raise ContractError("cascade mode missing stage-1 output path")
        stage1_spacing = effective_stage_spacing(
            geom.native_spacing_zyx,
            model_spacing_zyx=lowres_spec.spacing_mm,
            final_tissue_spacing_zyx=final_spacing,
            zoom=zoom,
            zoom_highres_only=zoom_highres_only,
            case_name=image_path.name,
        )
        stage1_identity: dict[str, object] = {
            "mode": "cascade_stage1",
            "model_key": lowres_spec.key,
            "model_rel_dir": lowres_spec.rel_dir,
            "configuration": lowres_spec.configuration,
            "folds": list(lowres_folds),
            "precision": precision,
            "zoom": float(zoom),
            "zoom_highres_only": bool(zoom_highres_only),
            "input": str(image_path.resolve()),
            "input_signature": input_sig,
            **_stage_weights_identity(weights_root, lowres_spec, lowres_folds, weights_revision),
        }
        stage1_res = run_model_stage(
            weights_root=weights_root,
            spec=lowres_spec,
            folds=lowres_folds,
            data_czyx=data_czyx,
            geom=geom,
            input_spacing_zyx=stage1_spacing,
            output_seg_path=first_stage_path,
            input_files=(image_path,),
            receipt_identity=stage1_identity,
            precision=precision,
            loaded_stage=(
                None if resident_stages is None else resident_stages.get(lowres_spec.key)
            ),
            overwrite=overwrite,
            continue_existing=continue_existing,
        )
        stages.append(stage1_res.metrics)

        # Stage 2: 0.5 mm cascade fullres conditioned on stage-1 tissue mask.
        prev_xyz, prev_affine = load_label_nifti_xyz(first_stage_path)
        prev_czyx, _ = canonicalize_xyz([prev_xyz], prev_affine)
        prev_zyx = np.asarray(prev_czyx[0], dtype=np.int32)
        del prev_czyx, prev_xyz

        stage2_spacing = effective_stage_spacing(
            geom.native_spacing_zyx,
            model_spacing_zyx=fullres_spec.spacing_mm,
            final_tissue_spacing_zyx=final_spacing,
            zoom=zoom,
            zoom_highres_only=zoom_highres_only,
            case_name=image_path.name,
        )
        stage2_identity: dict[str, object] = {
            "mode": "cascade_stage2",
            "model_key": fullres_spec.key,
            "model_rel_dir": fullres_spec.rel_dir,
            "configuration": fullres_spec.configuration,
            "folds": list(fullres_folds),
            "precision": precision,
            "zoom": float(zoom),
            "zoom_highres_only": bool(zoom_highres_only),
            "save_probabilities": bool(save_probabilities),
            "save_highres": bool(save_highres),
            "input": str(image_path.resolve()),
            "input_signature": input_sig,
            "previous_stage": str(first_stage_path.resolve()),
            "previous_stage_signature": file_signature(first_stage_path),
            **_stage_weights_identity(weights_root, fullres_spec, fullres_folds, weights_revision),
        }
        stage2_res = run_model_stage(
            weights_root=weights_root,
            spec=fullres_spec,
            folds=fullres_folds,
            data_czyx=data_czyx,
            geom=geom,
            input_spacing_zyx=stage2_spacing,
            output_seg_path=tissue_path,
            input_files=(image_path, first_stage_path),
            receipt_identity=stage2_identity,
            precision=precision,
            previous_stage_zyx=prev_zyx,
            save_probabilities=save_probabilities,
            output_proba_path=proba_path,
            save_highres_path=highres_tissue_path,
            loaded_stage=(
                None if resident_stages is None else resident_stages.get(fullres_spec.key)
            ),
            stale_optional_paths=paths.stale,
            overwrite=overwrite,
            continue_existing=continue_existing,
        )
        del prev_zyx
        stages.append(stage2_res.metrics)
        tissue_dataset_json = stage2_res.dataset_json_path

    # Sub-region models.
    region_paths: dict[str, Path] = {}
    region_probabilities_paths: dict[str, Path] = {}
    region_highres_paths: dict[str, Path] = {}
    region_regroup_entries: dict[str, tuple[ModelSpec, Path, Path]] = {}
    skipped_small: list[str] = []

    if plan.region_models:
        tissue_xyz, _ = load_label_nifti_xyz(tissue_path)
        tissue_sig = file_signature(tissue_path)
        tissue_labels_raw = read_json_object(tissue_dataset_json).get("labels")
        if not isinstance(tissue_labels_raw, dict):
            raise ContractError(f"tissue dataset.json lacks labels: {tissue_dataset_json}")
        dic_lab: dict[str, int] = {
            k: v
            for k, v in cast(dict[object, object], tissue_labels_raw).items()
            if isinstance(k, str) and isinstance(v, int) and not isinstance(v, bool)
        }

        for rspec in plan.region_models:
            if rspec.output_subdir is None or rspec.region_name is None:
                raise ContractError(
                    f"region model {rspec.key} is missing output directory metadata"
                )
            rfolds = rspec.selected_folds(plan.nb_fold)
            reg_out_dir = output_dir / rspec.output_subdir
            reg_seg_path = reg_out_dir / f"{out_prefix}{stem}.nii.gz"

            if rspec.tissue_label is None:
                # Lesion: whole image + full tissue segmentation, no crop, no tissue mask.
                mask_bool = tissue_xyz > 0
                if int(mask_bool.sum()) < MIN_REGION_VOXELS:
                    skipped_small.append(rspec.region_name)
                    continue
                reg_data_czyx, reg_geom = canonicalize_xyz([img_xyz, tissue_xyz], img_affine)
                reg_tissue_mask_zyx: npt.NDArray[np.bool_] | None = None
                hr_mask_info: tuple[Path, tuple[int, ...]] | None = None
            else:
                tissue_id = dic_lab.get(rspec.tissue_label)
                if tissue_id is None:
                    raise ContractError(
                        f"tissue dataset.json lacks label {rspec.tissue_label!r} for {rspec.key}"
                    )
                mask_bool = tissue_xyz == tissue_id
                if int(mask_bool.sum()) < MIN_REGION_VOXELS:
                    skipped_small.append(rspec.region_name)
                    continue
                crop_img, crop_mask, crop_affine = crop_region_xyz(
                    img_xyz, mask_bool, img_affine
                )
                reg_data_czyx, reg_geom = canonicalize_xyz([crop_img, crop_mask], crop_affine)
                reg_tissue_mask_zyx = np.asarray(reg_data_czyx[1] > 0, dtype=bool)
                hr_mask_info = (
                    (highres_tissue_path, (tissue_id,))
                    if highres_tissue_path is not None
                    else None
                )

            reg_spacing = effective_stage_spacing(
                reg_geom.native_spacing_zyx,
                model_spacing_zyx=rspec.spacing_mm,
                final_tissue_spacing_zyx=final_spacing,
                zoom=zoom,
                zoom_highres_only=zoom_highres_only,
                case_name=image_path.name,
            )
            possible_reg_proba = reg_out_dir / f"proba_{out_prefix}{stem}.nii.gz"
            reg_proba_path = possible_reg_proba if save_probabilities else None
            possible_reg_hr = (
                reg_out_dir / f"{_highres_prefix(final_spacing)}{out_prefix}{stem}.nii.gz"
            )
            reg_hr_path: Path | None = None
            if (
                hr_prefix is not None
                and np.allclose(rspec.spacing_mm, final_spacing, atol=1e-3)
                and (hr_mask_info is None or hr_mask_info[0].is_file())
            ):
                reg_hr_path = reg_out_dir / f"{hr_prefix}{out_prefix}{stem}.nii.gz"
            stale_reg_optionals = tuple(
                path for path in (possible_reg_proba, possible_reg_hr)
                if path not in (reg_proba_path, reg_hr_path)
            )

            reg_identity: dict[str, object] = {
                "mode": "lowres_region" if plan.lowres else "cascade_region",
                "lowres": bool(plan.lowres),
                "model_key": rspec.key,
                "model_rel_dir": rspec.rel_dir,
                "configuration": rspec.configuration,
                "folds": list(rfolds),
                "precision": precision,
                "zoom": float(zoom),
                "zoom_highres_only": bool(zoom_highres_only),
                "save_probabilities": bool(save_probabilities),
                "save_highres": bool(reg_hr_path is not None),
                "input": str(image_path.resolve()),
                "input_signature": input_sig,
                "tissue": str(tissue_path.resolve()),
                "tissue_signature": tissue_sig,
                **_stage_weights_identity(weights_root, rspec, rfolds, weights_revision),
            }
            reg_res = run_model_stage(
                weights_root=weights_root,
                spec=rspec,
                folds=rfolds,
                data_czyx=reg_data_czyx,
                geom=reg_geom,
                input_spacing_zyx=reg_spacing,
                output_seg_path=reg_seg_path,
                input_files=(image_path, tissue_path),
                receipt_identity=reg_identity,
                precision=precision,
                tissue_mask_zyx=reg_tissue_mask_zyx,
                save_probabilities=save_probabilities,
                output_proba_path=reg_proba_path,
                save_highres_path=reg_hr_path,
                highres_mask_info=hr_mask_info,
                loaded_stage=(
                    None if resident_stages is None else resident_stages.get(rspec.key)
                ),
                stale_optional_paths=stale_reg_optionals,
                overwrite=overwrite,
                continue_existing=continue_existing,
            )
            stages.append(reg_res.metrics)
            region_paths[rspec.region_name] = reg_res.seg_path
            if reg_res.proba_path is not None:
                region_probabilities_paths[rspec.region_name] = reg_res.proba_path
            if reg_res.highres_path is not None:
                region_highres_paths[rspec.region_name] = reg_res.highres_path
            region_regroup_entries[rspec.key] = (rspec, reg_res.seg_path, reg_res.dataset_json_path)

    regroup_res: RegroupResult | None = None
    if regroup_regions and plan.region_models:
        regroup_res = regroup_case(
            tissue_seg_path=tissue_path,
            tissue_dataset_json=tissue_dataset_json,
            region_outputs=region_regroup_entries,
            requested_regions=plan.region_models,
            output_dir=output_dir,
            output_basename=tissue_path.name,
            overwrite=overwrite or continue_existing,
        )

    slicer_res: SlicerSceneResult | None = None
    if slicer_scene:
        slicer_res = write_slicer_scenes(
            image_path=image_path,
            tissue_seg_path=tissue_path,
            output_dir=output_dir,
            region_files=list(region_paths.values()),
            regroup_merged_path=None if regroup_res is None else regroup_res.merged_path,
            regroup_lobe_path=None if regroup_res is None else regroup_res.lobe_path,
            regroup_table_name=None if regroup_res is None else regroup_res.table_name,
            tissue_dataset_json=tissue_dataset_json,
            region_dataset_jsons={
                reg_path.parent: ds_json
                for _spec, reg_path, ds_json in region_regroup_entries.values()
            },
            overwrite=overwrite or continue_existing,
        )

    return PipelineResult(
        tissue_path=tissue_path,
        first_stage_path=first_stage_path,
        probabilities_path=proba_path,
        highres_path=highres_tissue_path,
        region_paths=region_paths,
        region_probabilities_paths=region_probabilities_paths,
        region_highres_paths=region_highres_paths,
        skipped_small_regions=tuple(skipped_small),
        regroup=regroup_res,
        slicer_scene=slicer_res,
        stages=tuple(stages),
        total_wall_s=perf_counter() - started,
        peak_memory_bytes=max((stage.peak_memory_bytes for stage in stages), default=0),
    )
