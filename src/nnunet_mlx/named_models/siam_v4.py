"""SIAM v4 (-m 4) head tissue, cascade, and sub-region segmentation, MedMLX model ``siam-v4``."""

from __future__ import annotations

import gc
import os
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Self, cast

from medmlx_core.declarations import ModelDeclaration
from medmlx_core.errors import (
    InvalidInputError,
    MissingDependencyError,
    ModelExecutionError,
)
from medmlx_core.files import PathLike
from medmlx_core.outputs import Artifact, OutputLabel, RunResult, artifact

from nnunet_mlx.contracts import parse_boolean
from nnunet_mlx.errors import ContractError
from nnunet_mlx.named_models import READINESS, CheckpointSource
from nnunet_mlx.plans import read_json_object
from nnunet_mlx.siam_v4 import CaseInputError
from nnunet_mlx.siam_v4.catalog import (
    TISSUE_LABELS,
    UPSTREAM_NNUNET_COMMIT,
    UPSTREAM_SIAM_COMMIT,
    ModelPlan,
    check_one_gm,
    regroupable_regions,
    resolve_model_plan,
)

if TYPE_CHECKING:
    from nnunet_mlx.model.folder import ModelBundle
    from nnunet_mlx.prediction.inference import ArrayPredictor
    from nnunet_mlx.siam_v4.engine import PipelineResult


SOURCE = CheckpointSource(
    id="siam-v4-hf",
    label="SIAM v4 head tissue cascade and sub-regions",
    dataset="Dataset782_Ano4DS_vAllen_nolesP2",
    input_channels=("Head MRI or CT",),
    asset_hint=(
        "Omit weights_path to download only the checkpoints required for the selected "
        "resolution, folds, and regions at pinned revision {revision}; medmlx setup siam-v4 "
        "pre-downloads the 1 mm and 0.5 mm tissue models. Verify upstream weight terms "
        "before redistribution."
    ),
)

MODEL: ModelDeclaration = {
    "id": "siam-v4",
    "label": "SIAM v4 head tissue and sub-region segmentation",
    "task": "segmentation",
    "readiness": READINESS,
    "run": "nnunet_mlx.named_models.siam_v4:run",
    "validate_arguments": "nnunet_mlx.named_models.siam_v4:validate_arguments",
    "missing_cached_files": "nnunet_mlx.named_models.siam_v4:missing_cached_files",
    "estimate_peak_bytes": "nnunet_mlx.medmlx:estimate_peak_bytes",
    "cohort": "nnunet_mlx.named_models.siam_v4:load_model",
    "input_requirements": [
        {"images": {"image_path": {"modality": "MRI"}}},
        {"images": {"image_path": {"modality": "CT"}}},
    ],
    "summary": (
        "Contrast-agnostic full-head tissue cascade (1 mm -> 0.5 mm) and optional "
        "anatomical sub-region segmentation of one MRI or CT volume (SIAM v0.4)."
    ),
    # Measured MLX peak on full-head T1 (9.7 GB 0.5 mm tissue cascade; 9.9 GB with Head_P2).
    "peak_memory_gb": 9.9,
    "labels": {str(k): v for k, v in TISSUE_LABELS.items() if k > 0},
    "example_arguments": {
        "image_path": "head_t1.nii.gz",
        "output_dir": "siam_v4_out",
        "lowres": True,
        "regions": "none",
    },
}


@contextmanager
def observe_memory_resets(observe: Callable[[], object]) -> Generator[None]:
    """Notify the current supervisor before discarding each stage's MLX peak."""
    from nnunet_mlx.siam_v4.engine import before_peak_reset

    token = before_peak_reset.set(observe)
    try:
        yield
    finally:
        before_peak_reset.reset(token)


def _validate_model_options(
    *,
    lowres: bool,
    regions: str | Sequence[str],
    nb_fold: int,
    regroup_regions: bool,
    precision: str,
) -> ModelPlan:
    try:
        parse_boolean(lowres, name="lowres")
        parse_boolean(regroup_regions, name="regroup_regions")
        if precision not in {"fast-fp32", "fast-fp16"}:
            raise ContractError(f"unsupported precision {precision!r}")
        return resolve_model_plan(
            lowres=lowres,
            regions=regions,
            nb_fold=nb_fold,
            regroup_regions=regroup_regions,
        )
    except ContractError as error:
        raise InvalidInputError(str(error)) from error


def _validate_case_options(
    *,
    image_path: PathLike,
    output_dir: PathLike,
    overwrite: bool,
    zoom: float,
    zoom_highres_only: bool,
    save_probabilities: bool,
    save_highres: bool,
    regroup_regions: bool,
    slicer_scene: bool,
    continue_existing: bool,
    plan: ModelPlan,
) -> tuple[Path, Path]:
    from medmlx_core.volumes import inspect_volume

    from nnunet_mlx.medmlx import NIFTI_ENDINGS
    from nnunet_mlx.siam_v4.geometry import validate_zoom_options

    try:
        for flag_name, flag_val in (
            ("overwrite", overwrite),
            ("zoom_highres_only", zoom_highres_only),
            ("save_probabilities", save_probabilities),
            ("save_highres", save_highres),
            ("regroup_regions", regroup_regions),
            ("slicer_scene", slicer_scene),
            ("continue_existing", continue_existing),
        ):
            parse_boolean(flag_val, name=flag_name)
        validate_zoom_options(
            zoom, zoom_highres_only=zoom_highres_only, lowres=plan.lowres
        )
        if regroup_regions:
            if not plan.region_models:
                raise ContractError(
                    "regroup_regions=True requires at least one sub-region in regions (not 'none')"
                )
            if not regroupable_regions(plan.region_models):
                raise ContractError(
                    "regroup_regions=True requires at least one sub-region with a tissue label "
                    "(Lesion is kept separate and cannot be regrouped alone)"
                )
            check_one_gm(plan.region_models)
        source = Path(image_path).expanduser()
        if not source.is_file():
            raise ContractError(f"Missing input image: {source}")
        if not source.name.lower().endswith(NIFTI_ENDINGS):
            raise ContractError(
                f"SIAM v4 input must be a NIfTI image (.nii or .nii.gz): {source}"
            )
        out = Path(output_dir).expanduser()
        if out.exists() and not out.is_dir():
            raise ContractError(f"output_dir must be a directory: {out}")
        inspect_volume(source)
        return source, out
    except ContractError as error:
        raise InvalidInputError(str(error)) from error


def _build_run_result(
    result: PipelineResult,
    *,
    plan: ModelPlan,
    weights_root: Path,
    resolved_revision: str | None,
    zoom: float,
    zoom_highres_only: bool,
    save_probabilities: bool,
    save_highres: bool,
    regroup_regions: bool,
    slicer_scene: bool,
    precision: str,
    backend: str,
) -> RunResult[dict[str, object]]:
    from nnunet_mlx.siam_v4.regroup import load_label_table

    tissue_label_items: list[OutputLabel] = [
        {"value": value, "name": name} for value, name in sorted(TISSUE_LABELS.items())
    ]
    outputs: dict[str, str] = {"mask": result.tissue_path.resolve().as_posix()}
    artifacts: dict[str, Artifact] = {
        "mask": artifact(
            kind="label_map",
            coordinate_space="image_physical",
            grid_of="image_path",
            labels=tissue_label_items,
        )
    }
    if result.first_stage_path is not None:
        outputs["first_stage"] = result.first_stage_path.resolve().as_posix()
        artifacts["first_stage"] = artifact(
            kind="label_map",
            coordinate_space="image_physical",
            grid_of="image_path",
            labels=tissue_label_items,
        )
    if result.probabilities_path is not None:
        outputs["probabilities"] = result.probabilities_path.resolve().as_posix()
        artifacts["probabilities"] = artifact(
            kind="scalar_field",
            coordinate_space="image_physical",
            grid_of="image_path",
        )
    if result.highres_path is not None:
        outputs["highres_mask"] = result.highres_path.resolve().as_posix()
        artifacts["highres_mask"] = artifact(
            kind="label_map",
            coordinate_space="image_physical",
            labels=tissue_label_items,
        )
    region_dataset_jsons = {
        rspec.region_name: weights_root / rspec.rel_dir / "dataset.json"
        for rspec in plan.region_models
        if rspec.region_name is not None
    }
    for reg_name, reg_path in sorted(result.region_paths.items()):
        role = f"region_{reg_name}"
        outputs[role] = reg_path.resolve().as_posix()
        reg_labels: list[OutputLabel] = []
        reg_ds_json = region_dataset_jsons.get(reg_name)
        if reg_ds_json is not None and reg_ds_json.is_file():
            raw_labels = read_json_object(reg_ds_json).get("labels")
            if isinstance(raw_labels, dict):
                pairs = [
                    (val, name)
                    for name, val in cast(dict[object, object], raw_labels).items()
                    if isinstance(name, str) and isinstance(val, int) and not isinstance(val, bool)
                ]
                reg_labels = [{"value": val, "name": name} for val, name in sorted(pairs)]
        artifacts[role] = artifact(
            kind="label_map",
            coordinate_space="image_physical",
            grid_of="image_path" if reg_name == "Lesion" else None,
            labels=reg_labels,
        )
        if reg_name in result.region_probabilities_paths:
            prob_role = f"{role}_probabilities"
            outputs[prob_role] = result.region_probabilities_paths[reg_name].resolve().as_posix()
            artifacts[prob_role] = artifact(
                kind="scalar_field",
                coordinate_space="image_physical",
                grid_of="image_path" if reg_name == "Lesion" else None,
            )
        if reg_name in result.region_highres_paths:
            hr_role = f"{role}_highres_mask"
            outputs[hr_role] = result.region_highres_paths[reg_name].resolve().as_posix()
            artifacts[hr_role] = artifact(
                kind="label_map",
                coordinate_space="image_physical",
                labels=reg_labels,
            )
    if result.regroup is not None:
        table = load_label_table(result.regroup.table_name)
        outputs["regrouped"] = result.regroup.merged_path.resolve().as_posix()
        artifacts["regrouped"] = artifact(
            kind="label_map",
            coordinate_space="image_physical",
            grid_of="image_path",
            labels=[
                {"value": int(val), "name": str(name)}
                for val, name in sorted(table.label_to_name.items())
            ],
        )
        if result.regroup.lobe_path is not None:
            outputs["lobes"] = result.regroup.lobe_path.resolve().as_posix()
            artifacts["lobes"] = artifact(
                kind="label_map",
                coordinate_space="image_physical",
                grid_of="image_path",
                labels=[
                    {"value": int(val), "name": str(name)}
                    for name, val in sorted(
                        table.lobe_name_to_value.items(), key=lambda kv: kv[1]
                    )
                ],
            )
    if result.slicer_scene is not None:
        outputs["slicer_scene_all_region"] = (
            result.slicer_scene.all_region_scene_path.resolve().as_posix()
        )
        artifacts["slicer_scene_all_region"] = artifact(
            kind="preview",
            coordinate_space="not_applicable",
        )
        if result.slicer_scene.regrouped_scene_path is not None:
            outputs["slicer_scene_regrouped"] = (
                result.slicer_scene.regrouped_scene_path.resolve().as_posix()
            )
            artifacts["slicer_scene_regrouped"] = artifact(
                kind="preview",
                coordinate_space="not_applicable",
            )
        outputs["slicer_open_script"] = result.slicer_scene.open_script_path.resolve().as_posix()
        artifacts["slicer_open_script"] = artifact(
            kind="report",
            coordinate_space="not_applicable",
        )

    details: dict[str, object] = {
        "upstream_siam_commit": UPSTREAM_SIAM_COMMIT,
        "upstream_nnunet_commit": UPSTREAM_NNUNET_COMMIT,
        "weights_revision": resolved_revision,
        "mode": "lowres" if plan.lowres else "cascade",
        "lowres": plan.lowres,
        "regions_requested": [m.region_name for m in plan.region_models],
        "regions_skipped_small": list(result.skipped_small_regions),
        "nb_fold": plan.nb_fold,
        "zoom": float(zoom),
        "zoom_highres_only": bool(zoom_highres_only),
        "save_probabilities": bool(save_probabilities),
        "save_highres": bool(save_highres),
        "regroup_regions": bool(regroup_regions),
        "slicer_scene": bool(slicer_scene),
        "regroup_table": None if result.regroup is None else result.regroup.table_name,
        "regroup_fallback_tissues": (
            {} if result.regroup is None else dict(result.regroup.fallback_tissues)
        ),
        "precision": precision,
        "backend": backend,
        "labels": tissue_label_items,
        "stages": [stage.to_payload() for stage in result.stages],
        "metrics": {
            "total_wall_s": result.total_wall_s,
            "peak_memory_bytes": result.peak_memory_bytes,
        },
    }
    return {
        "outputs": outputs,
        "artifacts": artifacts,
        "details": details,
    }


def _execute_case(
    *,
    image_path: Path,
    output_dir: Path,
    weights_root: Path,
    weights_revision: str | None,
    plan: ModelPlan,
    backend: str,
    precision: str,
    overwrite: bool,
    zoom: float,
    zoom_highres_only: bool,
    save_probabilities: bool,
    save_highres: bool,
    regroup_regions: bool,
    slicer_scene: bool,
    continue_existing: bool,
    resident_stages: Mapping[str, tuple[ModelBundle, ArrayPredictor]] | None = None,
) -> RunResult[dict[str, object]]:
    from nnunet_mlx.siam_v4.engine import run_pipeline

    try:
        result = run_pipeline(
            image_path=image_path,
            output_dir=output_dir,
            weights_root=weights_root,
            weights_revision=weights_revision,
            plan=plan,
            zoom=zoom,
            zoom_highres_only=zoom_highres_only,
            save_probabilities=save_probabilities,
            save_highres=save_highres,
            regroup_regions=regroup_regions,
            slicer_scene=slicer_scene,
            precision=precision,
            resident_stages=resident_stages,
            overwrite=overwrite,
            continue_existing=continue_existing,
        )
    except CaseInputError as error:
        raise InvalidInputError(str(error)) from error
    except ContractError as error:
        raise ModelExecutionError(str(error)) from error

    return _build_run_result(
        result,
        plan=plan,
        weights_root=weights_root,
        resolved_revision=weights_revision,
        zoom=zoom,
        zoom_highres_only=zoom_highres_only,
        save_probabilities=save_probabilities,
        save_highres=save_highres,
        regroup_regions=regroup_regions,
        slicer_scene=slicer_scene,
        precision=precision,
        backend=backend,
    )


def validate_arguments(
    *, lowres: bool, regions: str | Sequence[str], nb_fold: int, regroup_regions: bool,
    precision: str, zoom: float, zoom_highres_only: bool, **_: object,
) -> None:
    """Resolve the staged model selection and zoom without loading any networks."""
    from nnunet_mlx.siam_v4.geometry import validate_zoom_options

    plan = _validate_model_options(
        lowres=lowres, regions=regions, nb_fold=nb_fold, regroup_regions=regroup_regions,
        precision=precision,
    )
    validate_zoom_options(zoom, zoom_highres_only=zoom_highres_only, lowres=plan.lowres)


def missing_cached_files(*, arguments: Mapping[str, object]) -> tuple[str, ...]:
    """Return required SIAM v4 plan files not yet cached at the pinned revision.

    Inspects the exact ``(lowres, regions, nb_fold)`` file plan against the
    managed cache (or supplied ``weights_path``) using ``siam_v4.weights``
    helpers without downloading weights or initializing any accelerator.
    """
    from nnunet_mlx.siam_v4.weights import missing_cached_plan_files

    raw_weights_path = arguments.get("weights_path")
    if raw_weights_path is None:
        weights_path: PathLike | None = None
    elif isinstance(raw_weights_path, str | os.PathLike):
        weights_path = cast(PathLike, raw_weights_path)
    else:
        raise InvalidInputError(f"weights_path must be a path or None, got {raw_weights_path!r}")

    # The hub has already bound and validated these arguments. Use the same
    # resolver for defaults and for the files needed by each selected stage.
    plan = _validate_model_options(
        lowres=cast(bool, arguments.get("lowres", False)),
        regions=cast(str | Sequence[str], arguments.get("regions", "none")),
        nb_fold=cast(int, arguments.get("nb_fold", 0)),
        regroup_regions=cast(bool, arguments.get("regroup_regions", False)),
        precision=cast(str, arguments.get("precision", "fast-fp32")),
    )
    return missing_cached_plan_files(plan, weights_path=weights_path)


def run(
    *,
    image_path: PathLike,
    output_dir: PathLike,
    weights_path: PathLike | None = None,
    overwrite: bool = False,
    lowres: bool = False,
    regions: str | Sequence[str] = "none",
    nb_fold: int = 0,
    zoom: float = 0.0,
    zoom_highres_only: bool = False,
    save_probabilities: bool = False,
    save_highres: bool = False,
    regroup_regions: bool = False,
    slicer_scene: bool = False,
    precision: Literal["fast-fp32", "fast-fp16"] = "fast-fp32",
    continue_existing: bool = False,
) -> RunResult[dict[str, object]]:
    """Segment head tissues and optional sub-regions of one MRI or CT volume as SIAM v4 does.

    Reproduces ``siam-pred -m 4`` from upstream SIAM tag ``v0.4`` (commit ``44c7264``)
    natively in MLX on Metal without Torch or TorchIO. Only the safetensors weights
    and folds required by ``(lowres, regions, nb_fold)`` are downloaded and loaded.

    Args:
        image_path: One 3-D NIfTI head volume (.nii or .nii.gz) of any contrast.
        output_dir: Output directory; created if missing.
        weights_path: Local SIAM v4 weights root (containing ``Dataset782_*``
            and ``regions/``). When omitted, required files download selectively
            from ``RomainValabregue/siam-model-v04`` at pinned revision ``e8f482db``.
        overwrite: Allow replacing existing outputs; input/output aliases are refused.
        lowres: Skip the 0.5 mm cascade stage and run the 1 mm tissue model
            (``siamV04_res1mm_*``) and 1 mm sub-region variants where available
            (CSF, Head, deep_nuclei; Lesion still uses its 0.5 mm model).
        regions: ``"none"`` (tissue only, default), ``"all"``, or comma-separated /
            sequence of region names from ``CSF, GM_allen, GM_AssN, WM, Cereb,
            deep_nuclei, Thal, Head, Skull, Lesion``.
        nb_fold: Use only the first N folds of each selected model (0 uses all folds).
        zoom: Header spacing multiplier (0 = unchanged header spacing, >0 = factor
            per axis without reslicing, -1 = automatic zoom to final tissue spacing).
        zoom_highres_only: Apply ``zoom`` only to models matching the final tissue
            resolution (0.5 mm models in cascade mode); rejected with ``lowres=True``.
        save_probabilities: Also write 5-D NIfTI probability volumes
            (``proba_*.nii.gz``) in the input orientation for the tissue stage
            and each selected sub-region (masked to the tissue mask on the
            cropped grid for tissue sub-regions; full grid for ``Lesion``).
        save_highres: Also write model-resolution canonical segmentations
            (``r05_*`` / ``r1_*``) for the final tissue stage and
            matching-resolution sub-regions.
        regroup_regions: Merge tissue and requested sub-regions into ``All_lab_Allen_*``
            or ``All_lab_AssN_*`` (plus GM lobe maps). Rejects selecting both
            ``GM_allen`` and ``GM_AssN`` together.
        slicer_scene: Write 3D Slicer scenes (``.mrml``), color tables (``.ctbl``),
            GM lobe groups (``segment_groups.json``), and ``open_scene.py`` in
            ``<output_dir>/slicer_scene``.
        precision: ``"fast-fp32"`` (default) or opt-in ``"fast-fp16"``.
        continue_existing: Reuse already-completed stage outputs in ``output_dir``
            whose completion receipts match every input and option.
    """
    from nnunet_mlx.runtime import runtime_info
    from nnunet_mlx.siam_v4.weights import ensure_plan_weights

    plan = _validate_model_options(
        lowres=lowres,
        regions=regions,
        nb_fold=nb_fold,
        regroup_regions=regroup_regions,
        precision=precision,
    )
    source, out = _validate_case_options(
        image_path=image_path,
        output_dir=output_dir,
        overwrite=overwrite,
        zoom=zoom,
        zoom_highres_only=zoom_highres_only,
        save_probabilities=save_probabilities,
        save_highres=save_highres,
        regroup_regions=regroup_regions,
        slicer_scene=slicer_scene,
        continue_existing=continue_existing,
        plan=plan,
    )

    from nnunet_mlx.siam_v4.engine import check_pipeline_destinations

    # Recheck in run_pipeline after a possible download and for direct engine callers.
    try:
        check_pipeline_destinations(
            source, out, plan, save_probabilities=save_probabilities,
            save_highres=save_highres, regroup_regions=regroup_regions,
            slicer_scene=slicer_scene, overwrite=overwrite or continue_existing,
        )
    except ContractError as error:
        raise InvalidInputError(str(error)) from error

    try:
        backend = runtime_info().backend
    except ContractError as error:
        raise MissingDependencyError(str(error)) from error

    weights_root, resolved_revision = ensure_plan_weights(plan, weights_path=weights_path)
    return _execute_case(
        image_path=source,
        output_dir=out,
        weights_root=weights_root,
        weights_revision=resolved_revision,
        plan=plan,
        backend=backend,
        precision=precision,
        overwrite=overwrite,
        zoom=zoom,
        zoom_highres_only=zoom_highres_only,
        save_probabilities=save_probabilities,
        save_highres=save_highres,
        regroup_regions=regroup_regions,
        slicer_scene=slicer_scene,
        continue_existing=continue_existing,
    )


class SiamV4Model:
    """Prepared SIAM v4 runner for repeated head MRI/CT scans, MedMLX cohorts, and sessions."""

    def __init__(
        self,
        *,
        plan: ModelPlan,
        weights_root: Path,
        weights_revision: str | None,
        precision: str,
        regroup_regions: bool,
        backend: str,
        resident_stages: dict[str, tuple[ModelBundle, ArrayPredictor]],
    ) -> None:
        self._plan = plan
        self._weights_root = weights_root
        self._weights_revision = weights_revision
        self._precision = precision
        self._regroup_regions = regroup_regions
        self._backend = backend
        self._resident_stages = resident_stages
        self._closed = False

    def run(
        self,
        *,
        image_path: PathLike,
        output_dir: PathLike,
        overwrite: bool = False,
        zoom: float = 0.0,
        zoom_highres_only: bool = False,
        save_probabilities: bool = False,
        save_highres: bool = False,
        regroup_regions: bool | None = None,
        slicer_scene: bool = False,
        continue_existing: bool = False,
    ) -> RunResult[dict[str, object]]:
        """Segment one volume using the prepared SIAM v4 plan and cached weights."""
        if self._closed:
            raise RuntimeError("SIAM v4 model is closed")
        effective_regroup = self._regroup_regions if regroup_regions is None else regroup_regions
        source, out = _validate_case_options(
            image_path=image_path,
            output_dir=output_dir,
            overwrite=overwrite,
            zoom=zoom,
            zoom_highres_only=zoom_highres_only,
            save_probabilities=save_probabilities,
            save_highres=save_highres,
            regroup_regions=effective_regroup,
            slicer_scene=slicer_scene,
            continue_existing=continue_existing,
            plan=self._plan,
        )
        return _execute_case(
            image_path=source,
            output_dir=out,
            weights_root=self._weights_root,
            weights_revision=self._weights_revision,
            plan=self._plan,
            backend=self._backend,
            precision=self._precision,
            overwrite=overwrite,
            zoom=zoom,
            zoom_highres_only=zoom_highres_only,
            save_probabilities=save_probabilities,
            save_highres=save_highres,
            regroup_regions=effective_regroup,
            slicer_scene=slicer_scene,
            continue_existing=continue_existing,
            resident_stages=self._resident_stages,
        )

    def close(self) -> None:
        """Release any resident Metal model bundles and clear MLX buffer caches."""
        if self._closed:
            return
        had_resident = bool(self._resident_stages)
        self._resident_stages.clear()
        self._closed = True
        if had_resident:
            from nnunet_mlx.runtime import import_mlx

            gc.collect()
            mx, _ = import_mlx()
            mx.clear_cache()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def load_model(
    *,
    weights_path: PathLike | None = None,
    lowres: bool = False,
    regions: str | Sequence[str] = "none",
    nb_fold: int = 0,
    regroup_regions: bool = False,
    precision: Literal["fast-fp32", "fast-fp16"] = "fast-fp32",
) -> SiamV4Model:
    """Prepare SIAM v4 weights and plan once for cohort or warm-session inference.

    Single-stage plans (such as ``lowres=True, regions="none"``) keep the loaded
    model resident across cases; multi-stage plans load and release each stage
    sequentially per case within the 9.9 GB memory budget.
    """
    from nnunet_mlx.runtime import runtime_info
    from nnunet_mlx.siam_v4.engine import load_stage
    from nnunet_mlx.siam_v4.weights import ensure_plan_weights

    plan = _validate_model_options(
        lowres=lowres,
        regions=regions,
        nb_fold=nb_fold,
        regroup_regions=regroup_regions,
        precision=precision,
    )
    try:
        backend = runtime_info().backend
    except ContractError as error:
        raise MissingDependencyError(str(error)) from error

    weights_root, resolved_revision = ensure_plan_weights(plan, weights_path=weights_path)
    resident_stages: dict[str, tuple[ModelBundle, ArrayPredictor]] = {}
    if len(plan.all_models) == 1:
        spec = plan.all_models[0]
        resident_stages[spec.key] = load_stage(
            weights_root,
            spec,
            spec.selected_folds(plan.nb_fold),
            precision=precision,
        )
    return SiamV4Model(
        plan=plan,
        weights_root=weights_root,
        weights_revision=resolved_revision,
        precision=precision,
        regroup_regions=regroup_regions,
        backend=backend,
        resident_stages=resident_stages,
    )
