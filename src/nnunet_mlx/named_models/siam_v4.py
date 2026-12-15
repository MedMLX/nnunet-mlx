"""SIAM v4 (-m 4) head tissue, cascade, and sub-region segmentation, MedMLX model ``siam-v4``."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import cast

from medmlx_core.declarations import ModelDeclaration
from medmlx_core.errors import (
    AssetNotReadyError,
    InvalidInputError,
    MissingDependencyError,
    ModelExecutionError,
)
from medmlx_core.files import PathLike
from medmlx_core.outputs import Artifact, OutputLabel, RunResult, artifact

from nnunet_mlx.contracts import parse_boolean
from nnunet_mlx.errors import ContractError
from nnunet_mlx.named_models import READINESS
from nnunet_mlx.plans import read_json_object
from nnunet_mlx.siam_v4.catalog import (
    TISSUE_LABELS,
    UPSTREAM_NNUNET_COMMIT,
    UPSTREAM_SIAM_COMMIT,
    resolve_model_plan,
)

MODEL: ModelDeclaration = {
    "id": "siam-v4",
    "label": "SIAM v4 head tissue and sub-region segmentation",
    "task": "segmentation",
    "readiness": READINESS,
    "run": "nnunet_mlx.named_models.siam_v4:run",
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
    precision: str = "fast-fp32",
    continue_existing: bool = False,
) -> RunResult[dict[str, object]]:
    """Segment head tissues and optional sub-regions of one MRI or CT volume as SIAM v4 does.

    Reproduces ``siam-pred -m 4`` from upstream SIAM commit ``0d3e032`` natively
    in MLX on Metal without Torch or TorchIO. Only the safetensors weights and
    folds required by ``(lowres, regions, nb_fold)`` are downloaded and loaded.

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
        save_probabilities: Also write the 5-D NIfTI tissue probability volume
            (``proba_*.nii.gz``) in the input orientation.
        save_highres: Also write model-resolution canonical segmentations (``r05_*``).
        regroup_regions: Merge tissue and requested sub-regions into ``All_lab_Allen_*``
            or ``All_lab_AssN_*`` (plus GM lobe maps). Rejects selecting both
            ``GM_allen`` and ``GM_AssN`` together.
        slicer_scene: Unsupported in ``siam-v4``; kept separate from inference and
            rejected until verified.
        precision: ``"fast-fp32"`` (default), or opt-in ``"fast-fp16"`` / ``"source-fp32"``.
        continue_existing: Reuse already-completed stage outputs in ``output_dir``
            whose completion receipts match every input and option.
    """
    from nnunet_mlx.medmlx import NIFTI_ENDINGS, SOURCE_FLOAT32
    from nnunet_mlx.runtime import runtime_info
    from nnunet_mlx.siam_v4.engine import run_pipeline
    from nnunet_mlx.siam_v4.regroup import load_label_table
    from nnunet_mlx.siam_v4.weights import ensure_plan_weights

    try:
        for flag_name, flag_val in (
            ("overwrite", overwrite),
            ("lowres", lowres),
            ("zoom_highres_only", zoom_highres_only),
            ("save_probabilities", save_probabilities),
            ("save_highres", save_highres),
            ("regroup_regions", regroup_regions),
            ("slicer_scene", slicer_scene),
            ("continue_existing", continue_existing),
        ):
            parse_boolean(flag_val, name=flag_name)
        if slicer_scene:
            raise ContractError(
                "slicer_scene export is unsupported in siam-v4 and kept separate from inference"
            )
        if precision not in {"fast-fp32", "fast-fp16", SOURCE_FLOAT32}:
            raise ContractError(f"unsupported precision {precision!r}")
        source = Path(image_path).expanduser()
        if not source.is_file():
            raise ContractError(f"Missing input image: {source}")
        if not source.name.endswith(NIFTI_ENDINGS):
            raise ContractError(
                f"SIAM v4 input must be a NIfTI image (.nii or .nii.gz): {source}"
            )
        out = Path(output_dir).expanduser()
        if out.exists() and not out.is_dir():
            raise ContractError(f"output_dir must be a directory: {out}")
        plan = resolve_model_plan(
            lowres=lowres,
            regions=regions,
            nb_fold=nb_fold,
            regroup_regions=regroup_regions,
        )
    except ContractError as error:
        raise InvalidInputError(str(error)) from error

    try:
        backend = runtime_info().backend
    except ContractError as error:
        raise MissingDependencyError(str(error)) from error

    weights_root, resolved_revision = ensure_plan_weights(plan, weights_path=weights_path)

    try:
        result = run_pipeline(
            image_path=source,
            output_dir=out,
            weights_root=weights_root,
            weights_revision=resolved_revision,
            plan=plan,
            zoom=zoom,
            zoom_highres_only=zoom_highres_only,
            save_probabilities=save_probabilities,
            save_highres=save_highres,
            regroup_regions=regroup_regions,
            precision=precision,
            overwrite=overwrite,
            continue_existing=continue_existing,
        )
    except (AssetNotReadyError, InvalidInputError, MissingDependencyError):
        raise
    except ContractError as error:
        msg = str(error)
        if (
            "already exist" in msg
            or "must differ" in msg
            or "zoom" in msg
            or "3-D" in msg
            or "regroup" in msg
        ):
            raise InvalidInputError(msg) from error
        raise ModelExecutionError(msg) from error

    tissue_label_items: list[dict[str, object]] = [
        {"value": value, "name": name} for value, name in sorted(TISSUE_LABELS.items())
    ]
    outputs: dict[str, str] = {"mask": result.tissue_path.resolve().as_posix()}
    artifacts: dict[str, Artifact] = {
        "mask": artifact(
            kind="label_map",
            coordinate_space="image_physical",
            grid_of="image_path",
            labels=[
                {"value": cast(int, item["value"]), "name": cast(str, item["name"])}
                for item in tissue_label_items
            ],
        )
    }
    if result.first_stage_path is not None:
        outputs["first_stage"] = result.first_stage_path.resolve().as_posix()
        artifacts["first_stage"] = artifact(
            kind="label_map",
            coordinate_space="image_physical",
            grid_of="image_path",
            labels=[
                {"value": cast(int, item["value"]), "name": cast(str, item["name"])}
                for item in tissue_label_items
            ],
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
            labels=[
                {"value": cast(int, item["value"]), "name": cast(str, item["name"])}
                for item in tissue_label_items
            ],
        )
    for reg_name, reg_path in sorted(result.region_paths.items()):
        role = f"region_{reg_name}"
        outputs[role] = reg_path.resolve().as_posix()
        reg_labels: list[OutputLabel] = []
        reg_ds_json = reg_path.parent / "dataset.json"
        if reg_ds_json.is_file():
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
