"""Host contract tests for SIAM v4 planning, geometry, regrouping, and offline caching."""

from __future__ import annotations

import inspect
import json
import os
import sys
import threading
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import cast

import numpy as np
import numpy.typing as npt
import pytest
from medmlx_core.cli import evaluate_annotation
from medmlx_core.errors import AssetNotReadyError, InvalidInputError, ModelExecutionError

from nnunet_mlx.data.labels import parse_dataset_label_semantics
from nnunet_mlx.errors import ContractError
from nnunet_mlx.model.folder import ModelBundle
from nnunet_mlx.named_models import siam_v4
from nnunet_mlx.plans import PlansContract
from nnunet_mlx.prediction.export import RestoredPrediction, completion_receipt_path
from nnunet_mlx.siam_v4.catalog import (
    HF_REPO,
    HF_REVISION,
    TISSUE_LOWRES,
    resolve_model_plan,
)
from nnunet_mlx.siam_v4.engine import (
    BG_LOGIT,
    StageResult,
    load_stage,
    run_model_stage,
    run_pipeline,
    write_highres_from_logits,
)
from nnunet_mlx.siam_v4.geometry import (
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
from nnunet_mlx.siam_v4.regroup import (
    ALL_LAB_TABLE_ALLEN,
    ALL_LAB_TABLE_ASSN,
    load_label_table,
    regroup_case,
)
from nnunet_mlx.siam_v4.slicer_scene import (
    validate_slicer_scene_destinations,
    write_slicer_scenes,
)
from nnunet_mlx.siam_v4.weights import default_cache_root, ensure_plan_weights


@pytest.mark.host
def test_plan_resolution_selects_resolution_specific_models_and_lesion() -> None:
    """Cascade selects 0.5 mm P2 checkpoints; lowres selects 1 mm P4 for CSF/Head/deep_nuclei."""
    lowres_none = resolve_model_plan(lowres=True, regions="none", nb_fold=1)
    assert lowres_none.output_prefix == "siamV04_res1mm_"
    assert len(lowres_none.tissue_models) == 1
    assert lowres_none.region_models == ()
    files = lowres_none.required_repo_files()
    assert "config.json" in files
    assert any(f.endswith("3d_lowres/fold_0/checkpoint_final.safetensors") for f in files)
    assert not any("3d_cascade_fullres" in f or "fold_1" in f or "regions/" in f for f in files)

    lowres_sub = resolve_model_plan(
        lowres=True, regions=["CSF", "Head", "deep_nuclei", "Lesion", "GM_AssN"], nb_fold=0
    )
    by_name_lr = {m.region_name: m for m in lowres_sub.region_models}
    assert by_name_lr["CSF"].spacing_mm == (1.0, 1.0, 1.0)
    assert by_name_lr["CSF"].configuration == "3d_lowres"
    assert by_name_lr["CSF"].folds == (0, 1, 2, 3, 4)
    assert by_name_lr["deep_nuclei"].spacing_mm == (1.0, 1.0, 1.0)
    assert by_name_lr["deep_nuclei"].configuration == "3d_lowres"
    assert by_name_lr["Head"].spacing_mm == (1.0, 1.0, 1.0)
    assert by_name_lr["Head"].configuration == "3d_fullres"
    assert by_name_lr["Lesion"].spacing_mm == (0.5, 0.5, 0.5)
    assert by_name_lr["Lesion"].force_no_background is False
    assert by_name_lr["GM_AssN"].output_subdir == "reg_GM_AssN"
    alias_plan = resolve_model_plan(lowres=True, regions="GM_vascular", nb_fold=1)
    assert [m.region_name for m in alias_plan.region_models] == ["GM_AssN"]
    assert by_name_lr["CSF"].output_subdir == "reg_CSF"
    assert by_name_lr["Head"].output_subdir == "reg_Head"
    assert by_name_lr["deep_nuclei"].output_subdir == "reg_deep_nuclei"
    assert by_name_lr["Lesion"].output_subdir == "reg_Lesion"

    cascade_sub = resolve_model_plan(
        lowres=False, regions=["CSF", "Head", "deep_nuclei", "Lesion"], nb_fold=2
    )
    assert cascade_sub.output_prefix == "siamV04"
    assert len(cascade_sub.tissue_models) == 2
    by_name_cas = {m.region_name: m for m in cascade_sub.region_models}
    assert by_name_cas["CSF"].spacing_mm == (0.5, 0.5, 0.5)
    assert by_name_cas["CSF"].output_subdir == "reg_CSF"
    assert by_name_cas["Head"].spacing_mm == (0.5, 0.5, 0.5)
    assert by_name_cas["Head"].output_subdir == "reg_Head"
    assert by_name_cas["deep_nuclei"].spacing_mm == (0.5, 0.5, 0.5)
    assert by_name_cas["deep_nuclei"].output_subdir == "reg_deep_nuclei"
    assert by_name_cas["Lesion"].rel_dir == by_name_lr["Lesion"].rel_dir
    assert by_name_cas["Lesion"].output_subdir == "reg_Lesion"
    assert by_name_cas["CSF"].selected_folds(2) == (0, 1)


@pytest.mark.host
def test_plan_rejects_unknown_region_and_both_gm_atlases_for_regrouping() -> None:
    """Reject unknown regions and selecting both GM atlases together for regrouping."""
    with pytest.raises(ContractError, match="Unknown SIAM v4 region"):
        resolve_model_plan(lowres=True, regions="NotARegion", nb_fold=1)

    with pytest.raises(ContractError, match="both GM parcellations"):
        resolve_model_plan(lowres=True, regions="all", nb_fold=1, regroup_regions=True)

    with pytest.raises(ContractError, match="both GM parcellations"):
        resolve_model_plan(
            lowres=False, regions=["GM_allen", "GM_AssN"], nb_fold=1, regroup_regions=True
        )

    # Selecting both GM atlases WITHOUT regroup_regions is valid (matching upstream).
    plan = resolve_model_plan(
        lowres=True, regions=["GM_allen", "GM_AssN"], nb_fold=1, regroup_regions=False
    )
    assert [m.region_name for m in plan.region_models] == ["GM_allen", "GM_AssN"]
    with pytest.raises(ContractError, match="requires at least one sub-region"):
        resolve_model_plan(lowres=True, regions="none", nb_fold=1, regroup_regions=True)
    all_lowres = resolve_model_plan(lowres=True, regions="all", nb_fold=1, regroup_regions=False)
    all_cascade = resolve_model_plan(lowres=False, regions="all", nb_fold=1, regroup_regions=False)
    assert {m.region_name for m in all_lowres.region_models} == {
        m.region_name for m in all_cascade.region_models
    }


@pytest.mark.host
def test_non_ras_anisotropic_geometry_crop_and_zoom_contracts() -> None:
    """PIR anisotropic canonicalization, crop/pad even-alignment, and zoom_highres_only."""
    # PIR anisotropic affine (non-RAS permutation + sign flips + anisotropic spacing).
    pir_affine = np.array(
        [
            [0.0, 0.0, 1.0, -70.0],
            [-1.3333, 0.0, 0.0, 120.0],
            [0.0, -1.3333, 0.0, 110.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    rng = np.random.default_rng(17)
    vol = rng.normal(size=(24, 22, 18)).astype(np.float32)
    stacked, geom = canonicalize_xyz([vol], pir_affine)
    assert geom.orientation == ("P", "I", "R")
    assert stacked.shape == (1, 22, 24, 18)

    # Label map round-trip back to PIR.
    labels_zyx = np.arange(22 * 24 * 18, dtype=np.int32).reshape(22, 24, 18) % 9
    restored_xyz = canonical_seg_zyx_to_original_xyz(labels_zyx, geom)
    assert restored_xyz.shape == (24, 22, 18)
    assert restored_xyz.dtype == np.uint8
    restacked, _ = canonicalize_xyz([restored_xyz], pir_affine)
    assert np.array_equal(restacked[0].astype(np.int32), labels_zyx)

    # Sub-region probability masking and 5-D round-trip back to PIR (X, Y, Z, 1, C).
    raw_logits = rng.random((3, 22, 24, 18), dtype=np.float32)
    proba_czyx = (raw_logits / raw_logits.sum(axis=0, keepdims=True)).astype(np.float32)
    prob_mask_zyx = np.zeros((22, 24, 18), dtype=bool)
    prob_mask_zyx[4:12, 5:15, 3:11] = True
    original_proba = proba_czyx.copy()
    masked_proba = mask_region_probabilities(proba_czyx, prob_mask_zyx, stage_key="CSF_P4")
    np.testing.assert_array_equal(masked_proba[:, prob_mask_zyx], original_proba[:, prob_mask_zyx])
    assert np.all(masked_proba[0, ~prob_mask_zyx] == 1.0)
    assert np.all(masked_proba[1:, ~prob_mask_zyx] == 0.0)
    with pytest.raises(ContractError, match="CSF_P4"):
        mask_region_probabilities(proba_czyx, prob_mask_zyx[:-1], stage_key="CSF_P4")

    proba_orig = canonical_proba_czyx_to_original_xyz1c(masked_proba, geom)
    assert proba_orig.shape == (24, 22, 18, 1, 3)
    assert proba_orig.dtype == np.float32
    mask_orig = canonical_seg_zyx_to_original_xyz(prob_mask_zyx.astype(np.uint8), geom) > 0
    assert np.all(proba_orig[~mask_orig, 0, 0] == 1.0)
    assert np.all(proba_orig[~mask_orig, 0, 1:] == 0.0)
    np.testing.assert_allclose(proba_orig.sum(axis=-1), 1.0, atol=1e-6)

    # Region crop with odd extents -> EnsureShapeMultiple(2) pads +1 on LOW side + 4 on both sides.
    mask = np.zeros((24, 22, 18), dtype=bool)
    mask[5:12, 4:10, 3:10] = True  # extents (7, 6, 7) -> odd, even, odd
    crop_img, crop_mask, crop_aff = crop_region_xyz(vol, mask, pir_affine)
    assert crop_img.shape == (16, 14, 16)
    assert crop_mask.shape == (16, 14, 16)
    placed = place_label_on_target_grid(
        crop_mask.astype(np.int16) * 7, crop_aff, (24, 22, 18), pir_affine
    )
    assert np.array_equal(placed == 7, mask)

    # Border plane must survive tiny sub-voxel negative index drift (-0.0002 -> voxel 0).
    edge_src = np.ones((4, 3, 3), dtype=np.int16)
    edge_src_aff = np.diag([0.88, 1.0, 1.0, 1.0])
    edge_dst_aff = np.diag([0.5, 1.0, 1.0, 1.0])
    edge_dst_aff[0, 3] = -0.0002
    edge_placed = place_label_on_target_grid(edge_src, edge_src_aff, (4, 3, 3), edge_dst_aff)
    assert np.all(edge_placed[0] == 1)
    outside_dst_aff = np.diag([0.5, 1.0, 1.0, 1.0])
    outside_dst_aff[0, 3] = -0.6
    outside_placed = place_label_on_target_grid(edge_src, edge_src_aff, (4, 3, 3), outside_dst_aff)
    assert np.all(outside_placed[0] == 0)

    # Zoom validation and zoom_highres_only selectivity.
    with pytest.raises(ContractError, match="zoom_highres_only"):
        validate_zoom(
            1.15,
            zoom_highres_only=True,
            lowres=True,
            native_spacing_zyx=(1.0, 1.0, 1.0),
            final_tissue_spacing_zyx=(1.0, 1.0, 1.0),
        )
    with pytest.raises(ContractError, match="not isotropic"):
        validate_zoom(
            -1.0,
            zoom_highres_only=False,
            lowres=True,
            native_spacing_zyx=(1.0, 1.33, 1.33),
            final_tissue_spacing_zyx=(1.0, 1.0, 1.0),
        )
    # In cascade mode with zoom_highres_only=True, 1 mm stage sees native spacing; 0.5 mm zooms.
    sp_1mm = effective_stage_spacing(
        (0.9, 0.9, 0.9),
        model_spacing_zyx=(1.0, 1.0, 1.0),
        final_tissue_spacing_zyx=(0.5, 0.5, 0.5),
        zoom=1.2,
        zoom_highres_only=True,
    )
    sp_05mm = effective_stage_spacing(
        (0.9, 0.9, 0.9),
        model_spacing_zyx=(0.5, 0.5, 0.5),
        final_tissue_spacing_zyx=(0.5, 0.5, 0.5),
        zoom=1.2,
        zoom_highres_only=True,
    )
    assert sp_1mm == pytest.approx((0.9, 0.9, 0.9))
    assert sp_05mm == pytest.approx((1.08, 1.08, 1.08))


@pytest.mark.host
def test_saved_volumes_use_the_same_file_mode_as_other_outputs(tmp_path: Path) -> None:
    saved, ordinary = tmp_path / "labels.nii.gz", tmp_path / "receipt.json"
    previous = os.umask(0o027)
    try:
        ordinary.touch()
        save_nifti_array(np.ones((3, 4, 5), dtype=np.uint8), np.eye(4), saved)
    finally:
        os.umask(previous)
    assert saved.stat().st_mode == ordinary.stat().st_mode


@pytest.mark.host
def test_regroup_tables_fallback_ids_and_requested_only_merging(tmp_path: Path) -> None:
    """Verify Allen (+6 shift) vs AssN tables, skipped-region fallback, and requested-only merge."""
    assn = load_label_table(ALL_LAB_TABLE_ASSN)
    allen = load_label_table(ALL_LAB_TABLE_ALLEN)
    assert assn.tissue_to_first_label["Thal"] == 239
    assert allen.tissue_to_first_label["Thal"] == 245
    assert assn.tissue_to_first_label["deep_nuclei"] == 273
    assert allen.tissue_to_first_label["deep_nuclei"] == 279
    assert assn.tissue_to_first_label["Skull"] == 329
    assert allen.tissue_to_first_label["Skull"] == 335

    affine = np.eye(4, dtype=np.float64)
    tissue = np.zeros((10, 10, 10), dtype=np.uint8)
    tissue[1:3, 1:3, 1:3] = 1  # GM
    tissue[3:5, 1:3, 1:3] = 2  # Thal (will be skipped -> fallback 245 in Allen, 239 in AssN)
    tissue[5:7, 1:3, 1:3] = 6  # CSF (predicted in extra dir on disk, NOT requested)
    tissue_path = tmp_path / "siamV04_res1mm_case.nii.gz"
    save_nifti_array(tissue, affine, tissue_path)
    tissue_ds = tmp_path / "dataset.json"
    tissue_ds.write_text(
        json.dumps(
            {
                "labels": {
                    "background": 0, "GM": 1, "Thal": 2, "deep_nuclei": 3,
                    "WM": 4, "Cereb": 5, "CSF": 6, "Skull": 7, "Head": 8,
                }
            }
        ),
        encoding="utf-8",
    )

    # Create a GM_allen prediction using one real Allen cortical label name.
    gm_label_name = allen.label_to_name[39]
    gm_dir = tmp_path / "reg_GM_Allen"
    gm_dir.mkdir()
    gm_seg = np.zeros((10, 10, 10), dtype=np.uint8)
    gm_seg[1:3, 1:3, 1:3] = 1
    gm_path = gm_dir / "siamV04_res1mm_case.nii.gz"
    save_nifti_array(gm_seg, affine, gm_path)
    gm_ds = gm_dir / "dataset.json"
    gm_ds.write_text(json.dumps({"labels": {"background": 0, gm_label_name: 1}}), encoding="utf-8")

    # Create a Lesion prediction on disk and pass it in region_outputs: Lesion stays excluded.
    lesion_dir = tmp_path / "reg_Lesion"
    lesion_dir.mkdir()
    lesion_seg = np.zeros((10, 10, 10), dtype=np.uint8)
    lesion_seg[3:5, 1:3, 1:3] = 1
    lesion_path = lesion_dir / "siamV04_res1mm_case.nii.gz"
    save_nifti_array(lesion_seg, affine, lesion_path)
    lesion_ds = lesion_dir / "dataset.json"
    lesion_ds.write_text(json.dumps({"labels": {"background": 0, "lesion": 1}}), encoding="utf-8")

    # Create an unrequested CSF prediction on disk to prove it is NOT merged when not requested.
    csf_dir = tmp_path / "reg_CSF"
    csf_dir.mkdir()
    csf_seg = np.zeros((10, 10, 10), dtype=np.uint8)
    csf_seg[5:7, 1:3, 1:3] = 1
    csf_path = csf_dir / "siamV04_res1mm_case.nii.gz"
    save_nifti_array(csf_seg, affine, csf_path)
    csf_ds = csf_dir / "dataset.json"
    csf_label_name = allen.label_to_name[2]
    csf_ds.write_text(
        json.dumps({"labels": {"background": 0, csf_label_name: 1}}), encoding="utf-8"
    )

    plan = resolve_model_plan(
        lowres=True, regions=["GM_allen", "Thal", "Lesion"], nb_fold=1, regroup_regions=True
    )
    gm_spec = next(m for m in plan.region_models if m.region_name == "GM_allen")
    lesion_spec = next(m for m in plan.region_models if m.region_name == "Lesion")
    # Pass GM_allen and Lesion in region_outputs (simulating Thal skipped as tiny).
    res = regroup_case(
        tissue_seg_path=tissue_path,
        tissue_dataset_json=tissue_ds,
        region_outputs={
            gm_spec.key: (gm_spec, gm_path, gm_ds),
            lesion_spec.key: (lesion_spec, lesion_path, lesion_ds),
        },
        requested_regions=plan.region_models,
        output_dir=tmp_path,
        output_basename="siamV04_res1mm_case.nii.gz",
        overwrite=True,
    )
    assert res.table_name == ALL_LAB_TABLE_ALLEN
    assert res.merged_path.name == "All_lab_Allen_siamV04_res1mm_case.nii.gz"
    assert res.lobe_path is not None
    assert res.lobe_path.name == "Lobes_GMAllen_siamV04_res1mm_case.nii.gz"
    merged, _ = load_label_nifti_xyz(res.merged_path)
    assert int(merged[1, 1, 1]) == 39  # GM_allen remapped
    # Skipped Thal -> Allen tissue fallback ID 245 (Lesion stays excluded).
    assert int(merged[3, 1, 1]) == 245
    # Unrequested CSF stays at CSF tissue fallback ID 1 (not 2).
    assert int(merged[5, 1, 1]) == 1


def _stub_binary_bundle(
    folder: Path, *, dataset_name: str = "Dataset782_Ano4DS_vAllen_nolesP2"
) -> ModelBundle:
    data_resampling = {"is_seg": False, "order": 3, "order_z": 0, "force_separate_z": None}
    plans = PlansContract.from_payload(
        {
            "dataset_name": dataset_name,
            "plans_name": "nnUNetPlans",
            "image_reader_writer": "SimpleITKIO",
            "transpose_forward": [0, 1, 2],
            "transpose_backward": [0, 1, 2],
            "configurations": {
                "3d_lowres": {
                    "data_identifier": "nnUNetPlans_3d_lowres",
                    "batch_size": 1,
                    "batch_dice": False,
                    "patch_size": [4, 4, 4],
                    "spacing": [1.0, 1.0, 1.0],
                    "normalization_schemes": ["ZScoreNormalization"],
                    "use_mask_for_norm": [False],
                    "resampling_fn_data": "resample_data_or_seg_to_shape",
                    "resampling_fn_data_kwargs": data_resampling,
                    "resampling_fn_seg": "resample_data_or_seg_to_shape",
                    "resampling_fn_seg_kwargs": {**data_resampling, "is_seg": True, "order": 1},
                    "resampling_fn_probabilities": "resample_data_or_seg_to_shape",
                    "resampling_fn_probabilities_kwargs": {**data_resampling, "order": 1},
                }
            },
        },
        configuration="3d_lowres",
    )
    dataset_json: dict[str, object] = {"labels": {"background": 0, "CSF": 1}}
    return ModelBundle(
        folder=folder,
        plans=plans,
        dataset_json=dataset_json,
        semantics=parse_dataset_label_semantics(dataset_json),
        models=(),
        folds=(0,),
        checkpoints=(),
        mirroring_axes=(),
        file_ending=".nii.gz",
        image_channels=1,
        input_channels=1,
        image_reader_writer="SimpleITKIO",
    )


@pytest.mark.host
def test_write_highres_from_logits_skips_when_tissue_highres_missing(tmp_path: Path) -> None:
    """Skip unmasked sub-region high-res output when the tissue high-res mask does not exist."""
    bundle = _stub_binary_bundle(tmp_path, dataset_name="Dataset7826_reg_CSF_vascular_P4")
    _, geom = canonicalize_xyz([np.zeros((4, 4, 4), dtype=np.float32)], np.eye(4, dtype=np.float64))
    logits = np.zeros((2, 4, 4, 4), dtype=np.float32)
    logits[1] = 1.0
    properties: dict[str, object] = {
        "shape_after_cropping_and_before_resampling": (4, 4, 4),
        "shape_before_cropping": (4, 4, 4),
        "bbox_used_for_cropping": ((0, 4), (0, 4), (0, 4)),
    }
    out_path = tmp_path / "r1_siamV04_res1mm_case.nii.gz"
    wrote = write_highres_from_logits(
        logits,
        properties,
        bundle,
        geom,
        out_path,
        (tmp_path / "missing_r1_tissue.nii.gz", (6,)),
    )
    assert wrote is False
    assert not out_path.exists()


def _stub_download(filename: str, *, revision: str, local_dir: str | Path) -> str:
    """Write a stub file and the commit record ``hf_hub_download`` keeps beside it."""
    dest = Path(local_dir) / filename
    record = Path(local_dir) / ".cache/huggingface/download" / f"{filename}.metadata"
    for path, text in ((dest, "stub"), (record, f"{revision}\netag\n0\n")):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return str(dest)


@pytest.mark.host
def test_selective_downloads_and_offline_rerun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Download only requested plan files at pinned revision, then reuse cleanly offline."""
    monkeypatch.setenv("MEDMLX_ASSET_CACHE", str(tmp_path))
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)

    downloaded: list[tuple[str, str, str]] = []

    class _FakeHub(ModuleType):
        def hf_hub_download(
            self, repo_id: str, filename: str, *, revision: str, local_dir: str | Path
        ) -> str:
            downloaded.append((repo_id, filename, revision))
            return _stub_download(filename, revision=revision, local_dir=local_dir)

    monkeypatch.setitem(sys.modules, "huggingface_hub", _FakeHub("huggingface_hub"))

    plan_1fold = resolve_model_plan(lowres=True, regions="none", nb_fold=1)
    root, rev = ensure_plan_weights(plan_1fold)
    assert rev == HF_REVISION
    assert all(repo == HF_REPO and r == HF_REVISION for repo, _, r in downloaded)
    assert len(downloaded) == 4  # config.json, dataset.json, plans.json, fold_0 checkpoint

    # Offline rerun of the same plan must succeed with zero Hub calls.
    downloaded.clear()
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    root2, rev2 = ensure_plan_weights(plan_1fold)
    assert root2 == root and rev2 == HF_REVISION
    assert downloaded == []

    # Offline request for an uncached region must raise AssetNotReadyError.
    plan_allen = resolve_model_plan(lowres=True, regions="GM_allen", nb_fold=1)
    with pytest.raises(AssetNotReadyError, match="HF_HUB_OFFLINE"):
        ensure_plan_weights(plan_allen)


@pytest.mark.host
def test_stale_checkpoint_returned_by_hub_is_not_a_successful_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed Hub metadata request may silently return the existing local file."""
    from huggingface_hub import constants

    monkeypatch.setenv("MEDMLX_ASSET_CACHE", str(tmp_path))
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    # Simulate an unreachable server at the Hub client boundary, after SIAM's preflight.
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    root = default_cache_root()
    plan = resolve_model_plan(lowres=True, regions="none", nb_fold=1)
    for name in plan.required_repo_files():
        revision = "0" * 40 if name.endswith(".safetensors") else HF_REVISION
        _stub_download(name, revision=revision, local_dir=root)
    (root / ".medmlx-revision").write_text(HF_REVISION)
    with pytest.raises(AssetNotReadyError, match=r"checkpoint_final\.safetensors"):
        ensure_plan_weights(plan)


@pytest.mark.host
def test_retry_replaces_a_checkpoint_that_a_crash_emptied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The Hub client keeps any file recorded at the requested commit, even an empty one."""

    class _Hub(ModuleType):
        def hf_hub_download(
            self, repo_id: str, filename: str, *, revision: str, local_dir: str | Path
        ) -> str:
            del repo_id
            path = Path(local_dir) / filename
            if path.is_file():
                return str(path)
            return _stub_download(filename, revision=revision, local_dir=local_dir)

    monkeypatch.setitem(sys.modules, "huggingface_hub", _Hub("huggingface_hub"))
    monkeypatch.setenv("MEDMLX_ASSET_CACHE", str(tmp_path))
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    plan = resolve_model_plan(lowres=True, regions="none", nb_fold=1)
    root, _ = ensure_plan_weights(plan)
    checkpoint = root / TISSUE_LOWRES.rel_dir / "fold_0/checkpoint_final.safetensors"
    checkpoint.write_bytes(b"")
    ensure_plan_weights(plan)
    assert checkpoint.stat().st_size


@pytest.mark.host
@pytest.mark.parametrize("interrupted", [False, True])
def test_download_under_a_group_writable_umask_stays_usable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interrupted: bool,
) -> None:
    failures = ["connection lost"] if interrupted else []

    class _Hub(ModuleType):
        def hf_hub_download(
            self, repo_id: str, filename: str, *, revision: str, local_dir: str | Path
        ) -> str:
            del repo_id
            if failures and filename.endswith(".safetensors"):
                raise OSError(failures.pop())
            return _stub_download(filename, revision=revision, local_dir=local_dir)

    monkeypatch.setitem(sys.modules, "huggingface_hub", _Hub("huggingface_hub"))
    monkeypatch.setenv("MEDMLX_ASSET_CACHE", str(tmp_path))
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    plan = resolve_model_plan(lowres=True, regions="none", nb_fold=1)
    previous = os.umask(0o002)
    try:
        if interrupted:
            with pytest.raises(AssetNotReadyError, match="connection lost"):
                ensure_plan_weights(plan)
        root, _ = ensure_plan_weights(plan)
    finally:
        os.umask(previous)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert ensure_plan_weights(plan) == (root, HF_REVISION)


@pytest.mark.host
def test_concurrent_first_runs_download_each_file_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    downloaded: list[str] = []
    both_started = threading.Barrier(2, timeout=10)

    class _Hub(ModuleType):
        def hf_hub_download(
            self, repo_id: str, filename: str, *, revision: str, local_dir: str | Path
        ) -> str:
            del repo_id
            downloaded.append(filename)
            time.sleep(0.1)  # Let the other run find the same files missing.
            return _stub_download(filename, revision=revision, local_dir=local_dir)

    monkeypatch.setitem(sys.modules, "huggingface_hub", _Hub("huggingface_hub"))
    monkeypatch.setenv("MEDMLX_ASSET_CACHE", str(tmp_path))
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    plan = resolve_model_plan(lowres=True, regions="none", nb_fold=1)

    def first_run(_index: int) -> tuple[Path, str | None]:
        both_started.wait()
        return ensure_plan_weights(plan)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(first_run, range(2)))
    assert results == [(default_cache_root(), HF_REVISION)] * 2
    assert sorted(downloaded) == sorted(plan.required_repo_files())


@pytest.mark.host
def test_siam_empty_checkpoint_is_missing_for_local_and_managed_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MEDMLX_ASSET_CACHE", str(tmp_path))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    root = default_cache_root()
    plan = resolve_model_plan(lowres=True, regions="none", nb_fold=1)
    for name in plan.required_repo_files():
        _stub_download(name, revision=HF_REVISION, local_dir=root)
    checkpoint = f"{TISSUE_LOWRES.rel_dir}/fold_0/checkpoint_final.safetensors"
    (root / checkpoint).write_bytes(b"")
    for path in (None, root):
        arguments = {"lowres": True, "regions": "none", "nb_fold": 1, "weights_path": path}
        assert siam_v4.missing_cached_files(arguments=arguments) == (checkpoint,)
        with pytest.raises(AssetNotReadyError, match=r"checkpoint_final\.safetensors"):
            ensure_plan_weights(plan, weights_path=path)


@pytest.mark.host
def test_slicer_scene_writes_valid_mrml_ctbl_groups_and_open_script(tmp_path: Path) -> None:
    """Export valid MRML scenes, dereferenced scene images, stale-scene cleanup, and scripts."""
    affine = np.eye(4, dtype=np.float64)
    vol = np.zeros((6, 6, 6), dtype=np.float32)
    blob_dir = tmp_path / "blobs"
    blob_dir.mkdir()
    tmp_nii = blob_dir / "tmp.nii.gz"
    blob_path = blob_dir / "extless_blob"
    save_nifti_array(vol, affine, tmp_nii)
    tmp_nii.rename(blob_path)
    image_path = tmp_path / "case.nii.gz"
    image_path.symlink_to(blob_path)

    out_dir = tmp_path / "out_allen"
    out_dir.mkdir()
    tissue_path = out_dir / "siamV04_res1mm_case.nii.gz"
    tissue = np.zeros((6, 6, 6), dtype=np.uint8)
    tissue[1:3, 1:3, 1:3] = 1
    tissue[3:5, 1:3, 1:3] = 6
    save_nifti_array(tissue, affine, tissue_path)
    (out_dir / "dataset.json").write_text(
        json.dumps({"labels": {"background": 0, "GM": 1, "CSF": 6}}),
        encoding="utf-8",
    )

    allen = load_label_table(ALL_LAB_TABLE_ALLEN)
    gm_dir = out_dir / "reg_GM_Allen"
    gm_dir.mkdir()
    gm_seg_path = gm_dir / "siamV04_res1mm_case.nii.gz"
    gm_seg = np.zeros((6, 6, 6), dtype=np.uint8)
    gm_seg[1:3, 1:3, 1:3] = 1
    save_nifti_array(gm_seg, affine, gm_seg_path)
    (gm_dir / "dataset.json").write_text(
        json.dumps({"labels": {"background": 0, allen.label_to_name[39]: 1}}),
        encoding="utf-8",
    )

    csf_dir = out_dir / "reg_CSF"
    csf_dir.mkdir()
    csf_seg_path = csf_dir / "siamV04_res1mm_case.nii.gz"
    csf_seg = np.zeros((6, 6, 6), dtype=np.uint8)
    csf_seg[3:5, 1:3, 1:3] = 1
    save_nifti_array(csf_seg, affine, csf_seg_path)
    (csf_dir / "dataset.json").write_text(
        json.dumps({"labels": {"background": 0, allen.label_to_name[1]: 1}}),
        encoding="utf-8",
    )

    merged_path = out_dir / "All_lab_Allen_siamV04_res1mm_case.nii.gz"
    lobe_path = out_dir / "Lobes_GMAllen_siamV04_res1mm_case.nii.gz"
    save_nifti_array(gm_seg, affine, merged_path)
    save_nifti_array(gm_seg, affine, lobe_path)

    tissue_dataset = out_dir / "dataset.json"
    region_datasets = {path: path / "dataset.json" for path in (gm_dir, csf_dir)}
    scene_res = write_slicer_scenes(
        tissue_dataset_json=tissue_dataset,
        region_dataset_jsons=region_datasets,
        image_path=image_path,
        tissue_seg_path=tissue_path,
        output_dir=out_dir,
        region_files=[gm_seg_path, csf_seg_path],
        regroup_merged_path=merged_path,
        regroup_lobe_path=lobe_path,
        regroup_table_name=ALL_LAB_TABLE_ALLEN,
        overwrite=False,
    )
    # Scenes copy the volume into slicer_scene/ with its .nii.gz name and survive temp removal.
    image_path.unlink()
    blob_path.unlink()
    copied_img = scene_res.scene_dir / "case.nii.gz"
    assert copied_img.is_file() and not copied_img.is_symlink()

    assert scene_res.regrouped_scene_path is not None
    assert scene_res.regrouped_scene_path.name == "siamV04_res1mm_case.mrml"
    assert scene_res.all_region_scene_path.name == "siamV04_res1mm_case_all_region.mrml"
    for expected_name in (
        "All_lab_Allen_remaps_colormap1.ctbl",
        "vascular_Lobes_colormap1.ctbl",
        "tissue.ctbl",
        "reg_GM_Allen.ctbl",
        "reg_CSF.ctbl",
        "segment_groups.json",
        "open_scene.py",
    ):
        assert (scene_res.scene_dir / expected_name).is_file()

    compile(scene_res.open_script_path.read_text(encoding="utf-8"), "open_scene.py", "exec")
    groups = json.loads(scene_res.groups_path.read_text(encoding="utf-8"))
    assert "superior_frontal_gyrus" in groups

    for mrml_path in (scene_res.regrouped_scene_path, scene_res.all_region_scene_path):
        root = ET.fromstring(mrml_path.read_text(encoding="utf-8"))
        assert root.tag == "MRML"
        rel_files = [
            el.attrib["fileName"] for el in root.iter() if "fileName" in el.attrib
        ]
        assert "case.nii.gz" in rel_files
        assert all("extless_blob" not in f for f in rel_files)
        for rel_file in rel_files:
            assert (scene_res.scene_dir / rel_file).is_file()

    regrouped_root = ET.fromstring(scene_res.regrouped_scene_path.read_text(encoding="utf-8"))
    label_names = {e.attrib.get("name") for e in regrouped_root.findall("LabelMapVolume")}
    assert {"All_lab", "Lobes_GMAllen"} <= label_names
    seg_names = {e.attrib.get("name") for e in regrouped_root.findall("Segmentation")}
    assert "All_lab_seg" in seg_names

    all_reg_root = ET.fromstring(scene_res.all_region_scene_path.read_text(encoding="utf-8"))
    folder_names = {e.attrib.get("name") for e in all_reg_root.findall("FolderDisplay")}
    assert {"Regions", "GM", "CSF"} <= folder_names
    folder_ids = {e.attrib.get("id") for e in all_reg_root.findall("FolderDisplay")}
    sh_folder_refs = {
        e.attrib.get("dataNode")
        for e in all_reg_root.findall(".//SubjectHierarchyItem[@type='Folder']")
        if e.attrib.get("dataNode")
    }
    assert folder_ids == sh_folder_refs

    with pytest.raises(ContractError, match="already exist"):
        write_slicer_scenes(
            tissue_dataset_json=tissue_dataset,
            region_dataset_jsons=region_datasets,
            image_path=copied_img,
            tissue_seg_path=tissue_path,
            output_dir=out_dir,
            region_files=[gm_seg_path, csf_seg_path],
            regroup_merged_path=merged_path,
            overwrite=False,
        )

    # Rerunning with overwrite=True and no regroup/regions removes stale <name>.mrml and old regs.
    rerun_res = write_slicer_scenes(
        tissue_dataset_json=tissue_dataset,
        region_dataset_jsons=region_datasets,
        image_path=copied_img,
        tissue_seg_path=tissue_path,
        output_dir=out_dir,
        region_files=[],
        regroup_merged_path=None,
        overwrite=True,
    )
    assert rerun_res.regrouped_scene_path is None
    assert not (out_dir / "slicer_scene" / "siamV04_res1mm_case.mrml").exists()
    rerun_root = ET.fromstring(rerun_res.all_region_scene_path.read_text(encoding="utf-8"))
    assert {e.attrib.get("name") for e in rerun_root.findall("Segmentation")} == {"tissue"}

    # Non-regrouped run with both GM atlases present must write _all_region.mrml without error.
    dual_dir = tmp_path / "out_dual"
    dual_dir.mkdir()
    dual_tissue = dual_dir / "siamV04_res1mm_case.nii.gz"
    save_nifti_array(tissue, affine, dual_tissue)
    assn = load_label_table(ALL_LAB_TABLE_ASSN)
    dual_files: list[Path] = []
    for rname, lab_name in (
        ("reg_GM_Allen", allen.label_to_name[39]),
        ("reg_GM_AssN", assn.label_to_name[39]),
    ):
        rdir = dual_dir / rname
        rdir.mkdir()
        rfile = rdir / "siamV04_res1mm_case.nii.gz"
        save_nifti_array(gm_seg, affine, rfile)
        (rdir / "dataset.json").write_text(
            json.dumps({"labels": {"background": 0, lab_name: 1}}),
            encoding="utf-8",
        )
        dual_files.append(rfile)
    dual_res = write_slicer_scenes(
        tissue_dataset_json=dual_dir / "dataset.json",
        region_dataset_jsons={path.parent: path.parent / "dataset.json" for path in dual_files},
        image_path=copied_img,
        tissue_seg_path=dual_tissue,
        output_dir=dual_dir,
        region_files=dual_files,
        overwrite=False,
    )
    assert dual_res.regrouped_scene_path is None
    dual_root = ET.fromstring(dual_res.all_region_scene_path.read_text(encoding="utf-8"))
    dual_segs = {e.attrib.get("name") for e in dual_root.findall("Segmentation")}
    assert {"tissue", "reg_GM_Allen", "reg_GM_AssN"} <= dual_segs


@pytest.mark.host
def test_siam_v4_receipts_cache_hits_and_stale_optional_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Receipts enforce contract version and local weights signatures, and overwrite prunes."""
    affine = np.eye(4, dtype=np.float64)
    vol = np.zeros((4, 4, 4), dtype=np.float32)
    img_path = tmp_path / "case.nii.gz"
    save_nifti_array(vol, affine, img_path)

    weights_a = tmp_path / "weights_a"
    weights_b = tmp_path / "weights_b"
    for root, ckpt_bytes in ((weights_a, b"ckpt-a"), (weights_b, b"ckpt-b-diff")):
        model_dir = root / TISSUE_LOWRES.rel_dir
        fold0 = model_dir / "fold_0"
        fold0.mkdir(parents=True)
        (model_dir / "plans.json").write_text('{"plans_name": "nnUNetPlans"}', encoding="utf-8")
        (model_dir / "dataset.json").write_text(
            '{"labels": {"background": 0, "CSF": 1}}', encoding="utf-8"
        )
        (fold0 / "checkpoint_final.safetensors").write_bytes(ckpt_bytes)

    bundle_a = _stub_binary_bundle(weights_a / TISSUE_LOWRES.rel_dir)
    bundle_b = _stub_binary_bundle(weights_b / TISSUE_LOWRES.rel_dir)
    stub_mx = SimpleNamespace(
        float16="f16",
        reset_peak_memory=lambda: None,
        get_peak_memory=lambda: 1024,
        clear_cache=lambda: None,
    )
    def _predict_logits(_arr: object) -> object:
        return np.ones((2, 4, 4, 4), dtype=np.float32)

    stub_predictor = SimpleNamespace(
        models=[None],
        predict_logits_from_preprocessed_data=_predict_logits,
    )

    load_calls: list[Path] = []

    def fake_load_stage(
        weights_root: Path, *_args: object, **_kwargs: object
    ) -> tuple[object, object]:
        load_calls.append(weights_root)
        return (bundle_a if weights_root == weights_a else bundle_b), stub_predictor

    def fake_preprocess(data: object, props: object, *_args: object, **_kwargs: object) -> object:
        raw_props = dict(cast(dict[str, object], props)) if isinstance(props, dict) else {}
        return SimpleNamespace(
            data=np.asarray(data, dtype=np.float32),
            properties={
                **raw_props,
                "shape_after_cropping_and_before_resampling": (4, 4, 4),
                "shape_before_cropping": (4, 4, 4),
                "bbox_used_for_cropping": ((0, 4), (0, 4), (0, 4)),
            },
            previous_stage=None,
        )

    def fake_infer(*_args: object, **_kwargs: object) -> tuple[object, float]:
        return np.ones((1, 4, 4, 4), dtype=np.float32), 0.0

    def fake_restore(
        *_args: object, return_probabilities: bool = False, **_kwargs: object
    ) -> object:
        seg = np.zeros((4, 4, 4), dtype=np.uint16)
        proba = np.full((2, 4, 4, 4), 0.5, dtype=np.float32) if return_probabilities else None
        return RestoredPrediction(segmentation=seg, probabilities=proba)

    monkeypatch.setattr("nnunet_mlx.siam_v4.engine.import_mlx", lambda: (stub_mx, None))
    monkeypatch.setattr("nnunet_mlx.siam_v4.engine.load_stage", fake_load_stage)
    monkeypatch.setattr("nnunet_mlx.siam_v4.engine.preprocess_raw_case", fake_preprocess)
    monkeypatch.setattr("nnunet_mlx.siam_v4.engine.infer_prediction", fake_infer)
    monkeypatch.setattr("nnunet_mlx.siam_v4.engine.restore_inference", fake_restore)
    monkeypatch.setattr("nnunet_mlx.siam_v4.engine.restore_prediction", fake_restore)

    out_dir = tmp_path / "run_out"
    plan = resolve_model_plan(lowres=True, regions="none", nb_fold=1)
    events: list[str] = []
    stub_mx.reset_peak_memory = lambda: events.append("reset")
    with siam_v4.observe_memory_resets(lambda: events.append("observe")):
        first = run_pipeline(
            image_path=img_path,
            output_dir=out_dir,
            weights_root=weights_a,
            weights_revision=None,
            plan=plan,
            save_probabilities=True,
            save_highres=True,
        )
    assert events == ["observe", "reset"]
    assert first.peak_memory_bytes == 1024
    assert len(load_calls) == 1
    assert first.probabilities_path is not None and first.probabilities_path.is_file()
    assert first.highres_path is not None and first.highres_path.is_file()

    # Continue with matching local weights hits cache without reloading weights.
    cached = run_pipeline(
        image_path=img_path,
        output_dir=out_dir,
        weights_root=weights_a,
        weights_revision=None,
        plan=plan,
        save_probabilities=True,
        save_highres=True,
        continue_existing=True,
    )
    assert len(load_calls) == 1
    assert cached.stages[0].cached is True
    assert cached.probabilities_path == first.probabilities_path
    assert cached.highres_path == first.highres_path

    # Switching local weights folder must miss cache despite identical revision (None).
    switched = run_pipeline(
        image_path=img_path,
        output_dir=out_dir,
        weights_root=weights_b,
        weights_revision=None,
        plan=plan,
        save_probabilities=True,
        save_highres=True,
        continue_existing=True,
    )
    assert len(load_calls) == 2
    assert switched.stages[0].cached is False
    assert events == ["observe", "reset", "reset"]

    # Stale contract_version in receipt must miss cache.
    receipt_path = completion_receipt_path(out_dir / "siamV04_res1mm_case")
    payload = json.loads(receipt_path.read_text(encoding="utf-8"))
    payload["contract_version"] = -1
    receipt_path.write_text(json.dumps(payload), encoding="utf-8")
    bumped = run_pipeline(
        image_path=img_path,
        output_dir=out_dir,
        weights_root=weights_b,
        weights_revision=None,
        plan=plan,
        save_probabilities=True,
        save_highres=True,
        continue_existing=True,
    )
    assert len(load_calls) == 3
    assert bumped.stages[0].cached is False

    # Overwriting without save_probabilities / save_highres deletes old optional outputs.
    pruned = run_pipeline(
        image_path=img_path,
        output_dir=out_dir,
        weights_root=weights_b,
        weights_revision=None,
        plan=plan,
        save_probabilities=False,
        save_highres=False,
        overwrite=True,
    )
    assert pruned.probabilities_path is None and not first.probabilities_path.exists()
    assert pruned.highres_path is None and not first.highres_path.exists()


@pytest.mark.host
def test_siam_v4_input_asset_errors_and_model_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validate corrupt NIfTI/weight error types, early zoom errors, and SiamV4Model lifecycle."""
    corrupt_nii = tmp_path / "corrupt.nii.gz"
    corrupt_nii.write_bytes(b"not-a-gzip-nifti")
    with pytest.raises(InvalidInputError, match="Cannot read NIfTI"):
        load_nifti_xyz(corrupt_nii)

    bad_weights = tmp_path / "bad_weights"
    bad_weights.mkdir()
    with pytest.raises(AssetNotReadyError, match="Failed to load SIAM v4 stage"):
        load_stage(bad_weights, TISSUE_LOWRES, (0,))

    def fail_weights(*_args: object, **_kwargs: object) -> tuple[Path, str | None]:
        raise AssertionError("resolved weights before rejecting invalid case options")

    monkeypatch.setattr("nnunet_mlx.siam_v4.weights.ensure_plan_weights", fail_weights)
    valid_nii = tmp_path / "valid.nii.gz"
    save_nifti_array(np.ones((3, 4, 5), dtype=np.float32), np.eye(4), valid_nii)
    with pytest.raises(InvalidInputError):
        siam_v4.run(image_path=corrupt_nii, output_dir=tmp_path / "bad")
    existing = tmp_path / "first_stage_pred"
    existing.mkdir()
    cascade = resolve_model_plan(lowres=False, regions="none", nb_fold=0)
    mask = existing / f"Pre_{cascade.output_prefix}valid.nii.gz"
    mask.write_bytes(b"keep")
    with pytest.raises(InvalidInputError, match="exist"):
        siam_v4.run(image_path=valid_nii, output_dir=tmp_path)
    assert mask.read_bytes() == b"keep"
    with pytest.raises(InvalidInputError, match="zoom"):
        siam_v4.run(image_path=valid_nii, output_dir=tmp_path / "z1", zoom=-2.0)
    with pytest.raises(InvalidInputError, match="zoom_highres_only"):
        siam_v4.run(
            image_path=valid_nii,
            output_dir=tmp_path / "z2",
            lowres=True,
            zoom=1.1,
            zoom_highres_only=True,
        )

    # SiamV4Model lifecycle: failure recovery, regroup override, idempotent close, and closed guard.
    plan = resolve_model_plan(lowres=True, regions="CSF", nb_fold=1)
    model = siam_v4.SiamV4Model(
        plan=plan,
        weights_root=tmp_path,
        weights_revision=None,
        precision="fast-fp32",
        regroup_regions=False,
        backend="metal",
        resident_stages={},
    )
    out_ok = tmp_path / "lifecycle_ok"
    mask_path = out_ok / "siamV04_res1mm_valid.nii.gz"
    calls: list[bool] = []

    def fake_run_pipeline(*_args: object, regroup_regions: bool, **_kwargs: object) -> object:
        calls.append(regroup_regions)
        if len(calls) == 1:
            raise ContractError("transient inference failure")
        return SimpleNamespace(
            tissue_path=mask_path,
            first_stage_path=None,
            probabilities_path=None,
            highres_path=None,
            region_paths={},
            region_probabilities_paths={},
            region_highres_paths={},
            skipped_small_regions=(),
            regroup=None,
            slicer_scene=None,
            stages=(),
            total_wall_s=0.1,
            peak_memory_bytes=0,
        )

    monkeypatch.setattr("nnunet_mlx.siam_v4.engine.run_pipeline", fake_run_pipeline)
    with pytest.raises(ModelExecutionError, match="transient inference failure"):
        model.run(image_path=valid_nii, output_dir=out_ok)

    res = model.run(image_path=valid_nii, output_dir=out_ok, regroup_regions=True)
    assert calls == [False, True]
    assert res["outputs"]["mask"] == mask_path.resolve().as_posix()

    model.close()
    model.close()
    with pytest.raises(RuntimeError, match="SIAM v4 model is closed"):
        model.run(image_path=valid_nii, output_dir=out_ok)


@pytest.mark.host
def test_load_model_validates_options_before_weights_and_exposes_cohort_signature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validate cohort options early and keep SiamV4Model signatures resolvable for MedMLX."""
    assert siam_v4.MODEL.get("cohort") == "nnunet_mlx.named_models.siam_v4:load_model"

    def fail_weights(*_args: object, **_kwargs: object) -> tuple[Path, str | None]:
        raise AssertionError("resolved weights before validating cohort options")

    monkeypatch.setattr("nnunet_mlx.siam_v4.weights.ensure_plan_weights", fail_weights)

    bad_calls: tuple[Callable[[], object], ...] = (
        lambda: cast(Callable[..., object], siam_v4.load_model)(precision="bf16"),
        lambda: siam_v4.load_model(regions="NotARegion"),
        lambda: siam_v4.load_model(nb_fold=-1),
        lambda: siam_v4.load_model(regions="all", regroup_regions=True),
    )
    for bad_call in bad_calls:
        with pytest.raises(InvalidInputError):
            bad_call()

    sig = inspect.signature(siam_v4.load_model)
    resolved_cls = evaluate_annotation(siam_v4.load_model, sig.return_annotation)
    assert resolved_cls is siam_v4.SiamV4Model


@pytest.mark.host
def test_siam_v4_accepts_uppercase_nifti_suffixes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Uppercase .NII and .NII.GZ pass option checks and reach weight resolution cleanly."""

    def stop_at_weights(*_args: object, **_kwargs: object) -> tuple[Path, str | None]:
        raise AssetNotReadyError("sentinel-weights")

    monkeypatch.setattr("nnunet_mlx.runtime.runtime_info", lambda: SimpleNamespace(backend="metal"))
    monkeypatch.setattr("nnunet_mlx.siam_v4.weights.ensure_plan_weights", stop_at_weights)

    for suffix in (".NII", ".NII.GZ"):
        scan = tmp_path / f"BRAIN{suffix}"
        save_nifti_array(np.ones((3, 4, 5), dtype=np.float32), np.eye(4), scan)
        with pytest.raises(AssetNotReadyError, match="sentinel-weights"):
            siam_v4.run(
                image_path=scan,
                output_dir=tmp_path / f"out_{suffix.strip('.')}",
                lowres=True,
                regions="none",
                nb_fold=1,
            )

    bad = tmp_path / "scan.txt"
    bad.write_bytes(b"x")
    with pytest.raises(InvalidInputError, match=r"\.nii or \.nii\.gz"):
        siam_v4.run(
            image_path=bad,
            output_dir=tmp_path / "out_bad",
            lowres=True,
            regions="none",
            nb_fold=1,
        )


@pytest.mark.host
def test_siam_v4_rejects_lesion_only_regroup_and_source_fp32_upfront(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject Lesion-only regrouping and source-fp32 before weights or pipeline execution."""
    with pytest.raises(ContractError, match="requires at least one sub-region"):
        resolve_model_plan(lowres=True, regions="Lesion", nb_fold=1, regroup_regions=True)

    def fail_weights(*_args: object, **_kwargs: object) -> tuple[Path, str | None]:
        raise AssertionError("resolved weights before rejecting options")

    monkeypatch.setattr("nnunet_mlx.siam_v4.weights.ensure_plan_weights", fail_weights)
    scan = tmp_path / "scan.nii.gz"
    scan.write_bytes(b"placeholder")

    for bad_call, run_call in (
        (
            lambda: siam_v4.load_model(regions="Lesion", regroup_regions=True),
            lambda: siam_v4.run(
                image_path=scan, output_dir=tmp_path / "bad_lesion",
                regions="Lesion", regroup_regions=True,
            ),
        ),
        (
            lambda: cast(Callable[..., object], siam_v4.load_model)(precision="source-fp32"),
            lambda: cast(Callable[..., object], siam_v4.run)(
                image_path=scan, output_dir=tmp_path / "bad_fp32", precision="source-fp32"
            ),
        ),
    ):
        with pytest.raises(InvalidInputError):
            bad_call()
        with pytest.raises(InvalidInputError):
            run_call()

    lesion_plan = resolve_model_plan(
        lowres=True, regions="Lesion", nb_fold=1, regroup_regions=False
    )
    model = siam_v4.SiamV4Model(
        plan=lesion_plan,
        weights_root=tmp_path,
        weights_revision=None,
        precision="fast-fp32",
        regroup_regions=False,
        backend="metal",
        resident_stages={},
    )
    with pytest.raises(InvalidInputError, match="requires at least one sub-region"):
        model.run(image_path=scan, output_dir=tmp_path / "lesion_override", regroup_regions=True)


@pytest.mark.host
def test_siam_v4_rejects_nonfinite_zero_and_singular_affines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject malformed/singular affines in geometry helpers and map to InvalidInputError in run."""
    vol = np.zeros((4, 4, 4), dtype=np.float32)
    nan_affine = np.eye(4, dtype=np.float64)
    nan_affine[0, 3] = float("nan")
    with pytest.raises(ContractError, match="finite"):
        canonicalize_xyz([vol], nan_affine)

    zero_axis = np.diag([0.0, 1.0, 1.0, 1.0])
    with pytest.raises(ContractError, match="zero-norm"):
        canonicalize_xyz([vol], zero_axis)

    singular = np.array(
        [[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    with pytest.raises(ContractError, match="singular"):
        canonicalize_xyz([vol], singular)

    labels = np.zeros((4, 4, 4), dtype=np.int16)
    with pytest.raises(ContractError, match="affine"):
        place_label_on_target_grid(labels, np.eye(4, dtype=np.float64), (4, 4, 4), singular)

    def stub_plan_weights(*_args: object, **_kwargs: object) -> tuple[Path, str | None]:
        return (tmp_path, None)

    bad_nii = tmp_path / "singular.nii.gz"
    save_nifti_array(vol, singular, bad_nii)
    monkeypatch.setattr("nnunet_mlx.siam_v4.weights.ensure_plan_weights", stub_plan_weights)
    with pytest.raises(InvalidInputError, match="affine"):
        siam_v4.run(
            image_path=bad_nii,
            output_dir=tmp_path / "out_singular",
            lowres=True,
            regions="none",
            nb_fold=1,
        )


@pytest.mark.host
def test_regroup_and_slicer_scene_symlink_csv_and_reuse_regressions(tmp_path: Path) -> None:
    """Cover dangling symlink checks, CSV KeyError wrapping, and byte-identical image reuse."""
    gm_spec = resolve_model_plan(lowres=True, regions="GM_allen", nb_fold=1).region_models[0]
    tissue_seg = tmp_path / "tissue.nii.gz"
    reg_seg = tmp_path / "gm.nii.gz"
    arr = np.zeros((4, 4, 4), dtype=np.int16)
    arr[1, 1, 1] = 1
    save_nifti_array(arr, np.eye(4, dtype=np.float64), tissue_seg)
    save_nifti_array(arr, np.eye(4, dtype=np.float64), reg_seg)
    tissue_json = tmp_path / "tissue.json"
    tissue_json.write_text(json.dumps({"labels": {"background": 0, "GM": 1}}), encoding="utf-8")
    gm_label_name = load_label_table(ALL_LAB_TABLE_ALLEN).label_to_name[39]
    gm_json = tmp_path / "gm.json"
    gm_json.write_text(
        json.dumps({"labels": {"background": 0, gm_label_name: 1}}), encoding="utf-8"
    )

    out_merged = tmp_path / "out_merged"
    out_merged.mkdir()
    (out_merged / "All_lab_Allen_case.nii.gz").symlink_to(tmp_path / "missing_merged")
    with pytest.raises(ContractError, match="already exists"):
        regroup_case(
            tissue_seg_path=tissue_seg,
            tissue_dataset_json=tissue_json,
            region_outputs={gm_spec.key: (gm_spec, reg_seg, gm_json)},
            requested_regions=(gm_spec,),
            output_dir=out_merged,
            output_basename="pred_case.nii.gz",
            overwrite=False,
        )

    out_lobe = tmp_path / "out_lobe"
    out_lobe.mkdir()
    (out_lobe / "Lobes_GMAllen_case.nii.gz").symlink_to(tmp_path / "missing_lobe")
    with pytest.raises(ContractError, match="lobe output already exists"):
        regroup_case(
            tissue_seg_path=tissue_seg,
            tissue_dataset_json=tissue_json,
            region_outputs={gm_spec.key: (gm_spec, reg_seg, gm_json)},
            requested_regions=(gm_spec,),
            output_dir=out_lobe,
            output_basename="pred_case.nii.gz",
            overwrite=False,
        )

    bad_gm_json = tmp_path / "bad_gm.json"
    bad_gm_json.write_text(
        json.dumps({"labels": {"background": 0, "NotInRemapTable": 1}}), encoding="utf-8"
    )
    out_csv = tmp_path / "out_csv"
    out_csv.mkdir()
    with pytest.raises(ContractError, match="missing from"):
        regroup_case(
            tissue_seg_path=tissue_seg,
            tissue_dataset_json=tissue_json,
            region_outputs={gm_spec.key: (gm_spec, reg_seg, bad_gm_json)},
            requested_regions=(gm_spec,),
            output_dir=out_csv,
            output_basename="pred_case.nii.gz",
            overwrite=False,
        )

    upper_gz = validate_slicer_scene_destinations(
        image_path=tmp_path / "CASE.NII.GZ",
        tissue_seg_path=tmp_path / "CASE.NII.GZ",
        output_dir=tmp_path / "upper_gz",
        expect_regrouped=False,
    )
    assert upper_gz[1].name == "CASE_all_region.mrml"
    upper_nii = validate_slicer_scene_destinations(
        image_path=tmp_path / "CASE.NII",
        tissue_seg_path=tmp_path / "CASE.NII",
        output_dir=tmp_path / "upper_nii",
        expect_regrouped=False,
    )
    assert upper_nii[1].name == "CASE_all_region.mrml"

    real_img = tmp_path / "scan.nii.gz"
    real_img.write_bytes(b"scan-bytes")
    sym_out = tmp_path / "sym_out"
    sym_scene = sym_out / "slicer_scene"
    sym_scene.mkdir(parents=True)
    input_link = sym_scene / "scan.nii.gz"
    input_link.symlink_to(real_img)
    with pytest.raises(ContractError, match="clobber input symlink"):
        validate_slicer_scene_destinations(
            image_path=input_link,
            tissue_seg_path=tmp_path / "siamV04_res1mm_scan.nii.gz",
            output_dir=sym_out,
            expect_regrouped=False,
            overwrite=True,
        )

    reuse_out = tmp_path / "reuse_out"
    reuse_scene = reuse_out / "slicer_scene"
    reuse_scene.mkdir(parents=True)
    cached_img = reuse_scene / "scan.nii.gz"
    cached_img.write_bytes(b"scan-bytes")
    *_, reuse_flag = validate_slicer_scene_destinations(
        image_path=real_img,
        tissue_seg_path=tmp_path / "siamV04_res1mm_scan.nii.gz",
        output_dir=reuse_out,
        expect_regrouped=False,
        overwrite=False,
    )
    assert reuse_flag is True

    cached_img.write_bytes(b"different-bytes")
    with pytest.raises(ContractError, match="already exist"):
        validate_slicer_scene_destinations(
            image_path=real_img,
            tissue_seg_path=tmp_path / "siamV04_res1mm_scan.nii.gz",
            output_dir=reuse_out,
            expect_regrouped=False,
            overwrite=False,
        )


@pytest.mark.host
def test_weights_cache_root_privacy_offline_truthy_revision_and_hub_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify repo cache paths, private tree checks, truthy offline, revision, and Hub errors."""
    from importlib import import_module

    hub_errors = import_module("huggingface_hub.errors")
    priv_cache = tmp_path / "priv_cache"
    priv_cache.mkdir(mode=0o700)
    monkeypatch.setenv("MEDMLX_ASSET_CACHE", str(priv_cache))
    assert default_cache_root("org/custom-repo") == priv_cache / "siam-v4" / "org--custom-repo"

    plan = resolve_model_plan(lowres=True, regions="none", nb_fold=1)
    for truthy in ("1", "true", "YES", "On"):
        monkeypatch.setenv("HF_HUB_OFFLINE", truthy)
        with pytest.raises(AssetNotReadyError, match="HF_HUB_OFFLINE"):
            ensure_plan_weights(plan)

    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    unsafe_cache = tmp_path / "unsafe_cache"
    unsafe_cache.mkdir()
    unsafe_cache.chmod(0o777)
    try:
        monkeypatch.setenv("MEDMLX_ASSET_CACHE", str(unsafe_cache))
        with pytest.raises(AssetNotReadyError, match="not private"):
            ensure_plan_weights(plan)
    finally:
        unsafe_cache.chmod(0o700)

    monkeypatch.setenv("MEDMLX_ASSET_CACHE", str(priv_cache))
    downloaded: list[str] = []

    class _FakeHub(ModuleType):
        def hf_hub_download(
            self, repo_id: str, filename: str, *, revision: str, local_dir: str | Path
        ) -> str:
            del repo_id
            downloaded.append(filename)
            return _stub_download(filename, revision=revision, local_dir=local_dir)

    monkeypatch.setitem(sys.modules, "huggingface_hub", _FakeHub("huggingface_hub"))
    # Non-truthy HF_HUB_OFFLINE values allow Hub downloads rather than treating offline as active.
    monkeypatch.setenv("HF_HUB_OFFLINE", "no")
    root, _ = ensure_plan_weights(plan)
    assert len(downloaded) == 4

    # A folder-wide marker cannot vouch for a file recorded at another commit.
    records = root / ".cache/huggingface/download"
    checkpoint = next(name for name in downloaded if name.endswith(".safetensors"))
    (records / f"{checkpoint}.metadata").write_text("0" * 40 + "\netag\n0\n", encoding="utf-8")
    marker = root / ".medmlx-revision"
    marker.write_text(HF_REVISION + "\n", encoding="utf-8")
    monkeypatch.setenv("HF_HUB_OFFLINE", "true")
    with pytest.raises(AssetNotReadyError, match="are not from revision"):
        ensure_plan_weights(plan)
    monkeypatch.setenv("HF_HUB_OFFLINE", "off")
    downloaded.clear()
    ensure_plan_weights(plan)
    assert downloaded == [checkpoint]

    # Files without download records are covered by the marker, and refetched without one.
    for record in records.rglob("*.metadata"):
        record.unlink()
    downloaded.clear()
    ensure_plan_weights(plan)
    assert downloaded == []
    marker.unlink()
    ensure_plan_weights(plan)
    assert len(downloaded) == 4

    error_cls = cast(
        type[Exception],
        getattr(hub_errors, "XetDownloadError", hub_errors.HFValidationError),
    )

    class _FailingHub(ModuleType):
        def hf_hub_download(
            self, repo_id: str, filename: str, *, revision: str, local_dir: str | Path
        ) -> str:
            del repo_id, filename, revision, local_dir
            raise error_cls("hub transport error")

    (root / checkpoint).unlink()
    monkeypatch.setitem(sys.modules, "huggingface_hub", _FailingHub("huggingface_hub"))
    with pytest.raises(AssetNotReadyError, match="Failed to download"):
        ensure_plan_weights(plan)


@pytest.mark.host
def test_engine_device_restore_fallback_staged_highres_preflight_and_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Guard bounded-memory routes, staged highres, stale pruning, preflight, and clear_cache."""
    affine = np.eye(4, dtype=np.float64)
    vol = np.zeros((4, 4, 4), dtype=np.float32)
    img_path = tmp_path / "case.nii.gz"
    save_nifti_array(vol, affine, img_path)
    _, geom = canonicalize_xyz([vol], affine)
    csf_spec = resolve_model_plan(lowres=True, regions="CSF", nb_fold=1).region_models[0]

    for rel_dir in (TISSUE_LOWRES.rel_dir, csf_spec.rel_dir):
        model_dir = tmp_path / "weights" / rel_dir
        fold0 = model_dir / "fold_0"
        fold0.mkdir(parents=True, exist_ok=True)
        (model_dir / "plans.json").write_text('{"plans_name": "nnUNetPlans"}', encoding="utf-8")
        (model_dir / "dataset.json").write_text(
            '{"labels": {"background": 0, "CSF": 1}}', encoding="utf-8"
        )
        (fold0 / "checkpoint_final.safetensors").write_bytes(b"ckpt")

    clear_calls = 0

    def record_clear() -> None:
        nonlocal clear_calls
        clear_calls += 1

    stub_mx = SimpleNamespace(
        float16="f16",
        reset_peak_memory=lambda: None,
        get_peak_memory=lambda: 512,
        clear_cache=record_clear,
    )

    def fake_logits(_arr: object) -> np.ndarray:
        return np.ones((2, 4, 4, 4), dtype=np.float32)

    def fake_load_stage(
        weights_root: Path, spec_arg: object, *_args: object, **_kwargs: object
    ) -> tuple[ModelBundle, SimpleNamespace]:
        del weights_root, spec_arg
        return (
            _stub_binary_bundle(tmp_path / "weights" / TISSUE_LOWRES.rel_dir),
            SimpleNamespace(
                models=[object(), object()],
                patch_size=(4, 4, 4),
                predict_logits_from_preprocessed_data=fake_logits,
            ),
        )

    def fake_preprocess(
        data: object, props: object, *_args: object, **_kwargs: object
    ) -> SimpleNamespace:
        raw_props = dict(cast(dict[str, object], props)) if isinstance(props, dict) else {}
        return SimpleNamespace(
            data=np.asarray(data, dtype=np.float32),
            properties={
                **raw_props,
                "shape_after_cropping_and_before_resampling": (4, 4, 4),
                "shape_before_cropping": (4, 4, 4),
                "bbox_used_for_cropping": ((0, 4), (0, 4), (0, 4)),
            },
            previous_stage=None,
        )

    def fake_import_mlx() -> tuple[SimpleNamespace, None]:
        return stub_mx, None

    monkeypatch.setattr("nnunet_mlx.siam_v4.engine.import_mlx", fake_import_mlx)
    monkeypatch.setattr("nnunet_mlx.siam_v4.engine.load_stage", fake_load_stage)
    monkeypatch.setattr("nnunet_mlx.siam_v4.engine.preprocess_raw_case", fake_preprocess)

    # 1. Without on-device class restoration, a large ensemble still uses the mapped score
    # volume, and a small one falls back to host logits.
    def no_streaming(*_args: object, **_kwargs: object) -> None:
        return None

    def mapped_zeros(
        *_args: object, background_override: float, **_kwargs: object
    ) -> tuple[RestoredPrediction, float]:
        assert background_override == BG_LOGIT
        return RestoredPrediction(np.zeros((4, 4, 4), dtype=np.uint16), None), 0.0

    def unsupported_device_restore(*_args: object, **_kwargs: object) -> bool:
        return False

    def argmax_restore(
        host_logits: object, *_args: object, **_kwargs: object
    ) -> RestoredPrediction:
        logits_arr = np.asarray(host_logits, dtype=np.float32)
        return RestoredPrediction(
            segmentation=np.argmax(logits_arr, axis=0).astype(np.uint16), probabilities=None
        )

    monkeypatch.setattr(
        "nnunet_mlx.siam_v4.engine.device_class_restore_supported", unsupported_device_restore
    )
    monkeypatch.setattr(
        "nnunet_mlx.siam_v4.engine.predict_streaming_restored_segmentation", no_streaming
    )
    monkeypatch.setattr("nnunet_mlx.siam_v4.engine.predict_mapped_ensemble", mapped_zeros)
    monkeypatch.setattr("nnunet_mlx.siam_v4.engine.restore_prediction", argmax_restore)

    foreground: dict[str, float] = {}
    for name, use_map in (("mapped", True), ("host", False)):
        def map_scores(*_args: object, mapped: bool = use_map) -> bool:
            return mapped

        monkeypatch.setattr("nnunet_mlx.siam_v4.engine.should_map_fold_scores", map_scores)
        res = run_model_stage(
            weights_root=tmp_path / "weights",
            spec=csf_spec,
            folds=(0, 1),
            data_czyx=vol[np.newaxis, ...],
            geom=geom,
            input_spacing_zyx=(1.0, 1.0, 1.0),
            output_seg_path=tmp_path / name / "r1_siamV04_res1mm_case.nii.gz",
            input_files=(img_path,),
            receipt_identity={"k": 0},
        )
        foreground[name] = float(load_label_nifti_xyz(res.seg_path)[0].mean())
    assert foreground == {"mapped": 0.0, "host": 1.0}
    assert clear_calls == 2

    # 2. Failed bg_in_mask check avoids publishing staged save_highres_path and clears cache.
    def fake_write_highres(
        _logits: object,
        _props: object,
        _bundle: object,
        _geom: object,
        out_path: Path,
        _mask: object = None,
    ) -> bool:
        out_path.write_bytes(b"staged-hr")
        return True

    def zero_restore(*_args: object, **_kwargs: object) -> RestoredPrediction:
        return RestoredPrediction(
            segmentation=np.zeros((4, 4, 4), dtype=np.uint16), probabilities=None
        )

    def ones_restore(*_args: object, **_kwargs: object) -> RestoredPrediction:
        return RestoredPrediction(
            segmentation=np.ones((4, 4, 4), dtype=np.uint16), probabilities=None
        )

    monkeypatch.setattr("nnunet_mlx.siam_v4.engine.write_highres_from_logits", fake_write_highres)
    monkeypatch.setattr("nnunet_mlx.siam_v4.engine.restore_prediction", zero_restore)

    stage_dir = tmp_path / "stage_out"
    stage_seg = stage_dir / "r1_siamV04_res1mm_case.nii.gz"
    stage_hr = stage_dir / "hr_r1_siamV04_res1mm_case.nii.gz"
    stale_proba = stage_dir / "proba_r1_siamV04_res1mm_case.nii.gz"
    stage_dir.mkdir()
    stale_proba.write_bytes(b"old-proba")
    tissue_mask = np.ones((4, 4, 4), dtype=bool)
    with pytest.raises(ContractError, match="background voxels predicted inside tissue mask"):
        run_model_stage(
            weights_root=tmp_path / "weights",
            spec=TISSUE_LOWRES,
            folds=(0,),
            data_czyx=vol[np.newaxis, ...],
            geom=geom,
            input_spacing_zyx=(1.0, 1.0, 1.0),
            output_seg_path=stage_seg,
            input_files=(img_path,),
            receipt_identity={"k": 1},
            tissue_mask_zyx=tissue_mask,
            save_highres_path=stage_hr,
            stale_optional_paths=(stale_proba,),
            continue_existing=True,
        )
    assert clear_calls == 3
    assert not stage_hr.exists()
    assert stale_proba.is_file()

    # 3. Completing a fresh run with continue_existing=True removes stale optional files.
    monkeypatch.setattr("nnunet_mlx.siam_v4.engine.restore_prediction", ones_restore)
    run_model_stage(
        weights_root=tmp_path / "weights",
        spec=TISSUE_LOWRES,
        folds=(0,),
        data_czyx=vol[np.newaxis, ...],
        geom=geom,
        input_spacing_zyx=(1.0, 1.0, 1.0),
        output_seg_path=stage_seg,
        input_files=(img_path,),
        receipt_identity={"k": 2},
        tissue_mask_zyx=tissue_mask,
        save_highres_path=stage_hr,
        stale_optional_paths=(stale_proba,),
        continue_existing=True,
    )
    assert stage_hr.is_file()
    assert not stale_proba.exists()

    # 4. A run that finds its outputs already published keeps the other run's receipt.
    raced_seg = tmp_path / "raced" / "r1_siamV04_res1mm_case.nii.gz"

    def run_raced(name: str, *, continue_existing: bool = False) -> StageResult:
        return run_model_stage(
            weights_root=tmp_path / "weights",
            spec=TISSUE_LOWRES,
            folds=(0,),
            data_czyx=vol[np.newaxis, ...],
            geom=geom,
            input_spacing_zyx=(1.0, 1.0, 1.0),
            output_seg_path=raced_seg,
            input_files=(img_path,),
            receipt_identity={"run": name},
            continue_existing=continue_existing,
        )

    def infer(*_args: object, **_kwargs: object) -> tuple[RestoredPrediction, float]:
        return ones_restore(), 0.0

    def finish_other_run_first(
        *_args: object, **_kwargs: object
    ) -> tuple[RestoredPrediction, float]:
        monkeypatch.setattr("nnunet_mlx.siam_v4.engine._infer_stage_prediction", infer)
        run_raced("first")
        return infer()

    monkeypatch.setattr(
        "nnunet_mlx.siam_v4.engine._infer_stage_prediction", finish_other_run_first
    )
    with pytest.raises(ContractError, match="without overwrite"):
        run_raced("second")
    assert run_raced("first", continue_existing=True).metrics.cached

    # 5. run_pipeline preflights cascade destinations before reading inputs or weights.
    preflight_dir = tmp_path / "preflight"
    first_stage = preflight_dir / "first_stage_pred"
    first_stage.mkdir(parents=True)
    cascade_plan = resolve_model_plan(lowres=False, regions="none", nb_fold=1)
    (first_stage / f"Pre_{cascade_plan.output_prefix}missing_scan.nii.gz").write_bytes(b"existing")
    with pytest.raises(ContractError, match="already exist"):
        run_pipeline(
            image_path=tmp_path / "missing_scan.nii.gz",
            output_dir=preflight_dir,
            weights_root=tmp_path / "weights",
            weights_revision=None,
            plan=cascade_plan,
        )


@pytest.mark.host
def test_siam_v4_reads_dataset_json_from_weights_root_not_output_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Region artifacts, stage metadata, and scenes read dataset.json from weights_root."""
    affine = np.eye(4, dtype=np.float64)
    vol = np.zeros((12, 12, 12), dtype=np.float32)
    img_path = tmp_path / "case.nii.gz"
    save_nifti_array(vol, affine, img_path)
    plan = resolve_model_plan(lowres=True, regions="CSF", nb_fold=1)
    csf_spec = plan.region_models[0]
    weights_root = tmp_path / "weights"

    for rel_dir, labels_payload in (
        (TISSUE_LOWRES.rel_dir, {"background": 0, "CSF": 6}),
        (csf_spec.rel_dir, {"background": 0, "CSF_ventricles": 1}),
    ):
        model_dir = weights_root / rel_dir
        (model_dir / "fold_0").mkdir(parents=True)
        (model_dir / "plans.json").write_text('{"plans_name": "nnUNetPlans"}', encoding="utf-8")
        (model_dir / "dataset.json").write_text(
            json.dumps({"labels": labels_payload}), encoding="utf-8"
        )
        (model_dir / "fold_0" / "checkpoint_final.safetensors").write_bytes(b"ckpt")

    stub_mx = SimpleNamespace(
        float16="f16",
        reset_peak_memory=lambda: None,
        get_peak_memory=lambda: 256,
        clear_cache=lambda: None,
    )

    def fake_logits(_arr: object) -> np.ndarray:
        return np.ones((2, 12, 12, 12), dtype=np.float32)

    def fake_load_stage(
        wroot: Path, spec_arg: object, *_args: object, **_kwargs: object
    ) -> tuple[ModelBundle, SimpleNamespace]:
        rel = getattr(spec_arg, "rel_dir", TISSUE_LOWRES.rel_dir)
        return (
            _stub_binary_bundle(wroot / rel),
            SimpleNamespace(
                models=[None],
                patch_size=(12, 12, 12),
                predict_logits_from_preprocessed_data=fake_logits,
            ),
        )

    def fake_preprocess(
        data: object, props: object, *_args: object, **_kwargs: object
    ) -> SimpleNamespace:
        raw_props = dict(cast(dict[str, object], props)) if isinstance(props, dict) else {}
        arr = np.asarray(data, dtype=np.float32)
        spatial = (int(arr.shape[1]), int(arr.shape[2]), int(arr.shape[3]))
        return SimpleNamespace(
            data=arr,
            properties={
                **raw_props,
                "shape_after_cropping_and_before_resampling": spatial,
                "shape_before_cropping": spatial,
                "bbox_used_for_cropping": tuple((0, size) for size in spatial),
            },
            previous_stage=None,
        )

    def fake_restore(
        _inference: object, properties: dict[str, object], *_args: object, **_kwargs: object
    ) -> RestoredPrediction:
        shape = cast(tuple[int, int, int], properties["shape_before_cropping"])
        val = 6 if shape == (12, 12, 12) else 1
        return RestoredPrediction(
            segmentation=np.full(shape, val, dtype=np.uint16), probabilities=None,
        )

    def fake_infer(*_args: object, **_kwargs: object) -> tuple[object, float]:
        return np.ones((1, 12, 12, 12), dtype=np.float32), 0.0

    monkeypatch.setattr("nnunet_mlx.runtime.runtime_info", lambda: SimpleNamespace(backend="metal"))
    monkeypatch.setattr("nnunet_mlx.siam_v4.engine.import_mlx", lambda: (stub_mx, None))
    monkeypatch.setattr("nnunet_mlx.siam_v4.engine.load_stage", fake_load_stage)
    monkeypatch.setattr("nnunet_mlx.siam_v4.engine.preprocess_raw_case", fake_preprocess)
    def disallow_device_restore(*_args: object, **_kwargs: object) -> bool:
        return False

    def no_streaming(*_args: object, **_kwargs: object) -> None:
        return None

    monkeypatch.setattr(
        "nnunet_mlx.siam_v4.engine.device_class_restore_supported", disallow_device_restore
    )
    monkeypatch.setattr(
        "nnunet_mlx.siam_v4.engine.predict_streaming_restored_segmentation", no_streaming
    )
    monkeypatch.setattr("nnunet_mlx.siam_v4.engine.infer_prediction", fake_infer)
    monkeypatch.setattr("nnunet_mlx.siam_v4.engine.restore_inference", fake_restore)
    monkeypatch.setattr("nnunet_mlx.siam_v4.engine.restore_prediction", fake_restore)

    # Intercept write_slicer_scenes arguments to confirm weights_root dataset.json paths pass.
    seen_scenes: list[tuple[Path, dict[Path, Path]]] = []
    real_write_scenes = write_slicer_scenes

    def spy_write_scenes(
        *, tissue_dataset_json: Path, region_dataset_jsons: dict[Path, Path], **kwargs: object,
    ) -> object:
        seen_scenes.append((tissue_dataset_json, region_dataset_jsons))
        return real_write_scenes(
            image_path=cast(Path, kwargs["image_path"]),
            tissue_seg_path=cast(Path, kwargs["tissue_seg_path"]),
            output_dir=cast(Path, kwargs["output_dir"]),
            region_files=cast(list[Path], kwargs["region_files"]),
            tissue_dataset_json=tissue_dataset_json,
            region_dataset_jsons=region_dataset_jsons,
            overwrite=cast(bool, kwargs.get("overwrite", False)),
        )

    monkeypatch.setattr("nnunet_mlx.siam_v4.engine.write_slicer_scenes", spy_write_scenes)

    out_dir = tmp_path / "out_weights_ds"
    assert csf_spec.output_subdir is not None
    reg_out = out_dir / csf_spec.output_subdir
    reg_out.mkdir(parents=True)
    # Seed misleading dataset.json in output_dir; lookup must still read weights_root.
    (out_dir / "dataset.json").write_text('{"labels": {"wrong_tissue": 99}}', encoding="utf-8")
    (reg_out / "dataset.json").write_text('{"labels": {"wrong_region": 99}}', encoding="utf-8")

    (out_dir / "plans.json").write_text("user plans", encoding="utf-8")
    result = siam_v4.run(
        image_path=img_path,
        output_dir=out_dir,
        weights_path=weights_root,
        lowres=True,
        regions="CSF",
        nb_fold=1,
        slicer_scene=True,
    )
    assert (out_dir / "plans.json").read_text() == "user plans"
    assert (out_dir / "dataset.json").read_text() == '{"labels": {"wrong_tissue": 99}}'
    assert (reg_out / "dataset.json").read_text() == '{"labels": {"wrong_region": 99}}'
    role = f"region_{csf_spec.region_name}"
    assert result["artifacts"][role].get("labels") == [
        {"value": 0, "name": "background"},
        {"value": 1, "name": "CSF_ventricles"},
    ]
    assert seen_scenes == [(
        weights_root / TISSUE_LOWRES.rel_dir / "dataset.json",
        {reg_out: weights_root / csf_spec.rel_dir / "dataset.json"},
    )]
    (reg_out / "dataset.json").write_text('{"labels": {"stale": 99}}', encoding="utf-8")
    cached_run = siam_v4.run(
        image_path=img_path,
        output_dir=out_dir,
        weights_path=weights_root,
        lowres=True,
        regions="CSF",
        nb_fold=1,
        slicer_scene=True,
        continue_existing=True,
    )
    assert not (reg_out / "plans.json").exists()
    assert cached_run["artifacts"][role].get("labels") == [
        {"value": 0, "name": "background"},
        {"value": 1, "name": "CSF_ventricles"},
    ]


@pytest.mark.host
def test_nifti_unit_normalization_and_mm_writes_on_flipped_translated_grid(
    tmp_path: Path,
) -> None:
    """Normalize meter/mm/micron/unknown image & label affines to mm and declare mm on writes."""
    from importlib import import_module

    nib = import_module("nibabel")
    # Flipped, permuted PIL grid with anisotropic spacing and non-zero translations (in mm).
    base_mm = np.array(
        [
            [0.0, 0.0, -1.25, 42.5],
            [-0.75, 0.0, 0.0, -18.25],
            [0.0, -1.5, 0.0, 63.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    expected_canon_mm = np.array(
        [
            [1.25, 0.0, 0.0, 36.25],
            [0.0, 0.75, 0.0, -25.0],
            [0.0, 0.0, 1.5, 52.5],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    rng = np.random.default_rng(29)
    vol = rng.normal(size=(10, 8, 6)).astype(np.float32)
    labels = np.zeros((10, 8, 6), dtype=np.uint8)
    labels[2:7, 1:5, 1:4] = 3

    loaded_labels: dict[str, tuple[npt.NDArray[np.int32], npt.NDArray[np.float64]]] = {}
    for unit, scale in (("meter", 1e-3), ("mm", 1.0), ("unknown", 1.0), ("micron", 1e3)):
        encoded_affine = base_mm.copy()
        encoded_affine[:3, :] *= scale

        img_path = tmp_path / f"img_{unit}.nii.gz"
        raw_img = nib.Nifti1Image(vol, encoded_affine)
        raw_img.header.set_xyzt_units(xyz=unit)
        nib.save(raw_img, img_path)

        lab_path = tmp_path / f"lab_{unit}.nii.gz"
        raw_lab = nib.Nifti1Image(labels, encoded_affine)
        raw_lab.header.set_xyzt_units(xyz=unit)
        nib.save(raw_lab, lab_path)

        img_data, img_aff = load_nifti_xyz(img_path)
        lab_data, lab_aff = load_label_nifti_xyz(lab_path)
        loaded_labels[unit] = (lab_data, lab_aff)

        np.testing.assert_allclose(img_data, vol, rtol=0, atol=1e-6)
        np.testing.assert_array_equal(lab_data, labels)
        np.testing.assert_allclose(img_aff, base_mm, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(lab_aff, base_mm, rtol=1e-5, atol=1e-5)
        np.testing.assert_array_equal(img_aff[3], [0.0, 0.0, 0.0, 1.0])
        np.testing.assert_array_equal(lab_aff[3], [0.0, 0.0, 0.0, 1.0])

        stacked, geom = canonicalize_xyz([img_data], img_aff)
        assert geom.orientation == ("P", "I", "L")
        assert stacked.shape == (1, 8, 10, 6)
        assert geom.native_spacing_zyx == pytest.approx((1.5, 0.75, 1.25), rel=1e-5, abs=1e-5)
        np.testing.assert_allclose(geom.original_affine, base_mm, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(geom.canonical_affine, expected_canon_mm, rtol=1e-5, atol=1e-5)

        crop_img, crop_mask, crop_aff = crop_region_xyz(img_data, lab_data > 0, img_aff)
        assert crop_img.shape == crop_mask.shape
        placed = place_label_on_target_grid(
            crop_mask.astype(np.int16) * 3, crop_aff, (10, 8, 6), base_mm
        )
        np.testing.assert_array_equal(placed, labels)

        canon_lab, _ = canonicalize_xyz([lab_data], lab_aff)
        restored = canonical_seg_zyx_to_original_xyz(canon_lab[0].astype(np.int32), geom)
        np.testing.assert_array_equal(restored, labels)

        out_path = tmp_path / f"saved_{unit}.nii.gz"
        save_nifti_array(restored, geom.original_affine, out_path)
        saved = nib.load(out_path)
        assert saved.header.get_xyzt_units() == ("mm", "unknown")
        np.testing.assert_allclose(saved.affine, base_mm, rtol=1e-5, atol=1e-5)
        np.testing.assert_array_equal(np.asarray(saved.dataobj), labels)

    # Preserve mm/unknown equivalence bit-for-bit, and align meter labels onto micron grid in mm.
    np.testing.assert_array_equal(loaded_labels["mm"][1], loaded_labels["unknown"][1])
    meter_lab, meter_aff = loaded_labels["meter"]
    _, micron_aff = loaded_labels["micron"]
    _, crop_meter_mask, crop_meter_aff = crop_region_xyz(
        vol, meter_lab > 0, meter_aff
    )
    cross_placed = place_label_on_target_grid(
        crop_meter_mask.astype(np.int16) * 3, crop_meter_aff, (10, 8, 6), micron_aff
    )
    np.testing.assert_array_equal(cross_placed, labels)


@pytest.mark.host
def test_missing_cached_files_inspects_plan_and_pinned_revision_without_hub_or_mlx(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Inspect exact region/fold cache readiness and pinned revision without downloads or MLX."""
    cache_dir = tmp_path / "cache"
    monkeypatch.setenv("MEDMLX_ASSET_CACHE", str(cache_dir))
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)

    def forbid_accelerator(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("missing_cached_files must not touch MLX or accelerator runtime")

    monkeypatch.setattr("nnunet_mlx.runtime.runtime_info", forbid_accelerator)
    monkeypatch.setattr("nnunet_mlx.runtime.import_mlx", forbid_accelerator)

    lowres_1_files = TISSUE_LOWRES.repo_files(1)
    assert (
        siam_v4.missing_cached_files(
            arguments={"lowres": True, "regions": "none", "nb_fold": 1}
        )
        == lowres_1_files
    )
    assert not cache_dir.exists()

    cascade_plan = resolve_model_plan(lowres=False, regions=["CSF", "Lesion"], nb_fold=2)
    expected_cascade = tuple(
        rel for rel in cascade_plan.required_repo_files() if rel != "config.json"
    )
    assert (
        siam_v4.missing_cached_files(
            arguments={"lowres": False, "regions": ["CSF", "Lesion"], "nb_fold": 2}
        )
        == expected_cascade
    )

    default_plan = resolve_model_plan(lowres=False, regions="none", nb_fold=0)
    expected_default = tuple(
        rel for rel in default_plan.required_repo_files() if rel != "config.json"
    )
    assert siam_v4.missing_cached_files(arguments={}) == expected_default

    # Populate fold 0 of lowres tissue at the pinned revision (without config.json).
    root = default_cache_root(HF_REPO)
    for rel_path in lowres_1_files:
        _stub_download(rel_path, revision=HF_REVISION, local_dir=root)

    assert (
        siam_v4.missing_cached_files(
            arguments={"lowres": True, "regions": "none", "nb_fold": 1}
        )
        == ()
    )
    assert siam_v4.missing_cached_files(
        arguments={"lowres": True, "regions": "none", "nb_fold": 2}
    ) == (f"{TISSUE_LOWRES.rel_dir}/fold_1/checkpoint_final.safetensors",)

    csf_lowres_spec = resolve_model_plan(lowres=True, regions="CSF", nb_fold=1).region_models[0]
    assert (
        siam_v4.missing_cached_files(
            arguments={"lowres": True, "regions": "CSF", "nb_fold": 1}
        )
        == csf_lowres_spec.repo_files(1)
    )

    # Mismatched download commit is reported missing even with a matching folder revision marker.
    ckpt = f"{TISSUE_LOWRES.rel_dir}/fold_0/checkpoint_final.safetensors"
    records = root / ".cache/huggingface/download"
    marker = root / ".medmlx-revision"
    marker.write_text(HF_REVISION + "\n", encoding="utf-8")
    for record in (b"0" * 40 + b"\netag\n0\n", b"", b"\xff"):
        (records / f"{ckpt}.metadata").write_bytes(record)
        assert siam_v4.missing_cached_files(
            arguments={"lowres": True, "regions": "none", "nb_fold": 1}
        ) == (ckpt,)

    # Without per-file download records, the folder marker must match pinned_revision().
    for record in records.rglob("*.metadata"):
        record.unlink()
    assert (
        siam_v4.missing_cached_files(
            arguments={"lowres": True, "regions": "none", "nb_fold": 1}
        )
        == ()
    )
    with monkeypatch.context() as patch:
        def other_revision(_model: str) -> str:
            return "f" * 40

        patch.setattr("nnunet_mlx.siam_v4.weights.pinned_revision", other_revision)
        assert (
            siam_v4.missing_cached_files(
                arguments={"lowres": True, "regions": "none", "nb_fold": 1}
            )
            == lowres_1_files
        )
    marker.unlink()
    assert (
        siam_v4.missing_cached_files(
            arguments={"lowres": True, "regions": "none", "nb_fold": 1}
        )
        == lowres_1_files
    )

    # Local weights_path inspects that folder directly without requiring revision metadata.
    local_weights = tmp_path / "local_weights"
    for rel_path in lowres_1_files:
        dest = local_weights / rel_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"local")
    assert (
        siam_v4.missing_cached_files(
            arguments={
                "weights_path": local_weights,
                "lowres": True,
                "regions": "none",
                "nb_fold": 1,
            }
        )
        == ()
    )
    assert siam_v4.missing_cached_files(
        arguments={
            "weights_path": local_weights,
            "lowres": True,
            "regions": "none",
            "nb_fold": 2,
        }
    ) == (f"{TISSUE_LOWRES.rel_dir}/fold_1/checkpoint_final.safetensors",)
    assert (
        siam_v4.missing_cached_files(
            arguments={
                "weights_path": tmp_path / "missing_local",
                "lowres": True,
                "regions": "none",
                "nb_fold": 1,
            }
        )
        == lowres_1_files
    )

    bad_arguments: tuple[dict[str, object], ...] = (
        {"lowres": "yes"},
        {"nb_fold": -1},
        {"nb_fold": True},
        {"regions": "NotARegion"},
        {"regions": [1]},
        {"regions": "none", "regroup_regions": True},
        {"weights_path": 123},
    )
    for bad in bad_arguments:
        with pytest.raises(InvalidInputError):
            siam_v4.missing_cached_files(arguments=bad)
