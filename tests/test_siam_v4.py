"""Host contract tests for SIAM v4 planning, geometry, regrouping, and offline caching."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import ModuleType
from typing import cast

import numpy as np
import pytest
from medmlx_core.errors import AssetNotReadyError, InvalidInputError

from nnunet_mlx.errors import ContractError
from nnunet_mlx.named_models import siam, siam_v4
from nnunet_mlx.prediction.source import SIAM_SOURCE_PROFILE, SIAM_V4_SOURCE_PROFILE
from nnunet_mlx.siam_v4.catalog import (
    AVAILABLE_REGIONS,
    HF_REPO,
    HF_REVISION,
    resolve_model_plan,
)
from nnunet_mlx.siam_v4.geometry import (
    canonical_proba_czyx_to_original_xyz1c,
    canonical_seg_zyx_to_original_xyz,
    canonicalize_xyz,
    crop_region_xyz,
    effective_stage_spacing,
    load_label_nifti_xyz,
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
from nnunet_mlx.siam_v4.weights import ensure_plan_weights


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
    assert by_name_lr["GM_vascular"].output_subdir == "pred_reg_GM_vascular_P4"

    cascade_sub = resolve_model_plan(
        lowres=False, regions=["CSF", "Head", "deep_nuclei", "Lesion"], nb_fold=2
    )
    assert cascade_sub.output_prefix == "siamV04"
    assert len(cascade_sub.tissue_models) == 2
    by_name_cas = {m.region_name: m for m in cascade_sub.region_models}
    assert by_name_cas["CSF"].spacing_mm == (0.5, 0.5, 0.5)
    assert by_name_cas["Head"].spacing_mm == (0.5, 0.5, 0.5)
    assert by_name_cas["deep_nuclei"].spacing_mm == (0.5, 0.5, 0.5)
    assert by_name_cas["Lesion"].rel_dir == by_name_lr["Lesion"].rel_dir
    assert by_name_cas["CSF"].selected_folds(2) == (0, 1)


@pytest.mark.host
def test_plan_rejects_unknown_region_and_both_gm_atlases_for_regrouping() -> None:
    """Reject unknown regions, both GM atlases with regrouping, and unsupported slicer_scene."""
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
    assert [m.region_name for m in plan.region_models] == ["GM_allen", "GM_vascular"]
    assert set(AVAILABLE_REGIONS) == {
        "CSF", "GM_allen", "GM_AssN", "Cereb", "Skull", "Head",
        "deep_nuclei", "Thal", "WM", "Lesion",
    }
    all_lowres = resolve_model_plan(lowres=True, regions="all", nb_fold=1, regroup_regions=False)
    all_cascade = resolve_model_plan(lowres=False, regions="all", nb_fold=1, regroup_regions=False)
    assert {m.region_name for m in all_lowres.region_models} == {
        m.region_name for m in all_cascade.region_models
    }

    with pytest.raises(InvalidInputError, match="slicer_scene"):
        siam_v4.run(
            image_path="unused.nii.gz",
            output_dir="unused_out",
            slicer_scene=True,
        )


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

    # 5-D probability round-trip back to PIR (X, Y, Z, 1, C).
    proba_czyx = rng.random((3, 22, 24, 18), dtype=np.float32)
    proba_orig = canonical_proba_czyx_to_original_xyz1c(proba_czyx, geom)
    assert proba_orig.shape == (24, 22, 18, 1, 3)
    assert proba_orig.dtype == np.float32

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
    gm_dir = tmp_path / "pred_reg_GM_allen_P4"
    gm_dir.mkdir()
    gm_seg = np.zeros((10, 10, 10), dtype=np.uint8)
    gm_seg[1:3, 1:3, 1:3] = 1
    gm_path = gm_dir / "siamV04_res1mm_case.nii.gz"
    save_nifti_array(gm_seg, affine, gm_path)
    gm_ds = gm_dir / "dataset.json"
    gm_ds.write_text(json.dumps({"labels": {"background": 0, gm_label_name: 1}}), encoding="utf-8")

    # Create an unrequested CSF prediction on disk to prove it is NOT merged when not requested.
    csf_dir = tmp_path / "pred_reg_CSF_vascular_P4"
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
    # Pass only GM_allen in region_outputs (simulating Thal skipped as tiny, Lesion excluded).
    res = regroup_case(
        tissue_seg_path=tissue_path,
        tissue_dataset_json=tissue_ds,
        region_outputs={gm_spec.key: (gm_spec, gm_path, gm_ds)},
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
    assert int(merged[3, 1, 1]) == 245  # Skipped Thal -> Allen tissue fallback ID 245
    assert int(merged[5, 1, 1]) == 1  # Unrequested CSF stays at CSF tissue fallback ID 1 (not 2)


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
            dest = Path(local_dir) / filename
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"stub")
            return str(dest)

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
def test_siam_v03_declaration_and_profile_remain_unchanged() -> None:
    """Adding siam-v4 leaves the existing siam v0.3 model declaration and profile untouched."""
    assert siam.MODEL["id"] == "siam"
    assert siam.MODEL["run"] == "nnunet_mlx.named_models.siam:run"
    v03_labels = cast(dict[str, str], siam.MODEL["labels"])
    assert len(v03_labels) == 17
    assert siam_v4.MODEL["id"] == "siam-v4"
    assert siam_v4.MODEL["run"] == "nnunet_mlx.named_models.siam_v4:run"
    assert SIAM_SOURCE_PROFILE != SIAM_V4_SOURCE_PROFILE
