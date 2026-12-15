"""Host unit tests for SIAM v4 label LUT validation and non-summing region merge."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from nnunet_mlx.errors import ContractError
from nnunet_mlx.siam_v4.catalog import resolve_model_plan
from nnunet_mlx.siam_v4.geometry import save_nifti_array
from nnunet_mlx.siam_v4.regroup import regroup_case
from nnunet_mlx.storage.imageio import read_exported_segmentation

pytestmark = pytest.mark.host


def test_regroup_case_rejects_negative_labels(tmp_path: Path) -> None:
    """Negative int16 labels must raise instead of indexing backward into the LUT."""
    affine = np.eye(4, dtype=np.float64)
    shape = (4, 4, 4)

    tissue = np.zeros(shape, dtype=np.int16)
    tissue[0, 0, 0] = 1
    tissue_path = tmp_path / "tissue.nii.gz"
    save_nifti_array(tissue, affine, tissue_path)
    tissue_ds = tmp_path / "tissue_dataset.json"
    tissue_ds.write_text(json.dumps({"labels": {"background": 0, "CSF": 1}}), encoding="utf-8")

    gm = np.zeros(shape, dtype=np.int16)
    gm[1, 1, 1] = -1
    gm_path = tmp_path / "gm.nii.gz"
    save_nifti_array(gm, affine, gm_path)
    gm_ds = tmp_path / "gm_dataset.json"
    gm_ds.write_text(
        json.dumps({"labels": {"background": 0, "R_anterior_olfactory_nucleus": 1}}),
        encoding="utf-8",
    )

    plan = resolve_model_plan(lowres=True, regions=["GM_allen"], nb_fold=1, regroup_regions=True)
    gm_spec = next(m for m in plan.region_models if m.region_name == "GM_allen")
    with pytest.raises(ContractError, match="negative label -1"):
        regroup_case(
            tissue_seg_path=tissue_path,
            tissue_dataset_json=tissue_ds,
            region_outputs={gm_spec.key: (gm_spec, gm_path, gm_ds)},
            requested_regions=plan.region_models,
            output_dir=tmp_path,
            output_basename="neg_case.nii.gz",
            overwrite=True,
        )


def test_regroup_case_assigns_overlapping_regions_without_summing(tmp_path: Path) -> None:
    """Overlapping region voxels take the remapped target label instead of summing IDs."""
    affine = np.eye(4, dtype=np.float64)
    shape = (4, 4, 4)

    tissue = np.zeros(shape, dtype=np.int16)
    tissue[0, 0, 0] = 1
    tissue_path = tmp_path / "tissue.nii.gz"
    save_nifti_array(tissue, affine, tissue_path)
    tissue_ds = tmp_path / "tissue_dataset.json"
    tissue_ds.write_text(json.dumps({"labels": {"background": 0, "CSF": 1}}), encoding="utf-8")

    gm = np.zeros(shape, dtype=np.int16)
    gm[1, 1, 1] = 1
    gm_path = tmp_path / "gm.nii.gz"
    save_nifti_array(gm, affine, gm_path)
    gm_ds = tmp_path / "gm_dataset.json"
    gm_ds.write_text(
        json.dumps({"labels": {"background": 0, "R_anterior_olfactory_nucleus": 1}}),
        encoding="utf-8",
    )

    thal = np.zeros(shape, dtype=np.int16)
    thal[1, 1, 1] = 1
    thal_path = tmp_path / "thal.nii.gz"
    save_nifti_array(thal, affine, thal_path)
    thal_ds = tmp_path / "thal_dataset.json"
    thal_ds.write_text(
        json.dumps({"labels": {"background": 0, "R_thalamus": 1}}), encoding="utf-8"
    )

    plan = resolve_model_plan(
        lowres=True, regions=["GM_allen", "Thal"], nb_fold=1, regroup_regions=True
    )
    gm_spec = next(m for m in plan.region_models if m.region_name == "GM_allen")
    thal_spec = next(m for m in plan.region_models if m.region_name == "Thal")

    res = regroup_case(
        tissue_seg_path=tissue_path,
        tissue_dataset_json=tissue_ds,
        region_outputs={
            gm_spec.key: (gm_spec, gm_path, gm_ds),
            thal_spec.key: (thal_spec, thal_path, thal_ds),
        },
        requested_regions=plan.region_models,
        output_dir=tmp_path,
        output_basename="overlap_case.nii.gz",
        overwrite=True,
    )
    merged, _ = read_exported_segmentation("NibabelIO", res.merged_path)
    assert int(merged[0, 0, 0, 0]) == 1
    assert int(merged[0, 1, 1, 1]) in (39, 245)
    assert int(merged[0, 1, 1, 1]) != 284
