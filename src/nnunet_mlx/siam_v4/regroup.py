"""SIAM v4 label table loading and region regrouping (All_lab_* and Lobes_*).

Reproduces upstream ``SIAMpred.nn_prediction.regroup_regions`` and
``SIAMpred.slicer_scene.{all_lab_table,all_lab_prefix,check_one_gm}`` using the
pinned CSV tables from SIAM tag ``v0.4`` (``44c72643424f19cadc41885b7871830929d6bec9``)
without importing pandas, Torch, or TorchIO.
"""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import cast

import numpy as np
import numpy.typing as npt

from nnunet_mlx.errors import ContractError
from nnunet_mlx.plans import read_json_object
from nnunet_mlx.siam_v4 import CaseInputError
from nnunet_mlx.siam_v4.catalog import ModelSpec, check_one_gm, regroupable_regions
from nnunet_mlx.siam_v4.geometry import (
    load_label_nifti_xyz,
    place_label_on_target_grid,
    save_nifti_array,
)

LABELS_DIR = Path(__file__).resolve().parent / "labels"
ALL_LAB_TABLE_ASSN = "All_lab_AssN_remaps"
ALL_LAB_TABLE_ALLEN = "All_lab_Allen_remaps"

_TISSUE_GROUP_COLUMNS: tuple[str, ...] = (
    "targetReg_Name",
    "tissueRegion_Name",
    "tissueSynth_Name",
    "Stratified_Tissue_Region",
    "Name",
)


@dataclass(frozen=True, slots=True)
class LabelTable:
    """Parsed ``All_lab_*_remaps.csv`` lookup tables."""

    table_name: str
    name_to_label: Mapping[str, int]
    label_to_name: Mapping[int, str]
    name_to_lobe_name: Mapping[str, str]
    lobe_name_to_value: Mapping[str, int]
    tissue_to_first_label: Mapping[str, int]


def all_lab_table_name(region_models: Sequence[ModelSpec]) -> str:
    """Return ``All_lab_Allen_remaps`` when only ``GM_allen`` is regrouped, else AssN."""
    check_one_gm(region_models)
    gm = [model for model in region_models if model.tissue_label == "GM"]
    if gm and all(model.region_name == "GM_allen" for model in gm):
        return ALL_LAB_TABLE_ALLEN
    return ALL_LAB_TABLE_ASSN


def all_lab_prefix(region_models: Sequence[ModelSpec]) -> str:
    """Return ``All_lab_Allen_`` or ``All_lab_AssN_`` for the selected regions."""
    return (
        "All_lab_Allen_"
        if all_lab_table_name(region_models) == ALL_LAB_TABLE_ALLEN
        else "All_lab_AssN_"
    )


@lru_cache(maxsize=4)
def load_label_table(table_name: str) -> LabelTable:
    """Load and cache one pinned CSV table from ``siam_v4/labels``."""
    csv_path = LABELS_DIR / f"{table_name}.csv"
    if not csv_path.is_file():
        raise ContractError(f"missing SIAM v4 label table: {csv_path}")

    lobe_name_to_value: Mapping[str, int] = (
        {}
        if table_name == ALL_LAB_TABLE_ASSN
        else load_label_table(ALL_LAB_TABLE_ASSN).lobe_name_to_value
    )
    assn_lobes: dict[str, int] = {}
    name_to_label: dict[str, int] = {}
    label_to_name: dict[int, str] = {}
    name_to_lobe_name: dict[str, str] = {}
    tissue_mins: dict[str, dict[str, int]] = {col: {} for col in _TISSUE_GROUP_COLUMNS}

    with csv_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            label = int(row["label"])
            name = row["Name"]
            name_to_label[name] = label
            label_to_name[label] = name
            lobe_val = row.get("Lobes", "").strip()
            lobe_name = row.get("Lobes_Name", "").strip()
            if lobe_val and lobe_name:
                name_to_lobe_name[name] = lobe_name
                if table_name == ALL_LAB_TABLE_ASSN:
                    assn_lobes[lobe_name] = int(float(lobe_val))
            if label > 0:
                for col in _TISSUE_GROUP_COLUMNS:
                    group_val = row.get(col, "").strip()
                    if group_val:
                        prev = tissue_mins[col].get(group_val)
                        if prev is None or label < prev:
                            tissue_mins[col][group_val] = label

    tissue_to_first: dict[str, int] = {}
    for col in _TISSUE_GROUP_COLUMNS:
        for group_name, min_label in tissue_mins[col].items():
            tissue_to_first.setdefault(group_name, min_label)

    resolved_lobes = (
        MappingProxyType(assn_lobes)
        if table_name == ALL_LAB_TABLE_ASSN
        else lobe_name_to_value
    )
    return LabelTable(
        table_name=table_name,
        name_to_label=MappingProxyType(name_to_label),
        label_to_name=MappingProxyType(label_to_name),
        name_to_lobe_name=MappingProxyType(name_to_lobe_name),
        lobe_name_to_value=resolved_lobes,
        tissue_to_first_label=MappingProxyType(tissue_to_first),
    )


def _remap_array(
    values: npt.NDArray[np.int16],
    mapping: Mapping[int, int],
) -> npt.NDArray[np.int16]:
    """Remap discrete non-negative integer labels according to ``mapping``."""
    if not mapping or values.size == 0:
        return np.ascontiguousarray(values, dtype=np.int16)
    min_val = int(values.min())
    if min_val < 0:
        raise ContractError(f"SIAM v4 label array contains negative label {min_val}")
    max_src = max(int(values.max()), max(mapping))
    lut = np.arange(max_src + 1, dtype=np.int16)
    for src_val, dst_val in mapping.items():
        if 0 <= src_val <= max_src:
            lut[src_val] = np.int16(dst_val)
    return np.ascontiguousarray(lut[values], dtype=np.int16)


def _read_dataset_labels(dataset_json_path: Path) -> dict[str, int]:
    payload = read_json_object(dataset_json_path)
    raw = payload.get("labels")
    if not isinstance(raw, dict):
        raise ContractError(f"dataset.json lacks labels mapping: {dataset_json_path}")
    labels: dict[str, int] = {}
    for key, val in cast(dict[object, object], raw).items():
        if isinstance(key, str) and isinstance(val, int) and not isinstance(val, bool):
            labels[key] = val
    return labels


@dataclass(frozen=True, slots=True)
class RegroupResult:
    """Paths and metadata produced by ``regroup_case``."""

    merged_path: Path
    lobe_path: Path | None
    table_name: str
    merged_regions: tuple[str, ...]
    fallback_tissues: dict[str, int]


def regroup_case(
    *,
    tissue_seg_path: Path,
    tissue_dataset_json: Path,
    region_outputs: Mapping[str, tuple[ModelSpec, Path, Path]],
    requested_regions: Sequence[ModelSpec],
    output_dir: Path,
    output_basename: str,
    overwrite: bool = False,
) -> RegroupResult:
    """Merge the tissue segmentation and requested sub-region predictions into ``All_lab_*``.

    Matches upstream ``SIAMpred.nn_prediction.regroup_regions``:
      - Rejects selecting both ``GM_AssN`` and ``GM_allen`` together.
      - Merges ONLY regions present in ``requested_regions`` (and excludes
        ``Lesion``, whose directory ``reg_Lesion`` has no ``tissue_label`` and
        whose binary ``lesion`` label is kept separate).
      - Remaps each region's local IDs through its ``dataset.json`` label names
        into the pinned CSV table (``All_lab_Allen_remaps.csv`` for ``GM_allen``,
        ``All_lab_AssN_remaps.csv`` otherwise).
      - Emits ``Lobes_GMAllen_*`` or ``Lobes_GMAssN_*`` when a GM region is merged.
      - Assigns tissues without a merged sub-region prediction (including skipped
        tiny regions) to the first final label of that tissue in the selected CSV.
    """
    check_one_gm(requested_regions)
    # Upstream regroup_regions excludes reg_Lesion (binary lesion stays separate).
    regroupable = list(regroupable_regions(requested_regions))
    if not regroupable:
        raise ContractError(
            "regroup_regions=True requires at least one sub-region with a tissue label "
            "(Lesion stays separate)"
        )
    table_name = all_lab_table_name(regroupable)
    prefix = all_lab_prefix(regroupable)
    table = load_label_table(table_name)

    fn_out = output_basename.removeprefix("pred_")
    merged_path = output_dir / f"{prefix}{fn_out}"
    if (merged_path.exists() or merged_path.is_symlink()) and not overwrite:
        raise CaseInputError(f"regrouped output already exists: {merged_path}")

    tissue_xyz, tissue_affine = load_label_nifti_xyz(tissue_seg_path)
    tissue_shape = (int(tissue_xyz.shape[0]), int(tissue_xyz.shape[1]), int(tissue_xyz.shape[2]))
    dic_lab_tissue = _read_dataset_labels(tissue_dataset_json)

    merged = np.zeros(tissue_shape, dtype=np.int16)
    merged_region_names: list[str] = []
    lobe_path: Path | None = None

    for spec in regroupable:
        entry = region_outputs.get(spec.key)
        if entry is None:
            # Tiny/missing region skipped during subregion prediction -> falls back to tissue ID.
            continue
        _, reg_seg_path, reg_dataset_json = entry
        reg_labels = _read_dataset_labels(reg_dataset_json)
        reg_xyz, reg_affine = load_label_nifti_xyz(reg_seg_path)
        on_grid = place_label_on_target_grid(reg_xyz, reg_affine, tissue_shape, tissue_affine)
        try:
            remap_dict = {
                local_id: table.name_to_label[name] for name, local_id in reg_labels.items()
            }
        except KeyError as error:
            raise ContractError(
                f"label {error.args[0]!r} in {reg_dataset_json} is missing from {table.table_name}"
            ) from error
        remapped = _remap_array(on_grid, remap_dict)
        nonzero = remapped != 0
        merged[nonzero] = remapped[nonzero]
        if spec.tissue_label is not None:
            dic_lab_tissue.pop(spec.tissue_label, None)
        merged_region_names.append(spec.region_name or spec.key)

        if spec.tissue_label == "GM":
            lobe_prefix = "Lobes_GMAllen_" if spec.region_name == "GM_allen" else "Lobes_GMAssN_"
            candidate_lobe = output_dir / f"{lobe_prefix}{fn_out}"
            if (candidate_lobe.exists() or candidate_lobe.is_symlink()) and not overwrite:
                raise CaseInputError(f"lobe output already exists: {candidate_lobe}")
            try:
                lobe_remap = {
                    local_id: table.lobe_name_to_value[table.name_to_lobe_name[name]]
                    for name, local_id in reg_labels.items()
                }
            except KeyError as error:
                raise ContractError(
                    f"lobe mapping for label {error.args[0]!r} in {reg_dataset_json} "
                    f"is missing from {table.table_name}"
                ) from error
            lobe_arr = _remap_array(on_grid, lobe_remap)
            save_nifti_array(lobe_arr, tissue_affine, candidate_lobe)
            lobe_path = candidate_lobe

    dic_lab_tissue.pop("background", None)
    fallback_tissues: dict[str, int] = {}
    for tissue_name, tissue_val in dic_lab_tissue.items():
        final_val = table.tissue_to_first_label.get(tissue_name)
        if final_val is None:
            continue
        fallback_tissues[tissue_name] = final_val
        merged[(tissue_xyz == tissue_val) & (merged == 0)] = np.int16(final_val)

    save_nifti_array(merged, tissue_affine, merged_path)
    return RegroupResult(
        merged_path=merged_path,
        lobe_path=lobe_path,
        table_name=table_name,
        merged_regions=tuple(merged_region_names),
        fallback_tissues=fallback_tissues,
    )
