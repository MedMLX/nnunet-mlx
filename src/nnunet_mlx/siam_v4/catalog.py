"""Pinned SIAM v4 upstream catalog, region selection, and selective file planning.

Matches upstream SIAM tag ``v0.4`` (commit ``44c72643424f19cadc41885b7871830929d6bec9``) and
Hugging Face ``RomainValabregue/siam-model-v04`` revision
``e8f482dbae230d2b7276cfd1f9ec5942cb6ab781``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

from nnunet_mlx.errors import ContractError

UPSTREAM_SIAM_REPO = "https://github.com/romainVala/SIAM"
UPSTREAM_SIAM_COMMIT = "44c72643424f19cadc41885b7871830929d6bec9"
UPSTREAM_NNUNET_COMMIT = "9920db74331c3a8a6813357c9ba4fde5e5104998"
HF_REPO = "RomainValabregue/siam-model-v04"
HF_REVISION = "e8f482dbae230d2b7276cfd1f9ec5942cb6ab781"
HF_CONFIG_FILE = "config.json"

OUT_PREFIX = "siamV04"
LOWRES_SUFFIX = "_res1mm_"
REGION_TRAINER = "nnUNetTrainerNoDA__nnUNetResEncUNetLPlans__3d_fullres"
TISSUE_TRAINER_LOWRES = "nnUNetTrainerNoDA__nnUNetResEncUNetLPlans__3d_lowres"
TISSUE_TRAINER_CASCADE = "nnUNetTrainerNoDA__nnUNetResEncUNetLPlans__3d_cascade_fullres"

# Tissue label vocabulary of Dataset782_Ano4DS_vAllen_nolesP2 (1 mm & 0.5 mm cascade).
TISSUE_LABELS: dict[int, str] = {
    0: "background",
    1: "GM",
    2: "Thal",
    3: "deep_nuclei",
    4: "WM",
    5: "Cereb",
    6: "CSF",
    7: "Skull",
    8: "Head",
}

REGION_ALIASES: dict[str, str] = {
    "GM_vascular": "GM_AssN",
}

# Canonical public region names shown to users, in upstream sorted order.
AVAILABLE_REGIONS: tuple[str, ...] = (
    "CSF",
    "GM_allen",
    "GM_AssN",
    "Cereb",
    "Skull",
    "Head",
    "deep_nuclei",
    "Thal",
    "WM",
    "Lesion",
)


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """One pinned nnU-Net model folder inside ``RomainValabregue/siam-model-v04``."""

    key: str
    rel_dir: str
    dataset_name: str
    configuration: str
    folds: tuple[int, ...]
    spacing_mm: tuple[float, float, float]
    region_name: str | None = None
    tissue_label: str | None = None
    output_subdir: str | None = None
    pool_level: int = 0
    is_cascade_stage2: bool = False
    force_no_background: bool = False

    def selected_folds(self, nb_fold: int) -> tuple[int, ...]:
        """Return the first ``nb_fold`` folds, or all folds when ``nb_fold == 0``."""
        if nb_fold < 0:
            raise ContractError(f"nb_fold must be >= 0, got {nb_fold}")
        if nb_fold == 0:
            return self.folds
        return self.folds[:nb_fold]

    def repo_files(self, nb_fold: int = 0) -> tuple[str, ...]:
        """Return the exact HF repository paths required to run this model."""
        prefix = self.rel_dir.rstrip("/")
        files = [f"{prefix}/dataset.json", f"{prefix}/plans.json"]
        for fold in self.selected_folds(nb_fold):
            files.append(f"{prefix}/fold_{fold}/checkpoint_final.safetensors")
        return tuple(files)


TISSUE_LOWRES = ModelSpec(
    key="tissue_lowres",
    rel_dir=f"Dataset782_Ano4DS_vAllen_nolesP2/{TISSUE_TRAINER_LOWRES}",
    dataset_name="Dataset782_Ano4DS_vAllen_nolesP2",
    configuration="3d_lowres",
    folds=(0, 1, 2, 3, 4),
    spacing_mm=(1.0, 1.0, 1.0),
)

TISSUE_CASCADE_FULLRES = ModelSpec(
    key="tissue_cascade_fullres",
    rel_dir=f"Dataset782_Ano4DS_vAllen_nolesP2/{TISSUE_TRAINER_CASCADE}",
    dataset_name="Dataset782_Ano4DS_vAllen_nolesP2",
    configuration="3d_cascade_fullres",
    folds=(0, 1, 2, 3, 4),
    spacing_mm=(0.5, 0.5, 0.5),
    is_cascade_stage2=True,
)

REGION_MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        key="CSF_P2",
        rel_dir=f"regions/Dataset7823_reg_CSF_vascular_P2/{REGION_TRAINER}",
        dataset_name="Dataset7823_reg_CSF_vascular_P2",
        configuration="3d_fullres",
        folds=(0, 1, 2),
        spacing_mm=(0.5, 0.5, 0.5),
        region_name="CSF",
        tissue_label="CSF",
        output_subdir="reg_CSF",
        pool_level=2,
        force_no_background=True,
    ),
    ModelSpec(
        key="GM_allen_P4",
        rel_dir=f"regions/Dataset7824_reg_GM_allen_P4/{REGION_TRAINER}",
        dataset_name="Dataset7824_reg_GM_allen_P4",
        configuration="3d_fullres",
        folds=(0, 1, 2),
        spacing_mm=(1.0, 1.0, 1.0),
        region_name="GM_allen",
        tissue_label="GM",
        output_subdir="reg_GM_Allen",
        pool_level=4,
        force_no_background=True,
    ),
    ModelSpec(
        key="GM_vascular_P4",
        rel_dir=f"regions/Dataset7825_reg_GM_vascular_P4/{REGION_TRAINER}",
        dataset_name="Dataset7825_reg_GM_vascular_P4",
        configuration="3d_fullres",
        folds=(0, 1, 2),
        spacing_mm=(1.0, 1.0, 1.0),
        region_name="GM_AssN",
        tissue_label="GM",
        output_subdir="reg_GM_AssN",
        pool_level=4,
        force_no_background=True,
    ),
    ModelSpec(
        key="CSF_P4",
        rel_dir=f"regions/Dataset7826_reg_CSF_vascular_P4/{REGION_TRAINER}",
        dataset_name="Dataset7823_reg_CSF_vascular_P2",
        configuration="3d_lowres",
        folds=(0, 1, 2, 3, 4),
        spacing_mm=(1.0, 1.0, 1.0),
        region_name="CSF",
        tissue_label="CSF",
        output_subdir="reg_CSF",
        pool_level=4,
        force_no_background=True,
    ),
    ModelSpec(
        key="Cereb_P4",
        rel_dir=f"regions/Dataset7827_reg_Cereb_vascular_P4/{REGION_TRAINER}",
        dataset_name="Dataset7827_reg_Cereb_vascular_P4",
        configuration="3d_fullres",
        folds=(0, 1, 2),
        spacing_mm=(1.0, 1.0, 1.0),
        region_name="Cereb",
        tissue_label="Cereb",
        output_subdir="reg_Cereb",
        pool_level=4,
        force_no_background=True,
    ),
    ModelSpec(
        key="Skull_P4",
        rel_dir=f"regions/Dataset7828_reg_Skull_vascular_P4/{REGION_TRAINER}",
        dataset_name="Dataset7828_reg_Skull_vascular_P4",
        configuration="3d_fullres",
        folds=(0, 1, 2),
        spacing_mm=(1.0, 1.0, 1.0),
        region_name="Skull",
        tissue_label="Skull",
        output_subdir="reg_Skull",
        pool_level=4,
        force_no_background=True,
    ),
    ModelSpec(
        key="Head_P4",
        rel_dir=f"regions/Dataset7831_reg_Head_vascular_P4/{REGION_TRAINER}",
        dataset_name="Dataset7831_reg_Head_vascular_P4",
        configuration="3d_fullres",
        folds=(0, 1, 2, 3, 4),
        spacing_mm=(1.0, 1.0, 1.0),
        region_name="Head",
        tissue_label="Head",
        output_subdir="reg_Head",
        pool_level=4,
        force_no_background=True,
    ),
    ModelSpec(
        key="Head_P2",
        rel_dir=f"regions/Dataset7832_reg_Head_vascular_P2/{REGION_TRAINER}",
        dataset_name="Dataset7832_reg_Head_vascular_P2",
        configuration="3d_fullres",
        folds=(0, 1, 2),
        spacing_mm=(0.5, 0.5, 0.5),
        region_name="Head",
        tissue_label="Head",
        output_subdir="reg_Head",
        pool_level=2,
        force_no_background=True,
    ),
    ModelSpec(
        key="deep_nuclei_P2",
        rel_dir=f"regions/Dataset7833_reg_deep_nuclei_vascular_P2/{REGION_TRAINER}",
        dataset_name="Dataset7833_reg_deep_nuclei_vascular_P2",
        configuration="3d_fullres",
        folds=(0, 1, 2),
        spacing_mm=(0.5, 0.5, 0.5),
        region_name="deep_nuclei",
        tissue_label="deep_nuclei",
        output_subdir="reg_deep_nuclei",
        pool_level=2,
        force_no_background=True,
    ),
    ModelSpec(
        key="deep_nuclei_P4",
        rel_dir=f"regions/Dataset7834_reg_deep_nuclei_vascular_P4/{REGION_TRAINER}",
        dataset_name="Dataset7833_reg_deep_nuclei_vascular_P2",
        configuration="3d_lowres",
        folds=(0, 1, 2, 3, 4),
        spacing_mm=(1.0, 1.0, 1.0),
        region_name="deep_nuclei",
        tissue_label="deep_nuclei",
        output_subdir="reg_deep_nuclei",
        pool_level=4,
        force_no_background=True,
    ),
    ModelSpec(
        key="Thal_P4",
        rel_dir=f"regions/Dataset7835_reg_Thal_vascular_P4/{REGION_TRAINER}",
        dataset_name="Dataset7835_reg_Thal_vascular_P4",
        configuration="3d_fullres",
        folds=(0, 1, 2),
        spacing_mm=(1.0, 1.0, 1.0),
        region_name="Thal",
        tissue_label="Thal",
        output_subdir="reg_Thal",
        pool_level=4,
        force_no_background=True,
    ),
    ModelSpec(
        key="WM_P4",
        rel_dir=f"regions/Dataset7837_reg_WM_vascular_P4/{REGION_TRAINER}",
        dataset_name="Dataset7837_reg_WM_vascular_P4",
        configuration="3d_fullres",
        folds=(0, 1, 2),
        spacing_mm=(1.0, 1.0, 1.0),
        region_name="WM",
        tissue_label="WM",
        output_subdir="reg_WM",
        pool_level=4,
        force_no_background=True,
    ),
    ModelSpec(
        key="Lesion_P2",
        rel_dir=f"regions/Dataset786_Lesion_P2/{REGION_TRAINER}",
        dataset_name="Dataset786_Ano4DS_LesP2",
        configuration="3d_fullres",
        folds=(0, 1, 2),
        spacing_mm=(0.5, 0.5, 0.5),
        region_name="Lesion",
        tissue_label=None,
        output_subdir="reg_Lesion",
        pool_level=2,
        force_no_background=False,
    ),
)

ALL_MODELS: tuple[ModelSpec, ...] = (TISSUE_LOWRES, TISSUE_CASCADE_FULLRES, *REGION_MODELS)


@dataclass(frozen=True, slots=True)
class ModelPlan:
    """Resolved tissue and sub-region models for one SIAM v4 run."""

    lowres: bool
    tissue_models: tuple[ModelSpec, ...]
    region_models: tuple[ModelSpec, ...]
    nb_fold: int

    @property
    def final_tissue_model(self) -> ModelSpec:
        """Return the final tissue model (1 mm with ``lowres``, 0.5 mm otherwise)."""
        return self.tissue_models[-1]

    @property
    def all_models(self) -> tuple[ModelSpec, ...]:
        """Return every model executed by this plan, in execution order."""
        return (*self.tissue_models, *self.region_models)

    @property
    def output_prefix(self) -> str:
        """Return the resolution-distinct output prefix (``siamV04_res1mm_`` or ``siamV04``)."""
        return f"{OUT_PREFIX}{LOWRES_SUFFIX}" if self.lowres else OUT_PREFIX

    def required_repo_files(self) -> tuple[str, ...]:
        """Return the minimal set of HF files needed for this plan."""
        files: list[str] = [HF_CONFIG_FILE]
        seen: set[str] = {HF_CONFIG_FILE}
        for model in self.all_models:
            for item in model.repo_files(self.nb_fold):
                if item not in seen:
                    seen.add(item)
                    files.append(item)
        return tuple(files)


def parse_regions(regions: str | Sequence[str] | None) -> tuple[str, ...] | None:
    """Parse ``regions`` as ``None`` (all), ``()`` (none), or a tuple of names.

    Matches upstream ``SIAMpred.paths.parse_region_list``: ``"all"`` or ``None``
    selects every region, ``"none"`` or an empty sequence selects no regions,
    and comma-separated strings or sequences of names select those regions.
    """
    if regions is None:
        return None
    raw_value = cast(object, regions)
    if isinstance(raw_value, str):
        raw = [part.strip() for part in raw_value.split(",") if part.strip()]
    elif isinstance(raw_value, Sequence):
        raw = [
            str(part).strip()
            for part in cast(Sequence[object], raw_value)
            if str(part).strip()
        ]
    else:
        raise ContractError("regions must be a string, sequence of region names, or None")
    if not raw:
        return ()
    lowered = [item.lower() for item in raw]
    if lowered == ["all"]:
        return None
    if lowered == ["none"]:
        return ()
    return tuple(raw)


def _select_region_resolution(lowres: bool) -> dict[str, ModelSpec]:
    """Select one model per logical region: P2 (0.5 mm) by default, P4 (1 mm) with ``lowres``."""
    grouped: dict[str, list[ModelSpec]] = {}
    for model in REGION_MODELS:
        if model.region_name is None:
            raise ValueError(f"region model {model.key} lacks region_name")
        grouped.setdefault(model.region_name, []).append(model)
    selected: list[ModelSpec] = []
    for candidates in grouped.values():
        chosen = (
            max(candidates, key=lambda m: m.pool_level)
            if lowres
            else min(candidates, key=lambda m: m.pool_level)
        )
        selected.append(chosen)
    selected.sort(key=lambda m: m.rel_dir)
    return {m.region_name: m for m in selected if m.region_name is not None}


def regroupable_regions(region_models: Sequence[ModelSpec]) -> tuple[ModelSpec, ...]:
    """Return sub-regions that merge into ``All_lab_*`` (excludes ``Lesion``)."""
    return tuple(
        model
        for model in region_models
        if model.tissue_label is not None and model.output_subdir != "reg_Lesion"
    )


def check_one_gm(region_models: Sequence[ModelSpec]) -> None:
    """Reject regrouping when both ``GM_allen`` and ``GM_AssN`` (``GM_vascular``) are selected."""
    gm = [model for model in region_models if model.tissue_label == "GM"]
    has_allen = any(model.region_name == "GM_allen" for model in gm)
    has_assn = any(model.region_name != "GM_allen" for model in gm)
    if has_allen and has_assn:
        raise ContractError(
            "regroup_regions cannot merge both GM parcellations (GM_AssN and GM_allen); "
            "select only one GM atlas in regions"
        )


def resolve_model_plan(
    *,
    lowres: bool = False,
    regions: str | Sequence[str] | None = "none",
    nb_fold: int = 0,
    regroup_regions: bool = False,
) -> ModelPlan:
    """Resolve and validate the exact models and folds for one SIAM v4 request."""
    raw_nb_fold = cast(object, nb_fold)
    if isinstance(raw_nb_fold, bool) or not isinstance(raw_nb_fold, int) or raw_nb_fold < 0:
        raise ContractError(f"nb_fold must be a non-negative integer, got {nb_fold!r}")
    parsed = parse_regions(regions)
    available = _select_region_resolution(lowres=lowres)
    if parsed is None:
        chosen_regions = tuple(available.values())
    else:
        lookup: dict[str, ModelSpec] = {name.lower(): spec for name, spec in available.items()}
        for alias, target in REGION_ALIASES.items():
            if target in available:
                lookup[alias.lower()] = available[target]
        unknown = [name for name in parsed if name.lower() not in lookup]
        if unknown:
            raise ContractError(
                f"Unknown SIAM v4 region(s): {', '.join(unknown)}. "
                f"Available regions: {', '.join(AVAILABLE_REGIONS)}"
            )
        deduped: list[ModelSpec] = []
        seen_keys: set[str] = set()
        for name in parsed:
            spec = lookup[name.lower()]
            if spec.key not in seen_keys:
                seen_keys.add(spec.key)
                deduped.append(spec)
        chosen_regions = tuple(deduped)
    if regroup_regions:
        if not chosen_regions:
            raise ContractError(
                "regroup_regions=True requires at least one sub-region in regions (not 'none')"
            )
        if not regroupable_regions(chosen_regions):
            raise ContractError(
                "regroup_regions=True requires at least one sub-region with a tissue label "
                "(Lesion is kept separate and cannot be regrouped alone)"
            )
        check_one_gm(chosen_regions)
    tissue = (TISSUE_LOWRES,) if lowres else (TISSUE_LOWRES, TISSUE_CASCADE_FULLRES)
    return ModelPlan(
        lowres=lowres,
        tissue_models=tissue,
        region_models=chosen_regions,
        nb_fold=nb_fold,
    )
