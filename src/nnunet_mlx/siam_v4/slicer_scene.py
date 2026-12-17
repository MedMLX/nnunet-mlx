"""3D Slicer scenes (.mrml), color tables (.ctbl), and open_scene.py export for SIAM v4.

Reproduces upstream ``SIAMpred/slicer_scene.py`` from SIAM tag ``v0.4``
(``44c72643424f19cadc41885b7871830929d6bec9``) using pure Python stdlib and
bundled Apache-2.0 colormap tables.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast
from xml.sax.saxutils import quoteattr

from medmlx_core.files import write_atomic

from nnunet_mlx.errors import ContractError
from nnunet_mlx.plans import read_json_object
from nnunet_mlx.siam_v4.regroup import ALL_LAB_TABLE_ALLEN, ALL_LAB_TABLE_ASSN, LABELS_DIR

type ColorRGBA = tuple[int, int, int, int]

SCENE_DIR_NAME = "slicer_scene"
CTBL_SUFFIX = "_colormap1.ctbl"
CTBL_ALL_LAB = ALL_LAB_TABLE_ASSN + CTBL_SUFFIX
CTBL_LOBES = "vascular_Lobes" + CTBL_SUFFIX
CTBL_TISSUE = "tissue_V04" + CTBL_SUFFIX
CTBL_NAME_SOURCES: tuple[str, ...] = (
    CTBL_TISSUE,
    CTBL_ALL_LAB,
    ALL_LAB_TABLE_ALLEN + CTBL_SUFFIX,
    CTBL_LOBES,
)
LESION_COLOR: tuple[int, int, int] = (255, 0, 0)
GROUP_SOURCES: tuple[tuple[str, str], ...] = (
    (ALL_LAB_TABLE_ASSN + ".csv", "Lobes_Name"),
    (ALL_LAB_TABLE_ALLEN + ".csv", "Lobes_Name"),
)
GROUPS_FILE = "segment_groups.json"
OPEN_SCRIPT_NAME = "open_scene.py"
OPEN_SCRIPT_TEMPLATE = "open_scene.py.template"
REGION_ORDER: tuple[str, ...] = (
    "GM",
    "WM",
    "deep_nuclei",
    "Thal",
    "Cereb",
    "CSF",
    "Lesion",
    "Skull",
    "Head",
)


@dataclass(frozen=True, slots=True)
class SlicerSceneResult:
    """Paths written by ``write_slicer_scenes``."""

    scene_dir: Path
    all_region_scene_path: Path
    regrouped_scene_path: Path | None
    open_script_path: Path
    groups_path: Path


def read_ctbl(path: Path) -> list[tuple[int, str, ColorRGBA]]:
    """Read a 3D Slicer ``.ctbl`` file into ``(value, name, (R, G, B, A))`` entries."""
    entries: list[tuple[int, str, ColorRGBA]] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        parts = raw_line.split()
        if not parts or parts[0].startswith("#"):
            continue
        rgba = (int(parts[2]), int(parts[3]), int(parts[4]), int(parts[5]))
        entries.append((int(parts[0]), parts[1], rgba))
    return entries


def write_ctbl(entries: Sequence[tuple[int, str, ColorRGBA]], path: Path) -> None:
    """Atomically write ``(value, name, (R, G, B, A))`` entries as a Slicer color table."""
    lines: list[str] = []
    for value, name, rgba in sorted(entries, key=lambda item: item[0]):
        clean_name = str(name).replace(" ", "_")
        rgba_str = " ".join(str(int(channel)) for channel in rgba)
        lines.append(f"{int(value)} {clean_name} {rgba_str}")
    text = "\n".join(lines) + ("\n" if lines else "")
    write_atomic(path, lambda staged: staged.write_text(text, encoding="utf-8"))


def name_colors() -> dict[str, ColorRGBA]:
    """Build ``label_name -> (R, G, B, A)`` from the bundled ``.ctbl`` files."""
    colors: dict[str, ColorRGBA] = {}
    for fname in CTBL_NAME_SOURCES:
        fpath = LABELS_DIR / fname
        if fpath.is_file():
            for _, name, rgba in read_ctbl(fpath):
                colors.setdefault(name, rgba)
    return colors


def _fallback_color(name: str) -> ColorRGBA:
    if "lesion" in name.lower():
        return (LESION_COLOR[0], LESION_COLOR[1], LESION_COLOR[2], 255)
    digest = hashlib.md5(name.encode("utf-8")).digest()
    return (64 + digest[0] % 192, 64 + digest[1] % 192, 64 + digest[2] % 192, 255)


def ctbl_from_labels(
    labels: Mapping[str, int],
    path: Path,
    colors: Mapping[str, ColorRGBA] | None = None,
) -> None:
    """Write a Slicer color table from a ``dataset.json`` labels mapping."""
    resolved_colors = name_colors() if colors is None else colors
    entries: list[tuple[int, str, ColorRGBA]] = []
    for raw_name, value in labels.items():
        if isinstance(value, bool):
            continue
        clean_name = str(raw_name).replace(" ", "_")
        if value == 0:
            entries.append((0, clean_name, (0, 0, 0, 0)))
        else:
            rgba = resolved_colors.get(clean_name) or _fallback_color(clean_name)
            entries.append((value, clean_name, rgba))
    write_ctbl(entries, path)


def _dataset_labels(path: Path) -> dict[str, int] | None:
    ds_path = path / "dataset.json" if path.is_dir() else path
    if not ds_path.is_file():
        return None
    raw = read_json_object(ds_path).get("labels")
    if not isinstance(raw, dict):
        return None
    return {
        key: val
        for key, val in cast(dict[object, object], raw).items()
        if isinstance(key, str) and isinstance(val, int) and not isinstance(val, bool)
    }


def _strip_side(name: str) -> str:
    return name[2:] if name[:2] in ("L_", "R_") else name


def segment_groups() -> dict[str, str]:
    """Build ``{GM_label_without_side: lobe}`` from the bundled remap CSV tables."""
    groups: dict[str, str] = {}
    for csv_name, column in GROUP_SOURCES:
        csv_path = LABELS_DIR / csv_name
        with csv_path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                col_val = row.get(column, "")
                if row.get("targetReg_Name") == "GM" and col_val not in ("", "background"):
                    groups.setdefault(_strip_side(row["Name"]), _strip_side(col_val))
    return groups


def region_of_dir(region_dir: str | Path) -> str:
    """Infer tissue family name from a sub-region output folder name."""
    name = Path(region_dir).name.removeprefix("pred_").removeprefix("reg_")
    for region in ("deep_nuclei", "GM", "WM", "CSF", "Cereb", "Thal", "Head", "Skull", "Lesion"):
        if name.startswith(region):
            return region
    return name.split("_")[0]


def scene_all_lab_table(region_dirs: Sequence[Path]) -> str:
    """Select the ``All_lab`` table name for Slicer colormaps without rejecting dual GM dirs."""
    gm = [d.name for d in region_dirs if region_of_dir(d) == "GM"]
    if gm and all("allen" in name.lower() for name in gm):
        return ALL_LAB_TABLE_ALLEN
    return ALL_LAB_TABLE_ASSN


def _ref(**roles: str | None) -> str:
    return "".join(f"{role}:{node_id};" for role, node_id in roles.items() if node_id)


def _strip_nii_ext(path: Path) -> str:
    name = path.name
    lower = name.lower()
    for ext in (".nii.gz", ".nii", ".ctbl", ".mrml"):
        if lower.endswith(ext):
            return name[: -len(ext)]
    return name


def _files_byte_identical(first: Path, second: Path) -> bool:
    """Return whether two existing regular files have identical sizes and byte contents."""
    try:
        if first.stat().st_size != second.stat().st_size:
            return False
        with first.open("rb") as handle_a, second.open("rb") as handle_b:
            while True:
                chunk_a = handle_a.read(1 << 20)
                chunk_b = handle_b.read(1 << 20)
                if chunk_a != chunk_b:
                    return False
                if not chunk_a:
                    return True
    except OSError:
        return False


def validate_slicer_scene_destinations(
    *,
    image_path: Path,
    tissue_seg_path: Path,
    output_dir: Path,
    expect_regrouped: bool,
    scene_dir: Path | None = None,
    overwrite: bool = False,
) -> tuple[Path, Path, Path | None, Path, Path, bool]:
    """Validate Slicer scene destinations and determine whether ``scene_image_path`` is reused.

    Returns ``(target_dir, all_region_scene_path, regrouped_scene_path,
    stale_regroup_scene_path, scene_image_path, reuse_scene_image)``.
    """
    target_dir = output_dir / SCENE_DIR_NAME if scene_dir is None else scene_dir
    name = _strip_nii_ext(tissue_seg_path)
    all_region_scene_path = target_dir / f"{name}_all_region.mrml"
    stale_regroup_scene_path = target_dir / f"{name}.mrml"
    regrouped_scene_path: Path | None = stale_regroup_scene_path if expect_regrouped else None
    scene_image_path = target_dir / image_path.name

    same_dir_entry = (
        os.path.realpath(scene_image_path.parent) == os.path.realpath(image_path.parent)
        and scene_image_path.name == image_path.name
    )
    if same_dir_entry and image_path.is_symlink():
        raise ContractError(
            f"Slicer scene image destination cannot clobber input symlink: {scene_image_path}"
        )
    already_in_scene_dir = same_dir_entry and not image_path.is_symlink()
    if not already_in_scene_dir and (
        scene_image_path.resolve() == image_path.resolve()
        or (
            scene_image_path.exists()
            and image_path.exists()
            and os.path.samefile(scene_image_path, image_path)
        )
    ):
        raise ContractError(
            f"Slicer scene image destination must differ from input image: {scene_image_path}"
        )

    reuse_scene_image = already_in_scene_dir
    if not overwrite:
        mrml_existing = [
            path
            for path in (all_region_scene_path, regrouped_scene_path)
            if path is not None and (path.exists() or path.is_symlink())
        ]
        if mrml_existing:
            raise ContractError(
                f"Slicer scene outputs already exist: {mrml_existing[0]}; pass overwrite=True"
            )
        if not already_in_scene_dir and (
            scene_image_path.exists() or scene_image_path.is_symlink()
        ):
            if (
                not scene_image_path.is_symlink()
                and scene_image_path.is_file()
                and _files_byte_identical(scene_image_path, image_path)
            ):
                reuse_scene_image = True
            else:
                raise ContractError(
                    f"Slicer scene outputs already exist: {scene_image_path}; pass overwrite=True"
                )
    return (
        target_dir,
        all_region_scene_path,
        regrouped_scene_path,
        stale_regroup_scene_path,
        scene_image_path,
        reuse_scene_image,
    )


def write_mrml(
    scene_path: Path,
    image_file: Path,
    *,
    labelmaps: Sequence[tuple[Path, str, Path | None]] = (),
    segmentations: Sequence[tuple[Path, str, Path | None, tuple[str, ...], bool]] = (),
    shown_label: int | None = None,
    subject: str | None = None,
    label_opacity: float = 0.6,
    preferred_3d: str = "Closed surface",
) -> None:
    """Write a 3D Slicer MRML scene referencing volumes and colormaps via relative paths."""
    # Resolve directory symlinks (such as macOS /var -> /private/var) on the parent
    # directory only, preserving symlinked file stems so Slicer recognizes .nii.gz.
    scene_dir = os.path.realpath(scene_path.parent)

    def rel(target: Path) -> str:
        target_in_real_parent = os.path.join(os.path.realpath(target.parent), target.name)
        return os.path.relpath(target_in_real_parent, scene_dir)

    lines: list[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<MRML version="Slicer4.4.0" userTags="">',
    ]

    def add_node(tag: str, **atts: object) -> None:
        attrs = " ".join(f"{key}={quoteattr(str(val))}" for key, val in atts.items())
        lines.append(f" <{tag} {attrs} />")

    ctbl_ids: dict[Path, str] = {}
    for ctbl in [entry[2] for entry in labelmaps] + [entry[2] for entry in segmentations]:
        if ctbl is not None and ctbl not in ctbl_ids:
            idx = len(ctbl_ids) + 1
            ctbl_ids[ctbl] = f"vtkMRMLColorTableNode{idx}"
            add_node(
                "ColorTableStorage",
                id=f"vtkMRMLColorTableStorageNode{idx}",
                name=f"ColorTableStorage{idx}",
                fileName=rel(ctbl),
            )
            add_node(
                "ColorTable",
                id=ctbl_ids[ctbl],
                name=_strip_nii_ext(ctbl),
                type="14",
                references=_ref(storage=f"vtkMRMLColorTableStorageNode{idx}"),
            )

    add_node(
        "VolumeArchetypeStorage",
        id="vtkMRMLVolumeArchetypeStorageNode1",
        name="VolumeArchetypeStorage1",
        fileName=rel(image_file),
        useCompression="1",
    )
    add_node(
        "VolumeDisplay",
        id="vtkMRMLScalarVolumeDisplayNode1",
        name="VolumeDisplay1",
        colorNodeID="vtkMRMLColorTableNodeGrey",
        autoWindowLevel="1",
        interpolate="1",
    )
    add_node(
        "Volume",
        id="vtkMRMLScalarVolumeNode1",
        name=_strip_nii_ext(image_file),
        references=_ref(
            display="vtkMRMLScalarVolumeDisplayNode1",
            storage="vtkMRMLVolumeArchetypeStorageNode1",
        ),
    )

    label_ids: list[str] = []
    for idx, (fnii, node_name, ctbl) in enumerate(labelmaps, start=1):
        sid = f"vtkMRMLVolumeArchetypeStorageNode{idx + 1}"
        did = f"vtkMRMLLabelMapVolumeDisplayNode{idx}"
        vid = f"vtkMRMLLabelMapVolumeNode{idx}"
        add_node(
            "VolumeArchetypeStorage",
            id=sid,
            name=f"VolumeArchetypeStorage{idx + 1}",
            fileName=rel(fnii),
            useCompression="1",
        )
        color_id = (
            ctbl_ids.get(ctbl, "vtkMRMLColorTableNodeLabels")
            if ctbl is not None
            else "vtkMRMLColorTableNodeLabels"
        )
        add_node(
            "LabelMapVolumeDisplay",
            id=did,
            name=f"LabelMapVolumeDisplay{idx}",
            colorNodeID=color_id,
        )
        add_node(
            "LabelMapVolume",
            id=vid,
            name=node_name or _strip_nii_ext(fnii),
            references=_ref(display=did, storage=sid),
        )
        label_ids.append(vid)

    seg_ids: list[str] = []
    for idx, (fnii, node_name, ctbl, seg_folders, visible) in enumerate(segmentations, start=1):
        sid = f"vtkMRMLSegmentationStorageNode{idx}"
        did = f"vtkMRMLSegmentationDisplayNode{idx}"
        nid = f"vtkMRMLSegmentationNode{idx}"
        add_node(
            "SegmentationStorage",
            id=sid,
            name=f"SegmentationStorage{idx}",
            fileName=rel(fnii),
            useCompression="1",
        )
        is_vis = visible or bool(seg_folders)
        add_node(
            "SegmentationDisplay",
            id=did,
            name=f"SegmentationDisplay{idx}",
            visibility="true" if is_vis else "false",
            visibility2D="true",
            visibility3D="true",
            PreferredDisplayRepresentationName2D="Binary labelmap",
            PreferredDisplayRepresentationName3D=preferred_3d,
            Visibility2DFill="false",
            Visibility2DOutline="true",
            Opacity3D="1",
        )
        conv_ctbl = ctbl_ids.get(ctbl) if ctbl is not None else None
        add_node(
            "Segmentation",
            id=nid,
            name=node_name,
            references=_ref(display=did, storage=sid, labelmapConversionColorTableNode=conv_ctbl),
        )
        seg_ids.append(nid)

    active_label = label_ids[shown_label] if (shown_label is not None and label_ids) else None
    add_node(
        "Selection",
        id="vtkMRMLSelectionNodeSingleton",
        name="Selection",
        singletonTag="Singleton",
        references=_ref(activeVolume="vtkMRMLScalarVolumeNode1", activeLabelVolume=active_label),
    )
    for view in ("Red", "Yellow", "Green"):
        add_node(
            "SliceComposite",
            id=f"vtkMRMLSliceCompositeNode{view}",
            name=f"SliceComposite{view}",
            layoutName=view,
            labelOpacity=f"{label_opacity:g}",
            references=_ref(backgroundVolume="vtkMRMLScalarVolumeNode1", labelVolume=active_label),
        )
    if segmentations:
        add_node(
            "Layout",
            id="vtkMRMLLayoutNodevtkMRMLLayoutNode",
            name="Layout",
            singletonTag="vtkMRMLLayoutNode",
            currentViewArrangement="1",
        )

    items: list[tuple[int, int, dict[str, str]]] = []
    folder_ids: dict[tuple[str, ...], int] = {}

    def add_item(parent: int, **atts: str) -> int:
        items.append((len(items) + 1, parent, dict(atts)))
        return len(items)

    scene_item = add_item(0, name="Scene", type="", attributes="Level^Scene|")
    subject_item = add_item(
        scene_item,
        name=subject or _strip_nii_ext(scene_path),
        type="Folder",
        attributes="Level^Folder|",
    )
    add_item(subject_item, dataNode="vtkMRMLScalarVolumeNode1", type="Volumes")
    for vid in label_ids:
        add_item(subject_item, dataNode=vid, type="LabelMaps")
    for nid, seg in zip(seg_ids, segmentations, strict=True):
        parent = subject_item
        folders = seg[3]
        for depth in range(len(folders)):
            key = tuple(folders[: depth + 1])
            if key not in folder_ids:
                fid = f"vtkMRMLFolderDisplayNode{len(folder_ids) + 1}"
                fvis = any(
                    sg[4] and tuple(sg[3][: len(key)]) == key for sg in segmentations
                )
                add_node(
                    "FolderDisplay",
                    id=fid,
                    name=key[-1],
                    hideFromEditors="false",
                    visibility="true" if fvis else "false",
                )
                folder_ids[key] = add_item(
                    parent,
                    dataNode=fid,
                    type="Folder",
                    attributes="Level^Folder|",
                )
            parent = folder_ids[key]
        add_item(parent, dataNode=nid, type="Segmentations")

    lines.append(
        ' <SubjectHierarchy id="vtkMRMLSubjectHierarchyNode1" name="SubjectHierarchy" '
        'attributes="SubjectHierarchyVersion:2">'
    )
    for iid, parent, atts in items:
        expanded = "true" if iid <= subject_item or atts.get("type") == "Folder" else "false"
        extra = " ".join(f"{key}={quoteattr(str(val))}" for key, val in atts.items())
        lines.append(
            f'  <SubjectHierarchyItem id="{iid}" {extra} parent="{parent}" '
            f'expanded="{expanded}"></SubjectHierarchyItem>'
        )
    lines.append(" </SubjectHierarchy>")
    lines.append("</MRML>")
    text = "\n".join(lines) + "\n"
    write_atomic(scene_path, lambda staged: staged.write_text(text, encoding="utf-8"))


def write_slicer_scenes(
    *,
    image_path: Path,
    tissue_seg_path: Path,
    output_dir: Path,
    region_files: Sequence[Path],
    regroup_merged_path: Path | None = None,
    regroup_lobe_path: Path | None = None,
    regroup_table_name: str | None = None,
    tissue_dataset_json: Path | None = None,
    region_dataset_jsons: Mapping[Path, Path] | None = None,
    scene_dir: Path | None = None,
    visible_regions: tuple[str, ...] = ("GM",),
    overwrite: bool = False,
) -> SlicerSceneResult:
    """Write 3D Slicer scenes, color tables, lobe groups, and ``open_scene.py``."""
    (
        target_dir,
        all_region_scene_path,
        regrouped_scene_path,
        stale_regroup_scene_path,
        scene_image_path,
        reuse_scene_image,
    ) = validate_slicer_scene_destinations(
        image_path=image_path,
        tissue_seg_path=tissue_seg_path,
        output_dir=output_dir,
        expect_regrouped=regroup_merged_path is not None,
        scene_dir=scene_dir,
        overwrite=overwrite,
    )
    name = _strip_nii_ext(tissue_seg_path)

    sorted_region_files = sorted(
        region_files,
        key=lambda f: (
            (
                REGION_ORDER.index(region_of_dir(f.parent))
                if region_of_dir(f.parent) in REGION_ORDER
                else 99
            ),
            str(f.parent),
        ),
    )
    region_dirs = [f.parent for f in sorted_region_files]

    target_dir.mkdir(parents=True, exist_ok=True)
    if (
        overwrite
        and regrouped_scene_path is None
        and stale_regroup_scene_path.exists()
        and not stale_regroup_scene_path.is_symlink()
    ):
        stale_regroup_scene_path.unlink()

    # Copy the background volume into slicer_scene/ so scenes survive temporary DICOM
    # inputs and symlinked cache blobs with extensionless targets.
    if not reuse_scene_image:
        write_atomic(
            scene_image_path,
            lambda staged, src=image_path: shutil.copyfile(src, staged),
        )

    colors = name_colors()

    ctbl_all_name = (regroup_table_name or scene_all_lab_table(region_dirs)) + CTBL_SUFFIX
    ctbl_all = target_dir / ctbl_all_name
    ctbl_lobes = target_dir / CTBL_LOBES
    for src_name, dst_path in ((ctbl_all_name, ctbl_all), (CTBL_LOBES, ctbl_lobes)):
        src_bytes = (LABELS_DIR / src_name).read_bytes()
        write_atomic(dst_path, lambda staged, data=src_bytes: staged.write_bytes(data))

    ctbl_tissue = target_dir / "tissue.ctbl"
    tissue_labels = _dataset_labels(
        tissue_dataset_json if tissue_dataset_json is not None else output_dir
    )
    if tissue_labels is not None:
        ctbl_from_labels(tissue_labels, ctbl_tissue, colors)
    else:
        tissue_bytes = (LABELS_DIR / CTBL_TISSUE).read_bytes()
        write_atomic(ctbl_tissue, lambda staged, data=tissue_bytes: staged.write_bytes(data))

    region_ctbl: dict[Path, Path | None] = {}
    for rdir in region_dirs:
        reg_source = (
            region_dataset_jsons[rdir]
            if region_dataset_jsons is not None and rdir in region_dataset_jsons
            else rdir
        )
        labels = _dataset_labels(reg_source)
        if labels is not None:
            ctbl_path = target_dir / f"{rdir.name}.ctbl"
            ctbl_from_labels(labels, ctbl_path, colors)
            region_ctbl[rdir] = ctbl_path
        else:
            region_ctbl[rdir] = None

    if regroup_merged_path is not None and regrouped_scene_path is not None:
        labelmaps: list[tuple[Path, str, Path | None]] = [
            (regroup_merged_path, "All_lab", ctbl_all)
        ]
        if regroup_lobe_path is not None:
            if regroup_lobe_path.name.startswith("Lobes_GMAllen_"):
                lobe_name = "Lobes_GMAllen"
            elif regroup_lobe_path.name.startswith("Lobes_GMAssN_"):
                lobe_name = "Lobes_GMAssN"
            else:
                lobe_name = _strip_nii_ext(regroup_lobe_path)
            labelmaps.append((regroup_lobe_path, lobe_name, ctbl_lobes))
        write_mrml(
            regrouped_scene_path,
            scene_image_path,
            labelmaps=labelmaps,
            segmentations=[(regroup_merged_path, "All_lab_seg", ctbl_all, (), False)],
            shown_label=0,
            subject=name,
        )

    segs: list[tuple[Path, str, Path | None, tuple[str, ...], bool]] = [
        (tissue_seg_path, "tissue", ctbl_tissue, (), False)
    ]
    for freg in sorted_region_files:
        if not freg.is_file():
            continue
        rdir = freg.parent
        region = region_of_dir(rdir)
        rname = rdir.name.removeprefix("pred_")
        segs.append(
            (freg, rname, region_ctbl[rdir], ("Regions", region), region in visible_regions)
        )
    write_mrml(
        all_region_scene_path,
        scene_image_path,
        labelmaps=[(tissue_seg_path, "tissue_labelmap", ctbl_tissue)],
        segmentations=segs,
        subject=name,
    )

    groups_path = target_dir / GROUPS_FILE
    groups_text = json.dumps(segment_groups(), indent=1, sort_keys=True)
    write_atomic(groups_path, lambda staged: staged.write_text(groups_text, encoding="utf-8"))

    template_path = LABELS_DIR / OPEN_SCRIPT_TEMPLATE
    if not template_path.is_file():
        raise ContractError(f"missing SIAM v4 Slicer script template: {template_path}")
    script_text = template_path.read_text(encoding="utf-8").replace("%GROUPS_FILE%", GROUPS_FILE)
    open_script_path = target_dir / OPEN_SCRIPT_NAME
    write_atomic(open_script_path, lambda staged: staged.write_text(script_text, encoding="utf-8"))

    return SlicerSceneResult(
        scene_dir=target_dir,
        all_region_scene_path=all_region_scene_path,
        regrouped_scene_path=regrouped_scene_path,
        open_script_path=open_script_path,
        groups_path=groups_path,
    )
