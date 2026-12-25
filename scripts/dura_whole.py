"""No-click cranial dura segmentation on the original 0.25 mm T1 grid.

Fit short local planes through two staggered SIAM predictions. A native intensity
ridge can refine an edge or support a gap. Low-support fits are never extrapolated
on their own. Save all changes separately from the starting segmentation.
"""

from __future__ import annotations

import argparse
import csv
import time
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import cast

import numpy as np
import numpy.typing as npt
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from nnunet_mlx.plans import read_json_object
from scripts.dura_pilot import (
    CSF,
    GM,
    Case,
    Record,
    check_grid,
    checked_labels,
    half_affine,
    infer,
    read_grid,
    save,
    save_json,
)
from scripts.dura_sheet import Image, Marks, Mask

type Coords = npt.NDArray[np.intp]
OFFSETS = np.indices((2, 2, 2)).reshape(3, -1).T
SUB = OFFSETS.astype(np.float32) - np.float32(0.5)
DEPTH = np.arange(-7, 8, dtype=np.float32)
# Bits in the review volume may overlap.
ADDED, REMOVED, DISAGREE, WEAK, GRAY, VESSEL, GAP, CHECK = 1, 2, 4, 8, 16, 32, 64, 128


@dataclass
class Prior:
    dura: Mask
    tissue: Marks
    vessel: Mask


def priors(case: Case, shifted: Path) -> tuple[Prior, Prior]:
    """Verify both lattices before mapping either prior into native file indices."""
    record = read_json_object(shifted / "shift.json")
    for key in (
        "source",
        "source_bytes",
        "source_mtime_ns",
        "weights",
        "upstream",
        "folds",
        "labels",
    ):
        if record[key] != case.record[key]:
            raise ValueError(f"Inconsistent SIAM passes: {key}")
    if record["offset_ijk"] != [1, 1, 1] or any(n % 2 for n in case.native.shape):
        raise ValueError("Expected two even-sized passes separated by one native voxel.")
    labels = cast(dict[str, int], record["labels"])
    groups: list[Prior] = []
    for step, info in enumerate((case.record, record)):
        offset = np.eye(4)
        offset[:3, 3] = step
        affine = half_affine(case.native.affine @ offset)
        merged = read_grid(Path(str(info["merged"])))
        check_grid(merged, case.tissue.shape, affine)
        data = np.asarray(merged.dataobj)
        if data.dtype.kind not in "ui":
            raise ValueError("Expected integer regrouped SIAM labels.")
        if step:
            parent = read_grid(Path(str(info["tissue"])))
            check_grid(parent, case.tissue.shape, affine)
            tissue = checked_labels(parent, range(9))
        else:
            tissue = case.tissue
        dura = np.isin(data, [labels["R_Dura"], labels["L_Dura"]])
        if not dura.any() or not np.all(tissue[dura] == CSF):
            raise ValueError("Missing cranial dura or incorrect parent tissue.")
        # Brain and head vascular labels in the regrouped SIAM v4 table.
        groups.append(Prior(dura, tissue, (data >= 9) & (data <= 12)))
    return groups[0], groups[1]


def blocks(values: Mask, shift: int = 0) -> Mask:
    """Nearest-neighbor expansion with background outside a shifted lattice."""
    out = np.zeros(tuple(2 * n for n in values.shape), dtype=values.dtype, order="F")
    for i, j, k in OFFSETS + shift:
        target = out[i::2, j::2, k::2]
        target[...] = values[: target.shape[0], : target.shape[1], : target.shape[2]]
    return out


@dataclass
class Sheet:
    normal: Image
    offset: Image
    width: Image
    stable: Mask
    surrounded: Mask


def fit_sheet(x: Image, neighbors: Image) -> Sheet:
    """Weighted local plane in native voxel units. Normals have arbitrary sign."""
    delta = neighbors - x[:, None, :]
    radius2 = np.einsum("ijk,ijk->ij", delta, delta)
    weight = np.exp(-radius2 / np.float32(24))
    weight /= weight.sum(axis=1, keepdims=True)
    mean = np.einsum("ij,ijk->ik", weight, delta)
    centered = delta - mean[:, None, :]
    cov = centered.transpose(0, 2, 1) @ (centered * weight[:, :, None])
    eig, frame = np.linalg.eigh(cov)
    normal = frame[:, :, 0]
    offset = (mean * normal).sum(axis=1)
    # A broad cloud at an intersection does not determine a single sheet.
    stable = (eig[:, 1] > 1.0) & (eig[:, 0] < 0.34 * eig[:, 1])
    width = np.sqrt(np.clip(12 * eig[:, 0], 4, 20.25)).astype(np.float32)
    # Extrapolation beyond the edge of a one-sided fragment creates false bridges.
    # Require support in opposite quadrants around the projected center.
    xy = delta @ frame[:, :, 1:]
    nearby = radius2 <= 8**2
    u, v = xy[:, :, 0], xy[:, :, 1]
    surrounded = np.ones(x.shape[0], dtype=bool)
    for side in (u, v, (u + v) * 0.7071, (u - v) * 0.7071):
        surrounded &= ((side > 1.4) & nearby).any(1) & ((side < -1.4) & nearby).any(1)
    return Sheet(normal, offset, width, stable, surrounded)


def profile_fit(profile: Image, scale: float) -> tuple[Image, Image, Image]:
    """Estimate a bright sheet's center, width and two-sided contrast.

    Measure the contiguous peak between its half-height crossings. A single
    cortical step has no opposing drop and alone cannot trigger a new label.
    """
    p = ndi.gaussian_filter1d(profile, 0.65, axis=1, mode="nearest")
    row = np.arange(len(p))
    peak = np.argmax(p[:, 5:10], axis=1) + 5
    height = p[row, peak]
    left = np.minimum.reduce([p[row, peak - d] for d in (2, 3, 4, 5)])
    right = np.minimum.reduce([p[row, peak + d] for d in (2, 3, 4, 5)])
    prom = height - np.maximum(left, right)
    strength = np.clip((prom / scale - 0.10) / 0.28, 0, 1)
    half = ((left + height) / 2, (right + height) / 2)
    edges: list[Image] = []
    for sign, level in zip((-1, 1), half, strict=True):
        depth = np.arange(1, 6)
        samples = p[row[:, None], peak[:, None] + sign * depth]
        step = np.argmax(samples <= level[:, None], axis=1)
        inside = p[row, peak + sign * step]
        outside = samples[row, step]
        ratio = (inside - level) / np.maximum(inside - outside, 1e-5 * scale)
        edges.append(step.astype(np.float32) + np.clip(ratio, 0, 1))
    span = edges[0] + edges[1]
    center = (peak - 7).astype(np.float32) + (edges[1] - edges[0]) / 2
    strength *= np.clip((6 - span) / 1.5, 0, 1) * np.clip((2.5 - np.abs(center)), 0, 1)
    return (
        center.astype(np.float32),
        np.clip(span, 1.8, 4.5).astype(np.float32),
        strength.astype(np.float32),
    )


def lookup(volume: Mask | Marks, block: Coords, shift: int) -> Marks:
    """Read the eight native voxel labels at each unshifted block center."""
    if shift == 0:
        return np.broadcast_to(volume[tuple(block.T)][:, None], (len(block), 8)).astype(np.uint8)
    shifted = block[:, None, :] + OFFSETS[None, :, :] - 1
    good = (shifted >= 0).all(axis=2)
    return (volume[tuple(shifted.transpose(2, 0, 1))] * good).astype(np.uint8)


def predict_batch(
    image: Image, first: Prior, second: Prior, idx: Coords, tree: cKDTree, scale: float
) -> Marks:
    """Evaluate one disjoint set of native blocks with a shared whole-scan neighborhood."""
    x = idx.astype(np.float32) * 2 + 0.5
    _, near = tree.query(x, k=72, workers=4)
    sheet = fit_sheet(x, tree.data[near].astype(np.float32))
    normal = sheet.normal
    center = x + sheet.offset[:, None] * normal
    coords = center[:, :, None] + normal[:, :, None] * DEPTH
    valid = ((coords >= 0) & (coords < np.asarray(image.shape)[None, :, None] - 1)).all(axis=(1, 2))
    profiles = ndi.map_coordinates(image, coords.transpose(1, 0, 2), order=1, mode="nearest")
    shift, width, evidence = profile_fit(profiles, scale)
    good = sheet.stable & valid & (np.abs(sheet.offset) < 4)
    evidence *= good
    signed = normal @ SUB.T - sheet.offset[:, None] - (shift * evidence)[:, None]
    span = sheet.width + 0.75 * evidence * (width - sheet.width)
    margin = 0.5 * span[:, None] - np.abs(signed)
    a = lookup(first.dura, idx, 0).astype(bool)
    b = lookup(second.dura, idx, 1).astype(bool)
    parent = lookup(first.tissue, idx, 0)
    alt = lookup(second.tissue, idx, 1)
    vessel = (lookup(first.vessel, idx, 0) | lookup(second.vessel, idx, 1)).astype(bool)
    gray = (parent == GM) | (alt == GM)
    credible = (good & (evidence >= 0.45))[:, None]
    bridge = (sheet.surrounded & (evidence >= 0.70))[:, None]
    # A weak profile keeps the original segmentation. Require two-sided
    # evidence and additional geometric support outside both SIAM passes.
    trim = a & ~b & credible & (margin < -0.35)
    add = ~a & b & credible & (margin >= 0) & ~vessel
    unseen = ~a & ~b & bridge & (margin > 0.10) & ~vessel
    unseen &= ((parent == CSF) | (parent == GM)) & ((alt == CSF) | (alt == GM))
    add |= unseen
    # Rank plausible continuations for human inspection even where the image
    # itself supplies too little contrast to resolve the sheet.
    check = (
        ~a
        & ~b
        & ~vessel
        & ~unseen
        & good[:, None]
        & (margin >= 0.40)
        & ((parent == CSF) | (parent == GM))
        & ((alt == CSF) | (alt == GM))
        & (sheet.surrounded | (sheet.width <= 3.75))[:, None]
    )
    flags = np.zeros(a.shape, np.uint8)
    for test, bit in (
        (add, ADDED),
        (trim, REMOVED),
        (a ^ b, DISAGREE),
        ((a | b) & ~credible, WEAK),
        (add & gray, GRAY),
        (vessel & (a | b), VESSEL),
        (unseen, GAP),
        (check, CHECK),
    ):
        flags[test] |= bit
    return flags


def scan(image: Image, first: Prior, second: Prior, batch: int = 32000) -> Marks:
    """Build the change and review flags for the entire image without manual marks."""
    if (
        image.shape != tuple(2 * n for n in first.dura.shape)
        or second.dura.shape != first.dura.shape
    ):
        raise ValueError("Prior grid must match complete native 2 x 2 x 2 blocks.")
    if not np.isfinite(image).all():
        raise ValueError("Nonfinite native MRI.")
    points = np.vstack(
        [
            np.argwhere(m).astype(np.float32) * 2 + d
            for m, d in ((first.dura, 0.5), (second.dura, 1.5))
        ]
    )
    if len(points) < 72:
        raise ValueError("Insufficient dura support.")
    tree = cKDTree(points)
    sample = image[tuple(np.argwhere(first.dura).T * 2)]
    lo, hi = np.percentile(sample, (10, 90))
    if hi <= lo:
        raise ValueError("No usable T1 contrast in the starting mask.")
    # Search within 1.5 mm of either prior. Beyond this band the anatomy is unknown.
    support = ndi.maximum_filter(first.dura | second.dura, size=7)
    query = np.argwhere(support)
    flags = np.zeros(image.shape, np.uint8, order="F")
    for start in range(0, len(query), batch):
        idx = query[start : start + batch]
        mask = predict_batch(image, first, second, idx, tree, float(hi - lo))
        for off, m in zip(OFFSETS, mask.T, strict=True):
            flags[tuple((2 * idx + off).T)] = m
        if start % (batch * 25) == 0:
            print(f"Fitted {min(start + batch, len(query)):,} of {len(query):,} blocks", flush=True)
    return flags


def keep_connected(prior: Mask, flags: Marks) -> Mask:
    """Reject new islands and roll back cuts that separate adjoining original blocks.

    With 26-connectivity all remaining voxels of one 2 x 2 x 2 block are
    connected. If two neighboring occupied blocks end in different components,
    restoring both reestablishes their original contact. A completely removed
    block is restored along with its neighbors. Existing islands are preserved.
    """
    base = blocks(prior)
    result = (base | ((flags & ADDED) != 0)) & ((flags & REMOVED) == 0)
    # A half-weight neighborhood removes unsupported additions along the
    # edge of the sheet. Do not soften the mask itself or erode weak sections.
    votes = result.astype(np.uint8)
    for axis in range(3):
        ndi.convolve1d(votes, [1, 2, 1], axis, output=votes, mode="constant")
    result &= base | (votes >= 32)
    del votes
    lab, n = ndi.label(result.T, structure=np.ones((3, 3, 3), dtype=np.uint8))
    labels = lab.T
    occupied = np.argwhere(prior)
    members = np.maximum.reduce([labels[tuple((occupied * 2 + d).T)] for d in OFFSETS])
    seeded = np.zeros(n + 1, dtype=bool)
    seeded[members] = True
    seeded[0] = False
    # Only new voxels can be disconnected from the starting segmentation.
    added = np.nonzero((flags & ADDED) != 0)
    result[added] = seeded[labels[added]]
    del labels, lab
    ids = np.zeros(prior.shape, dtype=np.int32)
    ids[tuple(occupied.T)] = members
    restore = members == 0
    for off in np.ndindex((3, 3, 3)):
        nb = occupied + np.asarray(off) - 1
        valid = ((nb >= 0) & (nb < prior.shape)).all(axis=1)
        coords = tuple(nb[valid].T)
        restore[valid] |= prior[coords] & (ids[coords] != members[valid])
    for off in OFFSETS:
        result[tuple((occupied[restore] * 2 + off).T)] = True
    # Retain audit reasons on rejected candidates, without marking them as edits.
    rejected = flags[added] & np.uint8(255 - ADDED - GRAY - GAP)
    flags[added] = np.where(result[added], flags[added], rejected | CHECK).astype(np.uint8)
    restored = result & ((flags & REMOVED) != 0)
    flags[restored] = (flags[restored] & np.uint8(255 - REMOVED)) | CHECK
    return result


def shifted_input(image: Image) -> Image:
    """Shift by one native index on all axes. Repeat the last voxel only at the far edge."""
    if not np.isfinite(image).all() or any(n % 2 for n in image.shape):
        raise ValueError("Expected a finite even-sized native volume.")
    i, j, k = image.shape
    data = np.pad(image[1:, 1:, 1:], ((0, 1),) * 3, mode="edge")
    return data.reshape(i // 2, 2, j // 2, 2, k // 2, 2).mean(axis=(1, 3, 5))


def prepare_shift(case: Case, image: Image, work: Path) -> None:
    offset = np.eye(4)
    offset[:3, 3] = 1
    transform = half_affine(case.native.affine @ offset)
    work.mkdir()
    path = work.resolve() / "shift.nii"
    save(path, shifted_input(image), transform)
    result = infer(path, work.resolve() / "siam", int(str(case.record["folds"])))
    for k in ("source", "source_bytes", "source_mtime_ns"):
        result[k] = case.record[k]
    save_json(work / "shift.json", dict(result, offset_ijk=[1, 1, 1]))


def write_native(path: Path, case: Case, data: Mask | Marks) -> None:
    """Write uint8 labels with the original transforms, including their NIfTI codes."""
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    if data.shape != case.native.shape:
        raise ValueError("Output shape differs from the native T1.")
    nii = import_module("nibabel")
    image = nii.Nifti1Image(data.astype(np.uint8, copy=False), case.native.affine)
    image.header.set_xyzt_units("mm")
    q, qcode = case.native.get_qform(coded=True)
    s, scode = case.native.get_sform(coded=True)
    image.set_qform(q, qcode)
    image.set_sform(s, scode)
    nii.save(image, path)


def review_table(flags: Marks, path: Path) -> int:
    """Rank fixed 8 mm regions by the number of voxels requiring attention.

    Pick an actual flagged coordinate per region, rather than an empty centroid.
    The ranking measures the amount of review work, not a probability of error.
    """
    size = 32
    dims = tuple((n + size - 1) // size for n in flags.shape)
    coords = np.argwhere(flags != 0)
    ids = np.ravel_multi_index(tuple((coords // size).T), dims)
    values = flags[tuple(coords.T)]
    bits = dict(
        add=ADDED,
        remove=REMOVED,
        gray=GRAY,
        vessel=VESSEL,
        beyond_both=GAP,
        grid_disagreement=DISAGREE,
        weak=WEAK,
        inspect=CHECK,
    )
    counts = {
        name: np.bincount(ids[(values & bit) > 0], minlength=int(np.prod(dims)))
        for name, bit in bits.items()
    }
    # Prioritize conflicts, then previously unlabeled gaps, then edge disagreements.
    score = counts["gray"] + counts["vessel"] + counts["beyond_both"] + counts["inspect"]
    priority = np.select(
        [
            (values & (GRAY | VESSEL)) != 0,
            (values & (GAP | CHECK)) != 0,
            (values & (ADDED | REMOVED | DISAGREE)) != 0,
        ],
        [0, 1, 2],
        default=3,
    )
    dist = np.sum((coords % size - size // 2) ** 2, axis=1)
    order = np.lexsort((dist, priority, ids))
    cells, where = np.unique(ids[order], return_index=True)
    ranks = np.lexsort((-counts["grid_disagreement"][cells], -score[cells]))
    with path.open("x", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(["i", "j", "k", *bits])
        for rank in ranks:
            i, j, k = coords[order[where[rank]]]
            writer.writerow([i, j, k, *(c[cells[rank]] for c in counts.values())])
    return len(cells)


def run(case_dir: Path, out: Path, shifted: Path | None = None) -> Record:
    """Run the fixed native fit. A supplied shifted pass must share source and weights."""
    start = time.monotonic()
    case = Case.load(case_dir)
    image = np.asarray(case.native.dataobj, dtype=np.float32)
    out.mkdir(exist_ok=False, parents=True)
    if shifted is None:
        shifted = out / "shift"
        prepare_shift(case, image, shifted)
    a, b = priors(case, shifted)
    t = time.monotonic()
    flags = scan(image, a, b)
    result = keep_connected(a.dura, flags)
    fit_s = time.monotonic() - t
    base = blocks(a.dura)
    edit = np.bitwise_and(flags, np.uint8(ADDED | REMOVED))
    added = edit == ADDED
    removed = edit == REMOVED
    if not np.array_equal(added, result & ~base) or not np.array_equal(removed, base & ~result):
        raise RuntimeError("Change map differs from the edited mask.")
    if not np.array_equal((flags & DISAGREE) != 0, base ^ blocks(b.dura, 1)):
        raise RuntimeError("Inconsistent shift mapping.")
    for name, data in (
        ("dura", result),
        ("siam", base),
        ("additions_only", base | added),
        ("changes", edit),
        ("review", flags),
    ):
        write_native(out / (name + ".nii.gz"), case, data)
    regions = review_table(flags, out / "review.tsv")
    summary: Record = dict(
        source=case.record["source"],
        case=str(case_dir.resolve()),
        shift=str(shifted.resolve()),
        weights=case.record["weights"],
        folds=case.record["folds"],
        shape=list(image.shape),
        affine=case.native.affine.tolist(),
        baseline=int(base.sum()),
        proposal=int(result.sum()),
        added=int(added.sum()),
        removed=int(removed.sum()),
        grid_disagreement=int(np.count_nonzero(flags & DISAGREE)),
        added_in_either_gm=int(np.count_nonzero(flags & GRAY)),
        added_in_original_gm=int(np.count_nonzero(added & blocks(a.tissue == GM))),
        added_outside_both=int(np.count_nonzero(flags & GAP)),
        review_blocks=regions,
        fit_s=fit_s,
        elapsed_s=time.monotonic() - start,
    )
    save_json(out / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path, help="Output of scripts.dura_pilot prepare")
    parser.add_argument("out", type=Path, help="Fresh output directory")
    parser.add_argument("--shift", type=Path, help="Reuse an existing matching shifted pass")
    args = parser.parse_args()
    print(run(args.case, args.out, args.shift))
