"""Local two-surface cut for a single, approximately planar sheet. Research prototype."""

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
from scipy import ndimage as ndi
from scipy.sparse import coo_array
from scipy.sparse.csgraph import breadth_first_order, maximum_flow
from scipy.spatial import cKDTree

type Image = npt.NDArray[np.float32]
type Marks = npt.NDArray[np.uint8]
type Mask = npt.NDArray[np.bool_]
type Indices = npt.NDArray[np.int32]


def appearance(
    images: Sequence[Image], marks: Marks, prior: Mask, axis: int, spacing: float
) -> Image:
    """Negative cost favors inclusion. All scale/weight choices are pilot heuristics."""
    shape = marks.shape
    if not (np.any(marks == 1) and np.any(marks == 2)):
        raise ValueError("Mark both dura (1) and nearby non-dura (2).")
    if not np.isin(marks, [0, 1, 2]).all():
        raise ValueError("Only 0 (unknown), 1 (dura), 2 (avoid) are allowed.")
    features: list[Image] = []
    for image in images:
        if image.shape != shape or not np.isfinite(image).all():
            raise ValueError("Invalid MRI patch.")
        x = np.asarray(image, np.float32)
        lo, hi = np.percentile(x, [1, 99])
        if hi <= lo:
            raise ValueError("No usable contrast in patch.")
        x = ndi.gaussian_filter(np.clip((x - lo) / (hi - lo), 0, 1), 0.45)
        # Sample the neighborhood across the sheet, so that identical center
        # intensities can still have distinct surrounding tissue profiles.
        for mm in (-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0):
            idx = np.arange(shape[axis], dtype=np.int32) + round(mm / spacing)
            features.append(np.take(x, idx, axis=axis, mode="clip"))
    f = np.stack(features, axis=-1)
    distances: list[Image] = []
    for value in (1, 2):
        tree = cKDTree(f[marks == value])
        dist = tree.query(f.reshape(-1, f.shape[-1]), k=1)[0]
        distances.append(
            np.asarray(dist, dtype=np.float32).reshape(shape) / np.float32(np.sqrt(f.shape[-1]))
        )
    fg, bg = distances
    vote = (bg - fg) / (fg + bg + 0.05)
    vote *= np.exp(-((np.minimum(fg, bg) / 0.23) ** 2))
    # Reward locally supported SIAM voxels only. Blurring that reward into both
    # neighboring tissues thickens thin sheets even on clean intensity profiles.
    # Outside SIAM, image evidence and the strokes can still add missing dura.
    soft = ndi.gaussian_filter(prior.astype(np.float32), 0.30 / spacing)
    return np.clip(0.19 - 1.6 * vote - 0.24 * soft * prior, -2, 2).astype(np.float32)


def cut(cost: Image, marks: Marks, axis: int, width: int, smooth: float = 0.32) -> Mask:
    """Minimize a voxel cost plus L1 variation of two ordered depth maps.

    A(k) = [k < start], B(k) = [k < end]. The proposed voxels are B minus A.
    Equal depths allow an empty column. A single interval per column is required.
    """
    if cost.ndim != 3 or cost.shape != marks.shape or axis not in (0, 1, 2):
        raise ValueError("Expected matching 3-D arrays and axis 0, 1 or 2.")
    if not np.isfinite(cost).all() or np.max(np.abs(cost)) > 2 or cost.size > 150000:
        raise ValueError("Costs must be finite in [-2,2] on at most 150,000 voxels.")
    if not 1 <= width <= cost.shape[axis] or not 0 <= smooth <= 1:
        raise ValueError("Invalid width or smoothness.")
    cost = np.moveaxis(cost, axis, -1)
    marks = np.moveaxis(marks, axis, -1)
    pos, neg = marks == 1, marks == 2
    occupied = pos.any(axis=-1)
    first = pos.argmax(axis=-1)
    last = pos.shape[-1] - 1 - pos[..., ::-1].argmax(axis=-1)
    k = np.arange(pos.shape[-1], dtype=np.int32)
    forced = occupied[..., None] & (k >= first[..., None]) & (k <= last[..., None])
    if (neg & forced).any() or (occupied & (last - first + 1 > width)).any():
        raise ValueError("Strokes conflict with one sheet or the width cap. Reorient or split.")
    n = cost.size
    a = np.arange(n, dtype=np.int32).reshape(cost.shape)
    b = a + np.int32(n)
    src, dst = 2 * n, 2 * n + 1
    # At the size/weight limits above, ALL finite edges sum to <= 180 million.
    hard = 250_000_000
    rows: list[Indices] = []
    cols: list[Indices] = []
    caps: list[Indices] = []

    def edges(x: Indices | int, y: Indices | int, c: Indices | int) -> None:
        shape = np.broadcast_shapes(np.shape(x), np.shape(y), np.shape(c))
        for out, value in ((rows, x), (cols, y), (caps, c)):
            out.append(np.broadcast_to(np.asarray(value, dtype=np.int32), shape).ravel())

    for v, unary in ((a, -cost), (b, cost)):
        # A source-side node has binary value 1.
        u = np.rint(100 * unary).astype(np.int32)
        edges(v[u > 0], dst, u[u > 0])
        edges(src, v[u < 0], -u[u < 0])
        edges(v[..., 1:], v[..., :-1], hard)
        for x, y in ((v[1:], v[:-1]), (v[:, 1:], v[:, :-1])):
            edges(x, y, round(100 * smooth))
            edges(y, x, round(100 * smooth))
    edges(a, b, hard)  # start <= end
    edges(b[..., width:], a[..., :-width], hard)  # end - start <= width
    edges(src, b[pos], hard)
    edges(a[pos], dst, hard)
    edges(b[neg], a[neg], hard)  # equal states here, hence no dura
    graph = coo_array(
        (np.concatenate(caps), (np.concatenate(rows), np.concatenate(cols))),
        shape=(dst + 1, dst + 1),
    ).tocsr()
    graph.eliminate_zeros()
    solution = maximum_flow(graph, src, dst)
    if solution.flow_value >= hard:
        raise ValueError("Infeasible hard constraints.")
    residual = graph - solution.flow
    residual.eliminate_zeros()
    reached = np.zeros(dst + 1, bool)
    reached[breadth_first_order(residual, src, directed=True, return_predecessors=False)] = True
    mask = reached[b] & ~reached[a]
    if mask[neg].any() or not mask[pos].all() or (mask.sum(axis=-1) > width).any() or reached[dst]:
        raise RuntimeError("Cut violated a hard constraint.")
    return np.moveaxis(mask, -1, axis)


def refine(
    images: Sequence[Image],
    prior: Mask,
    marks: Marks,
    axis: int,
    spacing: float,
    cap_mm: float = 1.5,
    *,
    gaps_only: bool = False,
) -> Mask:
    """Keep only fitted sheet components anchored by an inclusion stroke."""
    if axis not in (0, 1, 2) or not images or prior.shape != marks.shape or prior.ndim != 3:
        raise ValueError("Expected an axis, images and a matching 3-D prior.")
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("Spacing must be positive.")
    if not np.isfinite(cap_mm) or cap_mm < spacing:
        raise ValueError("Width cap must be at least one voxel.")
    width = int(np.floor(cap_mm / spacing + 1.0e-5))
    costs = appearance(images, marks, prior, axis, spacing)
    proposal = cut(costs, marks, axis, width)
    anchors = marks == 1
    if gaps_only:
        # A protected column is copied in full. Never clip or widen a prior interval.
        protected = prior.any(axis=axis, keepdims=True)
        if np.any(anchors & protected & ~prior) or np.any((marks == 2) & prior):
            raise ValueError("Stroke conflicts with a protected SIAM column.")
        anchors &= ~protected
        if not anchors.any():
            raise ValueError("Mark dura in at least one empty SIAM column.")
        proposal &= ~protected
    # In gap mode, split before labeling so a marked gap cannot seed an unmarked
    # gap through an intervening section of intact dura.
    labels, _ = ndi.label(proposal, structure=np.ones((3, 3, 3), dtype=bool))
    fitted = np.isin(labels, np.unique(labels[anchors]))
    return prior | fitted if gaps_only else fitted


def metrics(
    candidate: Mask, truth: Mask, axis: int, spacing: float
) -> dict[str, int | float | None]:
    """Voxel scores plus paired edge errors along the selected array axis."""

    def ratio(num: int, den: int) -> float | None:
        return float(num / den) if den else None

    def bounds(x: Mask) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.intp], npt.NDArray[np.intp]]:
        x = np.moveaxis(x.astype(bool), axis, -1)
        starts = x[..., 0].astype(int) + ((~x[..., :-1]) & x[..., 1:]).sum(-1)
        return starts, x.argmax(-1), x.shape[-1] - x[..., ::-1].argmax(-1)

    if candidate.shape != truth.shape:
        raise ValueError("Mask shapes differ.")
    p, r = candidate, truth
    overlap = int(np.sum(p & r))
    pn, rn = int(p.sum()), int(r.sum())
    np_, p0, p1 = bounds(p)
    nr, r0, r1 = bounds(r)
    paired = (np_ == 1) & (nr == 1)
    errors = np.r_[np.abs(p0 - r0)[paired], np.abs(p1 - r1)[paired]] * spacing
    return dict(
        dice=ratio(2 * overlap, pn + rn),
        precision=ratio(overlap, pn),
        recall=ratio(overlap, rn),
        missed_columns=int(((nr > 0) & (np_ == 0)).sum()),
        false_columns=int(((nr == 0) & (np_ > 0)).sum()),
        truth_multilayer_columns=int((nr > 1).sum()),
        prediction_multilayer_columns=int((np_ > 1).sum()),
        matched_single_layer_columns=int(paired.sum()),
        mean_paired_edge_error_mm=float(errors.mean()) if errors.size else None,
    )
