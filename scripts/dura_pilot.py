"""Prepare SIAM v4 and review a single sheet of cranial dura on native 0.25 mm T1 MRI."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Protocol, cast

import numpy as np
import numpy.typing as npt
from medmlx_core.volumes import write_volume

from nnunet_mlx.plans import read_json_object
from nnunet_mlx.prediction.export import file_signature
from nnunet_mlx.siam_v4.regroup import load_label_table
from scripts.dura_sheet import Image, Marks, Mask, metrics, refine

AXES = "ijk"
NAMES = ("R_Dura", "L_Dura", "R_Dura_head", "L_Dura_head")
GM, CSF, SKULL, HEAD = 1, 6, 7, 8
MM = 0.25
type Point = tuple[int, int, int]
type Affine = npt.NDArray[np.float64]
type Record = dict[str, object]


class Header(Protocol):
    def get_xyzt_units(self) -> tuple[str, str]: ...


class Voxels(Protocol):
    def __getitem__(self, window: tuple[slice, ...]) -> npt.NDArray[np.generic]: ...


class Grid(Protocol):
    """Read NIfTI header and a sliceable proxy without materializing a full native scan."""

    affine: Affine
    shape: Point
    dataobj: Voxels
    header: Header

    def get_qform(self, *, coded: bool) -> tuple[Affine | None, int]: ...
    def get_sform(self, *, coded: bool) -> tuple[Affine | None, int]: ...


def read_grid(path: Path) -> Grid:
    grid = cast(Grid, import_module("nibabel").load(path))
    if len(grid.shape) != 3 or grid.header.get_xyzt_units()[0] not in ("mm", "unknown"):
        raise ValueError(f"Expected 3-D NIfTI in millimeters: {path}")
    q, _ = grid.get_qform(coded=True)
    s, _ = grid.get_sform(coded=True)
    if q is None and s is None:
        raise ValueError(f"No coded spatial transform: {path}")
    if q is not None and s is not None and not np.allclose(q, s, rtol=0, atol=1e-4):
        raise ValueError(f"Conflicting qform and sform: {path}")
    if not np.isfinite(grid.affine).all() or abs(np.linalg.det(grid.affine[:3, :3])) < 1e-8:
        raise ValueError(f"Invalid spatial transform: {path}")
    return grid


def check_grid(grid: Grid, shape: Sequence[int], affine: Affine) -> None:
    if grid.shape != tuple(shape) or not np.allclose(grid.affine, affine, atol=1e-4, rtol=0):
        raise ValueError("Shape or affine mismatch. Export on the specified T1 grid.")


def save(path: Path, data: npt.NDArray[np.generic], affine: Affine) -> None:
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    write_volume(path, data, affine, dtype=np.float32 if data.dtype.kind == "f" else np.uint8)


def save_json(path: Path, record: Record) -> None:
    with path.open("x") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")


def native_grid(path: Path) -> Grid:
    image = read_grid(path)
    basis = image.affine[:3, :3]
    if not np.allclose(basis.T @ basis, MM**2 * np.eye(3), rtol=0, atol=1e-5):
        raise ValueError("Expected orthogonal 0.25 mm isotropic T1.")
    return image


def half_affine(affine: Affine) -> Affine:
    """Map each working voxel to the center of its native 2 x 2 x 2 block."""
    transform = np.diag([2.0, 2.0, 2.0, 1.0])
    transform[:3, 3] = 0.5
    return affine @ transform


def half_grid(image: Grid) -> Image:
    data = np.asarray(image.dataobj, dtype=np.float32)
    if not np.isfinite(data).all():
        raise ValueError("T1 contains nonfinite values.")
    if any(n % 2 for n in image.shape):
        data = np.pad(data, [(0, n % 2) for n in image.shape], mode="edge")
    i, j, k = data.shape
    return data.reshape(i // 2, 2, j // 2, 2, k // 2, 2).mean(axis=(1, 3, 5))


def infer(path: Path, out: Path, folds: int) -> Record:
    """Only regrouped labels have the IDs in the shared SIAM remap table."""
    from nnunet_mlx.named_models.siam_v4 import run

    result = run(
        image_path=path,
        output_dir=out,
        regions=["CSF", "Head"],
        nb_fold=folds,
        lowres=False,
        regroup_regions=True,
        save_probabilities=False,
    )
    outputs, details = result["outputs"], result["details"]
    if not {"region_CSF", "region_Head", "regrouped"} <= outputs.keys():
        raise ValueError("Both CSF and Head regional predictions are required.")
    table = details["regroup_table"]
    if not isinstance(table, str):
        raise ValueError("No SIAM remap table.")
    labels = load_label_table(table).name_to_label
    save_json(out / "details.json", details)
    return dict(
        tissue=outputs["mask"],
        merged=outputs["regrouped"],
        labels={key: labels[key] for key in NAMES},
        weights=details["weights_revision"],
        folds=folds,
        upstream=details["upstream_siam_commit"],
    )


def prepare(t1: Path, work: Path, folds: int = 0) -> None:
    source = t1.resolve()
    signature = file_signature(source)
    native = native_grid(source)
    work = work.resolve()
    work.mkdir(parents=True, exist_ok=False)
    path = work / "t1_05.nii"
    save(path, half_grid(native), half_affine(native.affine))
    record = infer(path, work / "siam", folds)
    record.update(source=str(source), source_bytes=signature[0], source_mtime_ns=signature[1])
    save_json(work / "baseline.json", record)


def checked_labels(grid: Grid, allowed: Sequence[int]) -> Marks:
    data = np.asarray(grid.dataobj)
    if not np.isin(data, allowed).all():
        raise ValueError(f"Expected labels in {allowed}.")
    return data.astype(np.uint8, copy=False)


@dataclass
class Case:
    """Tissue and separate regional priors in original file order, at half resolution."""

    record: Record
    native: Grid
    tissue: Marks
    dura: Mask
    head: Mask

    @classmethod
    def load(cls, root: Path) -> Case:
        record = read_json_object(root / "baseline.json")
        source = Path(str(record["source"]))
        if file_signature(source) != [record["source_bytes"], record["source_mtime_ns"]]:
            raise ValueError("Source T1 changed since prepare.")
        native = native_grid(source)
        shape = [(n + 1) // 2 for n in native.shape]
        affine = half_affine(native.affine)
        labels = cast(dict[str, int], record["labels"])
        parent, merged = (read_grid(Path(str(record[key]))) for key in ("tissue", "merged"))
        for grid in (parent, merged, read_grid(root / "t1_05.nii")):
            check_grid(grid, shape, affine)
        tissue = checked_labels(parent, range(9))
        data = np.asarray(merged.dataobj)
        if data.dtype.kind not in "ui":
            raise ValueError("Expected integer SIAM labels.")
        dura = np.isin(data, [labels[name] for name in NAMES[:2]])
        head = np.isin(data, [labels[name] for name in NAMES[2:]])
        if not ((tissue[dura] == CSF).all() and (tissue[head] == HEAD).all()):
            raise ValueError("Dura labels disagree with SIAM tissue parents.")
        return cls(record, native, tissue, dura, head)

    def patch(self, out: Path, center: Point, axis: str) -> Record:
        """Take a 12 x 12 x 8 mm patch. Centers and offsets use native file indices."""
        if axis not in tuple(AXES):
            raise ValueError("Use an i, j or k depth axis.")
        shape = np.full(3, 48)
        shape[AXES.index(axis)] = 32
        start = np.array(center) - shape // 2
        stop = start + shape
        if (start < 0).any() or (stop > self.native.shape).any():
            raise ValueError("Patch extends outside the native T1.")
        window = tuple(slice(i, j) for i, j in zip(start, stop, strict=True))
        image = np.asarray(self.native.dataobj[window], np.float32)
        transform = np.eye(4)
        transform[:3, 3] = start
        affine = self.native.affine @ transform
        # Invert the exact block-center transform. This also handles odd starts and flips.
        i, j, k = (np.arange(a, b, dtype=np.intp) // 2 for a, b in zip(start, stop, strict=True))
        block = (i[:, None, None], j[None, :, None], k[None, None, :])
        out.mkdir(parents=True, exist_ok=False)
        save(out / "t1.nii.gz", image, affine)
        for name, data in (
            ("parent", self.tissue),
            ("siam_dura", self.dura),
            ("siam_dura_head", self.head),
        ):
            save(out / f"{name}.nii.gz", data[block], affine)
        save(out / "marks.nii.gz", np.zeros(image.shape, np.uint8), affine)
        info: Record = dict(
            start_ijk=start.tolist(),
            center_ijk=list(center),
            axis=axis,
            shape_ijk=shape.tolist(),
            affine=affine.tolist(),
            case=self.record,
        )
        save_json(out / "patch.json", info)
        return info


def point(coords: Sequence[int], shape: Sequence[int]) -> Point:
    if len(coords) != 3 or any(i < 0 or i >= n for i, n in zip(coords, shape, strict=True)):
        raise ValueError("Point outside grid.")
    return coords[0], coords[1], coords[2]


@dataclass
class Patch:
    root: Path
    info: Record
    image: Image
    affine: Affine
    axis: int
    parent: Marks
    dura: Mask
    head: Mask

    @classmethod
    def load(cls, root: Path) -> Patch:
        info = read_json_object(root / "patch.json")
        ref = native_grid(root / "t1.nii.gz")
        check_grid(ref, cast(list[int], info["shape_ijk"]), np.asarray(info["affine"], np.float64))
        image = np.asarray(ref.dataobj, np.float32)
        axis = AXES.index(str(info["axis"]))

        def labels(name: str, count: int) -> Marks:
            grid = read_grid(root / f"{name}.nii.gz")
            check_grid(grid, ref.shape, ref.affine)
            return checked_labels(grid, range(count))

        parent = labels("parent", 9)
        dura = labels("siam_dura", 2).astype(bool)
        head = labels("siam_dura_head", 2).astype(bool)
        if not ((parent[dura] == CSF).all() and (parent[head] == HEAD).all()):
            raise ValueError("Patch masks disagree with SIAM tissue parents.")
        return cls(root, info, image, ref.affine, axis, parent, dura, head)

    def on_grid(self, path: Path) -> Grid:
        grid = read_grid(path)
        check_grid(grid, self.image.shape, self.affine)
        return grid

    def profile(self, ijk: Point) -> Record:
        """Return an entire MRI depth profile in increasing file index order."""
        index = list(point(ijk, self.image.shape))
        along = tuple(slice(None) if i == self.axis else v for i, v in enumerate(index))
        return dict(
            axis=AXES[self.axis],
            ijk=ijk,
            offset_mm=(
                (np.arange(self.image.shape[self.axis], dtype=np.float64) - ijk[self.axis]) * MM
            ).tolist(),
            t1=self.image[along].tolist(),
            parent=self.parent[along].tolist(),
            dura=self.dura[along].tolist(),
            dura_head=self.head[along].tolist(),
        )

    def edit(
        self,
        out: Path,
        positive: Sequence[Point] = (),
        negative: Sequence[Point] = (),
        marks: Path | None = None,
        include_head: bool = False,
        t2: Path | None = None,
        cap_mm: float = 1.5,
        gaps_only: bool = False,
    ) -> Record:
        strokes = checked_labels(self.on_grid(marks or self.root / "marks.nii.gz"), range(3)).copy()
        for value, points in ((1, positive), (2, negative)):
            for coords in points:
                p = point(coords, self.image.shape)
                if strokes[p] not in (0, value):
                    raise ValueError("Conflicting strokes.")
                strokes[p] = value
        baseline = self.dura | self.head if include_head else self.dura
        images = [self.image]
        if t2:
            images.append(np.asarray(self.on_grid(t2).dataobj, np.float32))
        proposal = refine(images, baseline, strokes, self.axis, MM, cap_mm, gaps_only=gaps_only)
        added, removed = proposal & ~baseline, baseline & ~proposal
        changes = added.astype(np.uint8) + 2 * removed.astype(np.uint8)
        out.mkdir(parents=True, exist_ok=False)
        for name, arr in (
            ("baseline", baseline),
            ("proposal", proposal),
            ("marks_used", strokes),
            ("changes", changes),
        ):
            save(out / f"{name}.nii.gz", arr, self.affine)
        before = baseline.any(axis=self.axis)
        after = proposal.any(axis=self.axis)
        summary: Record = dict(
            baseline_empty_columns=int((~before).sum()),
            filled_columns=int((~before & after).sum()),
            lost_columns=int((before & ~after).sum()),
            positive=int((strokes == 1).sum()),
            negative=int((strokes == 2).sum()),
            baseline_voxels=int(baseline.sum()),
            proposal_voxels=int(proposal.sum()),
            added=int(added.sum()),
            removed=int(removed.sum()),
            added_in_siam_gm=int((added & (self.parent == GM)).sum()),
            added_in_siam_skull=int((added & (self.parent == SKULL)).sum()),
            empty_columns=int((~proposal.any(axis=self.axis)).sum()),
            touches_depth_limit=bool(proposal.take([0, -1], axis=self.axis).any()),
        )
        save_json(
            out / "edit.json",
            dict(
                patch=self.info,
                include_head=include_head,
                gaps_only=gaps_only,
                cap_mm=cap_mm,
                t2_used=bool(t2),
                **summary,
            ),
        )
        return summary

    def compare(self, run: Path) -> tuple[Record, Mask, Mask]:
        info = read_json_object(run / "edit.json")
        if info["patch"] != self.info:
            raise ValueError("Edit belongs to a different patch.")
        base, proposal = (
            checked_labels(self.on_grid(run / f"{key}.nii.gz"), range(2)).astype(bool)
            for key in ("baseline", "proposal")
        )
        if not np.array_equal(base, self.dura | self.head if info["include_head"] else self.dura):
            raise ValueError("SIAM baseline has changed.")
        return info, base, proposal

    def score(self, run: Path, reference: Path) -> Record:
        """Count excluded reference voxels without treating a SIAM prediction as truth."""
        info, base, proposal = self.compare(run)
        truth = checked_labels(self.on_grid(reference), range(2)).astype(bool)
        if not truth.any():
            raise ValueError("Empty reference. Supply a densely traced patch containing dura.")
        allowed = (self.parent == CSF) | ((self.parent == HEAD) & bool(info["include_head"]))
        return dict(
            reference_voxels=int(truth.sum()),
            reference_outside_selected_parents=int((truth & ~allowed).sum()),
            reference_assigned_GM=int((truth & (self.parent == GM)).sum()),
            baseline=metrics(base, truth, self.axis, MM),
            proposal=metrics(proposal, truth, self.axis, MM),
        )


def gaps(case: Case, limit: int = 8) -> list[Record]:
    """Rank interruptions between opposing strips of the CSF-branch prior near GM.

    Search along file axes. A reproducible inspection heuristic, not an estimate of
    segmentation error. A completely missed sheet still requires a manual center.
    """
    if not 1 <= limit <= 50:
        raise ValueError("Request 1 to 50 locations.")
    mask = case.dura
    anchors = np.argwhere(mask)
    shape = np.asarray(mask.shape)
    ranked: list[tuple[int, Point, int, int]] = []
    for lateral in range(3):
        delta = np.eye(3, dtype=np.intp)[lateral]
        for radius in (4, 8):
            centers = anchors + radius * delta
            centers = centers[((centers >= 12) & (centers < shape - 12)).all(axis=1)]
            centers = centers[mask[tuple((centers + radius * delta).T)] & ~mask[tuple(centers.T)]]
            for axis in range(3):
                if axis == lateral:
                    continue
                normal = np.eye(3, dtype=np.intp)[axis]
                across = np.eye(3, dtype=np.intp)[3 - axis - lateral]
                # Require a genuine interruption over 1.5 mm of depth and nearby GM.
                empty = ~np.logical_or.reduce(
                    [mask[tuple((centers + s * normal).T)] for s in (-1, 1)]
                )
                near = np.logical_or.reduce(
                    [case.tissue[tuple((centers + s * normal).T)] == GM for s in (-2, 0, 2)]
                )
                candidates = centers[empty & near]
                # Count lateral support, giving neither extra credit for thickness
                # nor a high score to isolated hits on opposite sides of a fold.
                counts = np.zeros(len(candidates), np.int32)
                for off in range(-3, 4):
                    strip = candidates + off * across
                    for sign in (-1, 1):
                        edge = strip + sign * radius * delta
                        counts += np.logical_or.reduce(
                            [mask[tuple((edge + s * normal).T)] for s in (-1, 0, 1)]
                        )
                    counts -= mask[tuple(strip.T)]
                for idx in np.flatnonzero(counts >= 9):
                    x, y, z = candidates[idx] * 2 + 1
                    ranked.append((int(counts[idx]), (int(x), int(y), int(z)), axis, lateral))
    if not ranked:
        return []
    # Spread equally supported sites over the scan instead of favoring the first
    # hemisphere in file order. Exclude another center within 12 mm.
    coords = np.asarray([r[1] for r in ranked], dtype=np.float64)
    support = np.asarray([r[0] for r in ranked], dtype=np.int32)
    distance = np.full(len(ranked), np.inf)
    priority = -np.square(coords - shape).sum(axis=1)
    result: list[Record] = []
    while len(result) < limit and support.max() > 0:
        ties = np.flatnonzero(support == support.max())
        pick = int(ties[priority[ties].argmax()])
        score, center, axis, lateral = ranked[pick]
        distance = np.minimum(distance, np.square(coords - coords[pick]).sum(axis=1))
        priority = distance
        support[distance < 48**2] = 0
        result.append(dict(ijk=center, axis=AXES[axis], gap_along=AXES[lateral], support=score))
    return result


def cli() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="action", required=True)
    a = commands.add_parser("prepare", help="Average native blocks and run the SIAM v4 cascade.")
    a.add_argument("t1", type=Path)
    a.add_argument("case", type=Path)
    a.add_argument("--folds", type=int, choices=range(4), default=0, help="0 for all folds.")
    b = commands.add_parser("find", help="List candidate gaps near SIAM gray matter.")
    b.add_argument("case", type=Path)
    b.add_argument("--limit", type=int, default=8)
    c = commands.add_parser("patch", help="Extract a patch around a native IJK point.")
    c.add_argument("case", type=Path)
    c.add_argument("out", type=Path)
    c.add_argument("--ijk", type=int, nargs=3, required=True)
    c.add_argument("--axis", choices=list(AXES), required=True)
    d = commands.add_parser("profile", help="Read an intensity profile at a patch-local IJK point.")
    d.add_argument("patch", type=Path)
    d.add_argument("--ijk", type=int, nargs=3, required=True)
    e = commands.add_parser("refine", help="Fit a single sheet using local points or a stroke map.")
    e.add_argument("patch", type=Path)
    e.add_argument("out", type=Path)
    e.add_argument("--marks", type=Path)
    for name in ("positive", "negative"):
        e.add_argument(f"--{name}", nargs=3, type=int, action="append", default=[])
    e.add_argument("--include-head", action="store_true")
    e.add_argument(
        "--gaps-only",
        action="store_true",
        help="Only add to empty SIAM columns connected to a marked gap.",
    )
    e.add_argument("--t2", type=Path, help="Registered patch on the native T1 grid.")
    e.add_argument("--cap-mm", type=float, default=1.5)
    f = commands.add_parser("inspect", help="Write a three-plane source and mask comparison PNG.")
    f.add_argument("patch", type=Path)
    f.add_argument("png", type=Path)
    f.add_argument("--run", type=Path)
    f.add_argument("--ijk", type=int, nargs=3)
    g = commands.add_parser("score", help="Compare both masks with an independent dense reference.")
    g.add_argument("patch", type=Path)
    g.add_argument("run", type=Path)
    g.add_argument("reference", type=Path)
    args = p.parse_args()
    answer: object
    if args.action == "prepare":
        prepare(args.t1, args.case, args.folds)
        answer = {"case": str(args.case)}
    elif args.action == "find":
        answer = gaps(Case.load(args.case), args.limit)
    elif args.action == "patch":
        case = Case.load(args.case)
        answer = case.patch(args.out, point(args.ijk, case.native.shape), args.axis)
    else:
        patch = Patch.load(args.patch)
        if args.action == "refine":
            answer = patch.edit(
                args.out,
                args.positive,
                args.negative,
                args.marks,
                args.include_head,
                args.t2,
                args.cap_mm,
                args.gaps_only,
            )
        elif args.action == "score":
            answer = patch.score(args.run, args.reference)
        elif args.action == "profile":
            answer = patch.profile(point(args.ijk, patch.image.shape))
        else:
            from scripts.dura_view import montage

            masks = patch.compare(args.run)[1:] if args.run else (patch.dura,)
            center = args.ijk or [n // 2 for n in patch.image.shape]
            png = montage(patch.image, masks, point(center, patch.image.shape))
            with Path(args.png).open("xb") as output:
                output.write(png)
            answer = dict(
                rows=list(AXES), ijk=center, columns=["MRI", "SIAM", "Proposal"][: len(masks) + 1]
            )
    print(json.dumps(answer, indent=2, allow_nan=False))


if __name__ == "__main__":
    cli()
