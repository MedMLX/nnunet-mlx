"""Serve one prepared SIAM case to a local MCP client over stdio."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from importlib import import_module
from pathlib import Path
from typing import Literal, Protocol, cast
from uuid import uuid4

from scripts.dura_pilot import Case, Patch, Point, Record, gaps, point, save_json
from scripts.dura_view import montage


class Server(Protocol):
    """The optional MCP 2.x SDK surface used by this script."""

    def add_tool(self, fn: Callable[..., object], *, structured_output: bool) -> None: ...
    def run(self) -> None: ...


def serve(case: Case, directory: Path) -> None:
    """Expose only session-owned patch and edit IDs, never arbitrary file operations."""
    server = cast(
        Server,
        import_module("mcp.server.mcpserver").MCPServer(
            "dura-pilot",
            instructions="All IJK coordinates are zero-based file indices. "
            "Inspect the MRI before marking. Review every proposal. No whole-head writeback.",
        ),
    )
    image = import_module("mcp.server.mcpserver.utilities.types").Image
    directory.mkdir(parents=True, exist_ok=False)
    patches: dict[str, Patch] = {}
    edits: dict[str, tuple[Patch, Path]] = {}

    def find_uncertain_regions(limit: int = 8) -> list[Record]:
        """Suggest native centers at SIAM gaps near GM. Support counts are geometric heuristics."""
        return gaps(case, limit)

    def inspect_region(
        ijk: Point, axis: Literal["i", "j", "k"], cursor: Point | None = None
    ) -> list[object]:
        """Crop at native ijk, with axis through the sheet. Optional cursor is patch-local.

        Rows show i, j and k sections. MRI is left and SIAM right. Remaining indices
        increase rightward then upward. Use the returned patch ID for subsequent calls.
        """
        key = uuid4().hex
        out = directory / key
        case.patch(out, point(ijk, case.native.shape), axis)
        patch = Patch.load(out)
        pos = cursor or tuple(n // 2 for n in patch.image.shape)
        local = point(pos, patch.image.shape)
        data = montage(patch.image, [patch.dura], local)
        patches[key] = patch
        return [
            json.dumps(
                dict(
                    patch=key,
                    shape=patch.image.shape,
                    axis=axis,
                    start_ijk=patch.info["start_ijk"],
                    cursor=local,
                )
            ),
            image(data=data),
        ]

    def sample_intensity_profile(patch: str, ijk: Point) -> Record:
        """Read T1, SIAM tissue and both dura groups along the patch depth through local ijk."""
        return patches[patch].profile(ijk)

    def refine_dura(
        patch: str,
        positive: list[Point],
        negative: list[Point],
        cap_mm: float = 1.5,
        include_head: bool = False,
        gaps_only: bool = False,
    ) -> Record:
        """Use local points. With gaps_only, mark each gap and preserve all labeled columns."""
        current = patches[patch]
        key = uuid4().hex
        run = current.root / key
        summary = current.edit(
            run, positive, negative, cap_mm=cap_mm, include_head=include_head, gaps_only=gaps_only
        )
        edits[key] = current, run
        return dict(edit=key, **summary)

    def compare_masks(edit: str, ijk: Point) -> list[object]:
        """Show MRI, SIAM and proposal at local ijk in rows i, j, k. Report changed voxels."""
        patch, run = edits[edit]
        info, base, proposal = patch.compare(run)
        png = montage(patch.image, [base, proposal], point(ijk, patch.image.shape))
        return [json.dumps({k: v for k, v in info.items() if k != "patch"}), image(data=png)]

    def request_review(edit: str, ijk: Point, reason: str) -> Record:
        """Flag one edit in its local folder with a reason and three views. Sends nothing."""
        patch, run = edits[edit]
        local = point(ijk, patch.image.shape)
        _, base, proposal = patch.compare(run)
        note: Record = dict(edit=edit, ijk=local, reason=reason)
        png = montage(patch.image, [base, proposal], local)
        with (run / "review.png").open("xb") as f:
            f.write(png)
        save_json(run / "review.json", note)
        return note

    for tool in (
        find_uncertain_regions,
        inspect_region,
        sample_intensity_profile,
        refine_dura,
        compare_masks,
        request_review,
    ):
        server.add_tool(tool, structured_output=False)
    server.run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("session", type=Path)
    args = parser.parse_args()
    serve(Case.load(args.case), args.session)
