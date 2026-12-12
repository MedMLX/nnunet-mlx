"""nnU-Net liver and liver-cancer CT segmentation, MedMLX model ``nnunet-liver``."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Literal

from medmlx_core.errors import InvalidInputError
from medmlx_core.files import PathLike
from medmlx_core.weights import model_folder

from nnunet_mlx import medmlx
from nnunet_mlx.medmlx_types import RunResult
from nnunet_mlx.named_models import READINESS

if TYPE_CHECKING:
    from medmlx_core.declarations import EstimateImage


MODEL = {
    "id": "nnunet-liver", "label": "nnU-Net liver CT", "task": "segmentation",
    "readiness": READINESS,
    "run": "nnunet_mlx.named_models.liver:run",
    "estimate_peak_bytes": "nnunet_mlx.named_models.liver:estimate_peak_bytes",
    "validate_arguments": "nnunet_mlx.named_models.liver:validate_arguments",
    "cohort": "nnunet_mlx.named_models.liver:load_model",
    # Measured MLX peak for a 768x768x101 abdominal CT; larger inputs need more.
    "peak_memory_gb": 5.6,
    "summary": "Liver and liver cancer segmentation of one CT volume.",
    "labels": {"1": "liver", "2": "cancer"},
    "example_arguments": {
        "image_path": "abdomen_ct.nii.gz",
        "output_dir": "liver_out",
    },
}


def _patch(edge: object, precision: object) -> tuple[int, int, int] | None:
    """The released liver encoder downsamples five times, with a 3D bottleneck."""
    if precision not in ("fast-fp32", "fast-fp16"):
        raise InvalidInputError("precision must be fast-fp32 or fast-fp16")
    if edge is None:
        return None
    if type(edge) is not int or edge < 64 or edge % 32:
        raise InvalidInputError("patch_size must be a multiple of 32 voxels, at least 64")
    return (edge, edge, edge)


def validate_arguments(*, patch_size: object, precision: object, **_: object) -> None:
    """Validate the tiling and arithmetic options before resolving model weights."""
    _patch(patch_size, precision)


def estimate_peak_bytes(
    *, arguments: Mapping[str, object], images: Sequence[EstimateImage],
    device: Mapping[str, object],
) -> int | None:
    """Estimate active MLX allocation bytes for the released liver model on M5 Max.

    Header extents approximate the nonzero crop before resampling to the released
    plan's spacing. The estimate combines resident input, rolling blend slabs and
    a precision-specific tile working set. Coefficients and scope are in docs/technical.md.
    """
    if device.get("device_name") != "Apple M5 Max" or arguments.get("weights_path") is not None:
        return None
    if len(images) != 1 or images[0]["parameter"] != "image_path":
        return None
    shape, spacing = images[0]["shape"], images[0]["spacing_mm"]
    if len(shape) != 3 or spacing is None:
        return None
    tile = _patch(arguments.get("patch_size"), arguments["precision"])
    edge = tile[0] if tile is not None else 128
    if edge > 160:
        return None
    # SimpleITK reads x/y/z; the network scans z slabs on a 1 x 0.7676 x 0.7676 mm grid.
    target = (0.767578125, 0.767578125, 1.0)
    extents = [n * mm / dest for n, mm, dest in zip(shape, spacing, target, strict=True)]
    if not all(math.isfinite(n) and 0 < n < 2**31 for n in extents):
        return None
    x, y, z = (max(edge, round(n)) for n in extents)
    if arguments["precision"] == "fast-fp16":
        fixed_bytes, tile_bytes_per_voxel, mirror_bytes = 673_000_000, 813, 208_000_000
    else:
        fixed_bytes, tile_bytes_per_voxel, mirror_bytes = 712_000_000, 994, 459_000_000
    if arguments["use_mirroring"]:
        fixed_bytes += mirror_bytes
    return fixed_bytes + tile_bytes_per_voxel * edge**3 + (4 * z + 16 * edge) * x * y


def run(
    *, image_path: PathLike, output_dir: PathLike, weights_path: PathLike | None = None,
    overwrite: bool = False, use_mirroring: bool = True, step_fraction: float = 0.5,
    patch_size: int | None = None, precision: Literal["fast-fp32", "fast-fp16"] = "fast-fp32",
) -> RunResult:
    """Segment liver (1) and liver cancer (2) in one CT, on the CT's grid.

    The defaults run the released configuration: three-axis mirroring (eight
    network passes per tile) and a 0.5 step. ``use_mirroring=False`` runs one pass
    per tile and a larger ``step_fraction`` runs fewer tiles; both change the
    prediction.

    Args:
        image_path: CT NIfTI volume in Hounsfield units.
        output_dir: Folder for ``mask.nii.gz``; created if missing.
        weights_path: Model folder; omitted weights download MedMLX/nnunet-liver-mlx.
        overwrite: Replace an existing mask; input/output aliases are always refused.
        use_mirroring: Average the checkpoint's test-time flips.
        step_fraction: Sliding-window step as a fraction of the patch, in (0, 1].
        patch_size: Cubic inference tile edge in voxels. Defaults to the checkpoint plan
            (128 for the released weights). Changing the tile can change predictions.
        precision: Fast FP32 or fast FP16 inference arithmetic.
    """
    tile = _patch(patch_size, precision)
    return medmlx.segment_case(
        weights_path=lambda: model_folder("nnunet-liver", weights_path),
        image_paths=[image_path], output_dir=output_dir,
        configuration="3d_fullres", overwrite=overwrite,
        patch_size=tile, precision=precision,
        grid_of="image_path", use_mirroring=use_mirroring, step_fraction=step_fraction,
    )


class LiverModel:
    """The liver model loaded once; :meth:`run` takes the per-CT arguments."""

    def __init__(self, model: medmlx.NnUNetModel) -> None:
        """Own ``model``, released by :meth:`close`."""
        self._model = model

    def run(
        self, *, image_path: PathLike, output_dir: PathLike, overwrite: bool = False,
    ) -> RunResult:
        """Segment one CT with the loaded model; see :func:`run`.

        Raises:
            RuntimeError: The model is closed.
        """
        return self._model.segment_case(
            image_paths=[image_path], output_dir=output_dir, overwrite=overwrite,
            grid_of="image_path",
        )

    def close(self) -> None:
        """Release the model; later :meth:`run` calls raise ``RuntimeError``."""
        self._model.close()

    def __enter__(self) -> LiverModel:
        """Return this model for a ``with`` block that closes it on exit."""
        return self

    def __exit__(self, *args: object) -> None:
        """Close the model."""
        self.close()


def load_model(
    *, weights_path: PathLike | None = None, use_mirroring: bool = True,
    step_fraction: float = 0.5, patch_size: int | None = None,
    precision: Literal["fast-fp32", "fast-fp16"] = "fast-fp32",
) -> LiverModel:
    """Load the liver model once to segment several CTs, or for a MedMLX cohort.

    The arguments mean what they mean in :func:`run`.
    """
    tile = _patch(patch_size, precision)
    folder = model_folder("nnunet-liver", weights_path)
    return LiverModel(medmlx.load_model(
        weights_path=folder, configuration="3d_fullres",
        use_mirroring=use_mirroring, step_fraction=step_fraction,
        patch_size=tile, precision=precision,
    ))
