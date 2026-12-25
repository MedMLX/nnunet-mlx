"""Native file-order MRI views for local review, with display-only smoothed contours."""

from collections.abc import Sequence
from io import BytesIO

import numpy as np
import numpy.typing as npt
from PIL import Image as Picture
from scipy import ndimage as ndi

from scripts.dura_sheet import Image, Mask

SIAM = (68, 207, 255)
PROPOSAL = (255, 193, 79)
SCALE = 8
type Window = tuple[float, float]


def window(image: Image) -> Window:
    low, high = np.percentile(image, (1, 99))
    if high <= low:
        raise ValueError("No usable MRI contrast in this patch.")
    return float(low), float(high)


def plane[T: np.generic](volume: npt.NDArray[T], axis: int, index: int) -> npt.NDArray[T]:
    """First remaining file index increases rightward, second upward."""
    return np.moveaxis(volume, axis, 0)[index, :, :].T[::-1, :]


def panels(
    image: Image, masks: Sequence[Mask], axis: int, index: int, limits: Window
) -> list[Picture.Image]:
    """Render equal-sized panels with one contrast window and transform."""
    low, high = limits
    pixels = np.clip((plane(image, axis, index) - low) * (255 / (high - low)), 0, 255).astype(
        np.uint8
    )
    h, w = pixels.shape
    size = (w * SCALE, h * SCALE)
    mri = Picture.fromarray(pixels).resize(size, Picture.Resampling.BICUBIC).convert("RGB")
    views = [mri]
    for mask, color in zip(masks, (SIAM, PROPOSAL), strict=False):
        small = plane(mask, axis, index).astype(np.float32)
        smooth = ndi.gaussian_filter(small, 0.45, mode="nearest")
        field = ndi.zoom(smooth, SCALE * 2, order=1, mode="nearest", grid_mode=True)
        inside = field >= 0.5
        border = ndi.maximum_filter(inside, 5) != ndi.minimum_filter(inside, 5)
        alpha = np.where(border, 235, np.where(inside, 46, 0)).astype(np.uint8)
        tint = Picture.fromarray(alpha).resize(size, Picture.Resampling.LANCZOS)
        panel = mri.copy()
        panel.paste(color, (0, 0, *size), tint)
        views.append(panel)
    return views


def montage(image: Image, masks: Sequence[Mask], ijk: Sequence[int]) -> bytes:
    """One row per slice axis (i, j, k), columns MRI, SIAM, optionally proposal."""
    limits = window(image)
    rows = [panels(image, masks, a, n, limits) for a, n in enumerate(ijk)]
    width = max(row[0].width for row in rows)
    result = Picture.new(
        "RGB", ((width + 4) * len(rows[0]) - 4, sum(row[0].height + 4 for row in rows) - 4)
    )
    y = 0
    for row in rows:
        for i, panel in enumerate(row):
            result.paste(panel, (i * (width + 4) + (width - panel.width) // 2, y))
        y += row[0].height + 4
    out = BytesIO()
    result.save(out, format="PNG")
    return out.getvalue()
