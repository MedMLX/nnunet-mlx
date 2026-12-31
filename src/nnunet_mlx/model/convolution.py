"""3-D convolution dispatch for channels-last inference.

Chooses between packed M5 convolutions, direct Metal kernels and ``mx.conv3d`` from
exact layer shapes, dtypes and the GPU generation. Every path returns the unbiased
convolution; the caller adds the bias during normalization.
"""

from __future__ import annotations

import weakref
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from math import prod
from typing import TYPE_CHECKING

from medmlx_core.nax_conv import (
    PackedWeightCache,
    nax_available,
    nax_conv3d,
    nax_conv3d_beneficial,
    nax_eligible,
    nax_single_slab,
    pack_weight,
)
from medmlx_core.nax_dual_conv import nax_conv3d_with_sums, nax_dual_conv3d, supports_nax_sums
from medmlx_core.runtime import apple_gpu_generation, tf32_active
from medmlx_core.small_channel_conv import (
    small_channel_conv3d,
    small_channel_conv3d_eligible,
)

from nnunet_mlx.kernels.metal_conv3d_32 import (
    bottleneck_conv3d,
    conv3d_32,
    conv3d_to_16,
    wide_conv3d,
)
from nnunet_mlx.kernels.metal_single_channel_conv import single_channel_conv3d, stem_with_sums
from nnunet_mlx.runtime import import_mlx

if TYPE_CHECKING:
    from mlx.core import Dtype, array
    from mlx.nn import Conv3d

type LayerInput = array | tuple[array, array]

PACKED_WEIGHTS = PackedWeightCache()
_SPLIT_WEIGHT_CACHE: dict[tuple[int, int, int, object], tuple[weakref.ref[array], array]] = {}
_ZERO_BIAS_CACHE: dict[tuple[int, object], array] = {}


@dataclass(slots=True)
class CompiledTrace:
    """Record whether a traced forward reached a layer that must evaluate internally."""

    needs_evaluation: bool = False


_COMPILED_TRACE: ContextVar[CompiledTrace | None] = ContextVar("_COMPILED_TRACE", default=None)


@contextmanager
def compiled_trace(trace: CompiledTrace) -> Generator[None]:
    """Collect layers that cannot be traced while MLX compiles a forward."""
    token = _COMPILED_TRACE.set(trace)
    try:
        yield
    finally:
        _COMPILED_TRACE.reset(token)


def _traceable_nax(
    conv: Conv3d, values: array, weight: array, *, in_channels: int, exact: bool,
) -> bool:
    """Reject packed layers that evaluate between slabs, which MLX cannot trace."""
    trace = _COMPILED_TRACE.get()
    if trace is None or nax_single_slab(
        int(values.shape[0]), int(values.shape[1]), int(values.shape[2]), int(values.shape[3]),
        in_channels, exact=exact, stride=conv.stride, channels_last=True,
        out_channels=int(weight.shape[0]),
    ):
        return True
    trace.needs_evaluation = True
    return False


def zero_bias(channels: int, dtype: Dtype) -> array:
    """Return a cached zero-bias vector for ``nax_conv3d``."""
    key = (channels, dtype)
    hit = _ZERO_BIAS_CACHE.get(key)
    if hit is not None:
        return hit
    zeros = _mx().zeros((channels,), dtype=dtype)
    _ZERO_BIAS_CACHE[key] = zeros
    return zeros


def split_packed_weight(
    weight: array, start: int, end: int, *, dtype: Dtype | None = None
) -> array:
    """Return the cached packed NAX weight for ``weight[..., start:end]``."""
    mx = _mx()
    target_dtype = weight.dtype if dtype is None else dtype
    key = (id(weight), start, end, target_dtype)
    hit = _SPLIT_WEIGHT_CACHE.get(key)
    if hit is not None and hit[0]() is weight:
        return hit[1]
    sliced = mx.contiguous(weight[..., start:end])
    source = sliced if sliced.dtype == target_dtype else sliced.astype(target_dtype)
    packed = pack_weight(source, mx, layout="ndhwc")
    ref_holder: list[weakref.ref[array]] = []

    def _evict(_dead: weakref.ref[array]) -> None:
        current = _SPLIT_WEIGHT_CACHE.get(key)
        if current is not None and ref_holder and current[0] is ref_holder[0]:
            _SPLIT_WEIGHT_CACHE.pop(key, None)

    entry_ref = weakref.ref(weight, _evict)
    ref_holder.append(entry_ref)
    _SPLIT_WEIGHT_CACHE[key] = (entry_ref, packed)
    return packed


def nax_applies(
    conv: Conv3d,
    values: array,
    weight: array,
    *,
    in_channels: int | None = None,
    compute_fp16: bool = False,
) -> bool:
    """Return whether ``nax_conv3d`` supports and speeds up this 3x3x3 layer."""
    mx = _mx()
    if values.ndim != 5 or weight.dtype not in (mx.float32, mx.float16):
        return False
    if values.dtype != (mx.float16 if compute_fp16 else weight.dtype):
        return False
    if not (all_ones(conv.stride) and all_ones(conv.padding) and all_ones(conv.dilation)):
        return False
    if not (nax_available(mx) and nax_eligible(weight, layout="ndhwc")):
        return False
    spatial = (int(values.shape[1]), int(values.shape[2]), int(values.shape[3]))
    channels = int(values.shape[-1]) if in_channels is None else in_channels
    exact = values.dtype == mx.float32
    return nax_conv3d_beneficial(
        spatial,
        channels,
        int(weight.shape[0]),
        stride=conv.stride,
        dtype_bits=32 if exact else 16,
    ) and _traceable_nax(conv, values, weight, in_channels=channels, exact=exact)


def _convolve_part_fp16(conv: Conv3d, values: array, weight: array) -> array:
    """Dispatch FP16 3-D convolution to NAX or native MLX ``mx.conv3d``."""
    mx = _mx()
    if nax_applies(conv, values, weight, compute_fp16=True):
        packed = PACKED_WEIGHTS.get(
            weight, layout="ndhwc", dtype=mx.float16, mx=mx,
        )
        bias = zero_bias(int(weight.shape[0]), mx.float16)
        return nax_conv3d(values, packed, bias, layout="ndhwc", mx=mx)
    return mx.conv3d(
        values, weight.astype(mx.float16), conv.stride, conv.padding, conv.dilation,
    )


def large_nax_grid(x: array) -> bool:
    """Use the M5 Max tile schedule only for large, aligned FP32 inference grids."""
    if x.ndim != 5 or x.shape[0] not in (1, 2, 4):
        return False
    # The 32-channel decoder handles tiles that straddle two MRI rows.
    # The ordered sums still require complete 256-voxel groups.
    if x.shape[3] % (16 if x.shape[-1] == 32 else 32):
        return False
    spatial = prod(x.shape[1:4])
    return (
        spatial >= 2**19 and x.shape[0] * spatial * max(32, x.shape[-1]) < 2**32
        and spatial % 256 == 0 and x.dtype == _mx().float32
        and nax_available(_mx()) and apple_gpu_generation(_mx()) == 17
        and not tf32_active()
    )


def convolve_with_sums(conv: Conv3d, values: LayerInput) -> tuple[array, array]:
    """Pack the two decoder filters independently to preserve the sum's rounding."""
    mx = _mx()
    weight = conv.weight
    if isinstance(values, tuple):
        x, right = values
        channels = x.shape[-1]
        packed = split_packed_weight(weight, 0, channels)
        skip = (right, split_packed_weight(weight, channels, 2 * channels))
    else:
        x = values
        packed = PACKED_WEIGHTS.get(weight, layout="ndhwc", mx=mx)
        skip = None
    return nax_conv3d_with_sums(x, packed, conv.bias, skip=skip, mx=mx)


def convolve_for_norm(
    conv: Conv3d, values: LayerInput, *, compute_fp16: bool,
) -> tuple[array, array | None]:
    """Collect ordered sums while the convolution output is still in cache."""
    x = values[0] if isinstance(values, tuple) else values
    weight = conv.weight
    channels = x.shape[-1]
    if (
        not isinstance(values, tuple) and not compute_fp16 and not conv.training
        and weight.shape == (32, 3, 3, 3, 1) and "bias" in conv
        and conv.bias.shape == (32,) and conv.bias.dtype == x.dtype
        and large_nax_grid(x) and single_channel_kernel_applies(conv, x)
    ):
        return stem_with_sums(x, weight, conv.bias)
    if (
        not compute_fp16 and not conv.training and "bias" in conv
        and supports_nax_sums(x.shape)
        and (x.shape == (1, 128, 128, 128, 32) or large_nax_grid(x))
        and x.dtype == _mx().float32
        and conv.bias.shape == (channels,) and conv.bias.dtype == x.dtype
        and weight.shape == (
            channels, 3, 3, 3, 2 * channels if isinstance(values, tuple) else channels,
        )
        and (not isinstance(values, tuple) or (
            values[1].shape == x.shape and values[1].dtype == x.dtype
        ))
        and nax_applies(conv, x, weight)
    ):
        return convolve_with_sums(conv, values)
    return unbiased_convolution(conv, values, compute_fp16=compute_fp16), None


def _use_wide_strips(conv: Conv3d) -> bool:
    """Only the M1 generation has been qualified for these register tiles."""
    return (
        not conv.training
        and apple_gpu_generation(_mx()) == 13
        and not tf32_active()
    )


def _wide_conv_applies(conv: Conv3d, values: LayerInput) -> bool:
    """Use direct FP32 strips on the measured liver and pancreas stages."""
    first = values[0] if isinstance(values, tuple) else values
    if first.shape not in (
        (1, 96, 96, 96, 64), (1, 48, 48, 48, 128), (1, 24, 24, 24, 256),
        (1, 64, 64, 64, 64), (1, 32, 32, 32, 128),
    ):
        return False
    channels = first.shape[-1]
    inputs = channels
    if isinstance(values, tuple):
        if first.shape != values[1].shape or first.dtype != values[1].dtype:
            return False
        inputs *= 2
    mx = _mx()
    return (
        conv.weight.shape == (channels, 3, 3, 3, inputs)
        and first.dtype == conv.weight.dtype == mx.float32
        and all_ones(conv.stride) and all_ones(conv.dilation) and all_ones(conv.padding)
        and _use_wide_strips(conv)
    )


def unbiased_convolution(
    conv: Conv3d, values: array | tuple[array, array], *, compute_fp16: bool = False
) -> array:
    """Apply ``conv`` without its bias to ``values`` or to a channel-concatenated pair.

    On Apple M5 GPUs, qualified 3x3x3 stride-1 layers dispatch through
    ``medmlx_core.nax_conv.nax_conv3d`` with cached packed weights. Decoder
    pairs at qualified 32- and 64-channel stages feed one dual-input kernel.
    Other aligned 3x3x3 pairs use two split NAX calls. One-channel 3x3x3 FP32
    stems stay on ``small_channel_conv3d`` (bit-identical to ``mx.conv3d``);
    2..4-channel FP32 stems use ``nax_conv3d`` on M5 and ``small_channel_conv3d``
    on M1--M4. Under ``fast-fp16``, 3-D layers with ``C_in > 1`` run in FP16 and
    cast back to FP32 before normalization.
    """
    mx = _mx()
    weight = conv.weight
    if not compute_fp16 and _wide_conv_applies(conv, values):
        return wide_conv3d(values, weight)
    if (
        not compute_fp16 and weight.shape[:4] == (16, 1, 3, 3)
        and _in_plane_conv_applies(conv, values)
    ):
        if not isinstance(values, tuple) and values.shape[-1] == 1:
            # The depth-one stem treats every plane independently. Restore
            # the tile axis before computing per-volume normalization.
            planes = mx.reshape(values, (-1, *values.shape[2:]))
            result = mx.conv2d(planes, weight[:, 0], padding=1)
            return mx.reshape(result, (*values.shape[:2], *result.shape[1:]))
        return conv3d_to_16(values, weight)
    if not isinstance(values, tuple):
        if single_channel_kernel_applies(conv, values):
            return single_channel_conv3d(values, weight)
        if (
            compute_fp16
            and values.ndim == 5
            and values.dtype == mx.float32
            and int(values.shape[-1]) > 1
        ):
            return _convolve_part_fp16(conv, values.astype(mx.float16), weight).astype(mx.float32)
        return _convolve_part(conv, values, weight)
    first, second = values
    c_first = int(first.shape[-1])
    c_second = int(second.shape[-1])
    # These high-resolution decoder stages benefit from reading both inputs
    # directly. Larger channel counts retain the existing split-NAX dispatch.
    if (
        first.shape == second.shape and first.dtype == second.dtype == mx.float32
        and c_first == int(weight.shape[0]) and c_first in (32, 64)
        and first.size // (first.shape[0] * c_first) >= 32768
        and nax_applies(conv, first, weight, in_channels=c_first)
    ):
        dtype = mx.float16 if compute_fp16 else mx.float32
        return nax_dual_conv3d(
            first, second, split_packed_weight(weight, 0, c_first, dtype=dtype),
            split_packed_weight(weight, c_first, c_first + c_second, dtype=dtype),
            compute_fp16=compute_fp16, mx=mx,
        )
    if (
        compute_fp16
        and first.ndim == 5
        and first.dtype == mx.float32
        and second.dtype == mx.float32
    ):
        first16 = first.astype(mx.float16)
        second16 = second.astype(mx.float16)
        if (
            c_first % 16 == 0
            and c_second % 16 == 0
            and nax_applies(conv, first16, weight, in_channels=c_first, compute_fp16=True)
            and nax_applies(conv, second16, weight, in_channels=c_second, compute_fp16=True)
        ):
            packed_first = split_packed_weight(weight, 0, c_first, dtype=mx.float16)
            packed_second = split_packed_weight(
                weight, c_first, int(weight.shape[-1]), dtype=mx.float16
            )
            bias = zero_bias(int(weight.shape[0]), mx.float16)
            return (
                nax_conv3d(first16, packed_first, bias, layout="ndhwc", mx=mx).astype(
                    mx.float32
                )
                + nax_conv3d(second16, packed_second, bias, layout="ndhwc", mx=mx).astype(
                    mx.float32
                )
            )
        joined = mx.concatenate((first16, second16), axis=-1)
        return _convolve_part_fp16(conv, joined, weight).astype(mx.float32)
    if (
        c_first % 16 == 0
        and c_second % 16 == 0
        and nax_applies(conv, first, weight, in_channels=c_first)
        and nax_applies(conv, second, weight, in_channels=c_second)
    ):
        packed_first = split_packed_weight(weight, 0, c_first)
        packed_second = split_packed_weight(weight, c_first, int(weight.shape[-1]))
        bias = zero_bias(int(weight.shape[0]), first.dtype)
        return (
            _native_nax(conv, first, packed_first, bias)
            + _native_nax(conv, second, packed_second, bias)
        )
    if not _split_concatenated_input(conv, values):
        concatenated = mx.concatenate(values, axis=-1)
        return _convolve_part(conv, concatenated, weight)
    return _convolve_part(conv, first, weight[..., :c_first]) + _convolve_part(
        conv, second, weight[..., c_first:]
    )


def _native_nax(conv: Conv3d, values: array, packed: array, bias: array) -> array:
    """Keep the same tap sums as a single forward for native FP32 inference batches."""
    mx = _mx()
    independent = not conv.training and values.shape[0] in (2, 4) and values.dtype == mx.float32
    return nax_conv3d(values, packed, bias, layout="ndhwc", match_single=independent, mx=mx)


def _convolve_part(conv: Conv3d, values: array, weight: array) -> array:
    """Dispatch 3-D convolution to NAX, small-channel, or tiled Metal kernels."""
    mx = _mx()
    if nax_applies(conv, values, weight):
        packed = PACKED_WEIGHTS.get(weight, layout="ndhwc", mx=mx)
        bias = zero_bias(int(weight.shape[0]), values.dtype)
        return _native_nax(conv, values, packed, bias)
    if small_channel_conv3d_eligible(
        values,
        weight,
        layout="ndhwc",
        padding=conv.padding,
        stride=conv.stride,
        dilation=conv.dilation,
    ):
        return small_channel_conv3d(values, weight, layout="ndhwc", mx=mx)
    if _conv3d_to_16_applies(conv, values, weight):
        return conv3d_to_16(values, weight)
    if (
        conv.stride == (2, 2, 2) and not conv.training
        and all_ones(conv.padding) and all_ones(conv.dilation) and nax_available(mx)
        and not tf32_active()
    ):
        result = bottleneck_conv3d(values, weight)
        if result is not None:
            return result
    if (
        values.shape in (
            (1, 48, 48, 48, 32), (1, 128, 128, 128, 32), (1, 192, 192, 192, 32),
        )
        and weight.shape == (32, 3, 3, 3, 32)
        and values.dtype == weight.dtype == mx.float32
        and all_ones(conv.stride)
        and all_ones(conv.dilation)
        and all_ones(conv.padding)
    ):
        if values.shape[3] >= 128 and _use_wide_strips(conv):
            return wide_conv3d(values, weight)
        if values.shape[3] != 192:
            return conv3d_32(values, weight)
    return mx.conv3d(values, weight, conv.stride, conv.padding, conv.dilation)


def _in_plane_conv_applies(conv: Conv3d, values: LayerInput) -> bool:
    """Restrict 1x3x3 dispatch to the measured full-resolution FP32 layers."""
    first = values[0] if isinstance(values, tuple) else values
    if (
        first.ndim != 5 or first.shape[1] not in (64, 80, 96)
        or (first.shape[0] != 1 and (first.shape[0] != 4 or conv.training))
        or first.shape[2:4] != (96, 96)
        or first.dtype != _mx().float32 or conv.weight.dtype != first.dtype
        or conv.padding != (0, 1, 1) or not all_ones(conv.stride) or not all_ones(conv.dilation)
    ):
        return False
    if isinstance(values, tuple):
        return (
            first.shape[-1] == 16 and conv.weight.shape[-1] == 32
            and values[1].shape == first.shape and values[1].dtype == first.dtype
        )
    return first.shape[-1] in (1, 16) and conv.weight.shape[-1] == first.shape[-1]


def _conv3d_to_16_applies(conv: Conv3d, values: array, weight: array) -> bool:
    """Select the two 16-output convolutions compared with native MLX at 96³."""
    if values.shape[:4] != (1, 96, 96, 96) or values.shape[-1] not in (16, 32):
        return False
    mx = _mx()
    return (
        weight.shape == (16, 3, 3, 3, values.shape[-1])
        and values.dtype == weight.dtype == mx.float32
        and all_ones(conv.stride)
        and all_ones(conv.dilation)
        and all_ones(conv.padding)
    )


def single_channel_kernel_applies(conv: Conv3d, values: array) -> bool:
    """Return whether ``conv`` is the one-channel convolution compared bit for bit with MLX.

    This covers the first convolution of the released liver model (32
    outputs) and the narrower native training plans (16 outputs). MLX 0.32.5
    pads one input channel to 16; the direct kernel matched the native
    result on CT tiles and odd-sized batches. Other output counts can select
    different MLX tiles and keep the native path. The direct output index
    is uint32; use MLX when the output would exceed its range.
    """
    mx = _mx()
    return (
        values.ndim == 5
        and values.shape[-1] == 1
        and values.dtype == mx.float32
        and conv.weight.dtype == mx.float32
        and conv.weight.shape[0] in (16, 32)
        and tuple(conv.weight.shape[1:]) == (3, 3, 3, 1)
        and values.size * conv.weight.shape[0] < (1 << 32)
        and all_ones(conv.stride)
        and all_ones(conv.padding)
        and all_ones(conv.dilation)
    )


def all_ones(setting: int | tuple[int, ...]) -> bool:
    """Return whether a convolution setting is 1 on every axis.

    ``mlx.nn.Conv3d`` stores stride and padding as tuples and leaves dilation
    as passed, an integer by default.
    """
    return setting == 1 if isinstance(setting, int) else all(item == 1 for item in setting)


def _split_concatenated_input(conv: Conv3d, parts: tuple[array, array]) -> bool:
    """Return whether per-part convolution avoids MLX's oversized 3-D output tiles.

    Mirrors the tile choice in MLX 0.32.5 ``implicit_gemm_conv_3D_gpu``: 64-row
    tiles (and therefore 64-column tiles) when the input has at least 64
    channels and the output at least 8192 voxels. With 17 to 32 output channels
    and parts of fewer than 64 channels (multiples of 16, so each part stays on
    the implicit-GEMM path), every part runs on 32-wide tiles instead.
    """
    channels = [int(part.shape[-1]) for part in parts]
    output_channels = int(conv.weight.shape[0])
    voxels = int(parts[0].size // (parts[0].shape[0] * channels[0]))
    return (
        sum(channels) >= 64
        and 16 < output_channels <= 32
        and all(value < 64 and value % 16 == 0 for value in channels)
        and voxels >= 8192
    )


def _mx():
    """Resolve the admitted MLX runtime for graph operations."""
    mx, _ = import_mlx()
    return mx
