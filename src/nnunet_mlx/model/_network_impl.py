"""nnU-Net v2 2-D/3-D PlainConvUNet and ResidualEncoderUNet in MLX channels-last layout.

Activations are channels-last: (B, D, H, W, C) for 3-D and (B, H, W, C) for 2-D,
unlike upstream's channels-first (B, C, *spatial). Convolution weights use MLX's
(C_out, *kernel, C_in) layout. Native safetensors checkpoints use the parameter
names defined here. The forward returns the finest decoder logits.
"""

from __future__ import annotations

import weakref
from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
from math import prod
from typing import TYPE_CHECKING, cast

from medmlx_core.nax_conv import (
    nax_available,
    nax_conv3d,
    nax_conv3d_beneficial,
    nax_eligible,
    nax_single_slab,
    pack_weight,
)
from medmlx_core.nax_dual_conv import (
    SKIP_SHAPES,
    NaxActivation,
    nax_add_projected_skip,
    nax_conv3d_with_sums,
    nax_dual_conv3d,
    supports_nax_sums,
)
from medmlx_core.runtime import apple_gpu_generation, tf32_active
from medmlx_core.small_channel_conv import (
    small_channel_conv3d,
    small_channel_conv3d_eligible,
)

from nnunet_mlx.errors import ContractError
from nnunet_mlx.kernels.metal_conv3d_32 import (
    bottleneck_conv3d,
    conv3d_32,
    conv3d_to_16,
    wide_conv3d,
)
from nnunet_mlx.kernels.metal_native_norm import (
    instance_norm,
    instance_norm_parameters,
    projects_outputs,
)
from nnunet_mlx.kernels.metal_residual_ops import (
    avg_pool3d_2x2x2,
    project_2x2x2,
    unpack_conv_transpose_3d,
)
from nnunet_mlx.kernels.metal_single_channel_conv import single_channel_conv3d, stem_with_sums
from nnunet_mlx.model import network as _facade
from nnunet_mlx.model.topology import PlainConvUNetSpec, ResidualEncoderUNetSpec, SpatialShape
from nnunet_mlx.runtime import import_mlx

_, _nn = import_mlx()

if TYPE_CHECKING:
    from mlx.core import Dtype, array
    from mlx.nn import AvgPool2d, AvgPool3d, Conv2d, Conv3d
    from mlx.nn import Module as MlxModule
else:
    MlxModule = _nn.Module


type NetworkSpec = PlainConvUNetSpec | ResidualEncoderUNetSpec
type Network = PlainConvUNet | ResidualEncoderUNet
type ArrayTransform = Callable[[array], array]
type _LayerInput = array | tuple[array, array]


def _convolution(spatial_dims: int):
    """Select the native MLX convolution for two or three spatial dimensions."""
    return _nn.Conv2d if spatial_dims == 2 else _nn.Conv3d


def _transposed_convolution(spatial_dims: int):
    """Select the native MLX transposed convolution for the spatial dimensionality."""
    return _nn.ConvTranspose2d if spatial_dims == 2 else _nn.ConvTranspose3d


def _average_pool(spatial_dims: int):
    """Select the native MLX average pool for the spatial dimensionality."""
    return _nn.AvgPool2d if spatial_dims == 2 else _nn.AvgPool3d


class SpatialInstanceNorm(MlxModule):
    """Instance normalization over the spatial axes of a (B, *spatial, C) tensor.

    Statistics are per sample and per channel, with biased variance, as in
    ``torch.nn.InstanceNorm{2,3}d``; there are no running statistics. ``weight`` and
    ``bias`` exist only when ``affine`` is true. Inference uses Metal kernels.
    Training tracks gradients through MLX reductions and affine operations.
    """

    def __init__(self, dims: int, *, eps: float, affine: bool) -> None:
        """Configure channel count, epsilon and optional affine parameters."""
        super().__init__()
        if eps <= 0:
            raise ValueError("instance-normalization epsilon must be positive")
        self.dims = dims
        self.eps = eps
        self.use_differentiable_ops = False
        if affine:
            mx = _mx()
            self.weight = mx.ones((dims,))
            self.bias = mx.zeros((dims,))

    def __call__(self, values: array) -> array:
        """Validate channel layout and normalize each sample over its spatial axes."""
        return self.normalize(values)

    def normalize(
        self,
        values: array,
        *,
        input_bias: array | None = None,
        raw_sums: array | None = None,
        residual: array | None = None,
        negative_slope: float | None = None,
    ) -> array:
        """Normalize ``values + input_bias``, add optional ``residual`` and apply LeakyReLU.

        All three extras run inside the normalization kernels and give the same
        bits as separate bias addition, residual addition and ``leaky_relu``.
        """
        if values.ndim < 3:
            raise ValueError("instance normalization requires a spatial dimension")
        if values.shape[-1] != self.dims:
            raise ValueError(
                f"instance normalization expected {self.dims} channels, got {values.shape[-1]}"
            )
        if self.differentiable:
            if input_bias is not None:
                values = values + input_bias
            normalized = self._differentiable_normalize(values)
            if residual is not None:
                normalized = normalized + residual
            if negative_slope is not None:
                normalized = _nn.leaky_relu(normalized, negative_slope=negative_slope)
            return normalized
        return instance_norm(
            values, getattr(self, "weight", None), getattr(self, "bias", None), self.eps,
            input_bias=input_bias, raw_sums=raw_sums, residual=residual,
            negative_slope=negative_slope,
        )

    @property
    def differentiable(self) -> bool:
        """Select native operations with backward support during training."""
        return self.use_differentiable_ops or self.training

    def _differentiable_normalize(self, values: array) -> array:
        """Compute per-instance spatial statistics and the affine transform in float32."""
        mx = _mx()
        data = values.astype(mx.float32)
        axes = tuple(range(1, values.ndim - 1))
        centered = data - mx.mean(data, axis=axes, keepdims=True)
        variance = mx.mean(mx.square(centered), axis=axes, keepdims=True)
        normalized = centered * mx.rsqrt(variance + self.eps)
        if "weight" in self:
            normalized = normalized * self.weight + self.bias
        return normalized.astype(values.dtype)


def nonoverlapping_conv_transpose(
    values: array, weight: array, bias: array | None, *, compute_fp16: bool = False,
    settle: bool = False, fused_unpack: bool = False,
) -> array:
    """Project each voxel, then interleave its disjoint kernel block with the spatial axes.

    ``fused_unpack`` reorders the tiny weight so channels stay contiguous after
    ``matmul`` and interleaves, casts and adds bias in one Metal kernel (for
    inference, bit-identical to the unfused sequence). ``settle`` evaluates the
    unpacked output so the projection returns to the allocator before the caller
    proceeds.
    """
    mx = _mx()
    batch, *spatial, channels = values.shape
    outputs, *kernel, _ = weight.shape
    dims = len(spatial)
    fp16_compute = (
        compute_fp16
        and dims == 3
        and values.dtype == mx.float32
        and weight.dtype in (mx.float32, mx.float16)
    )
    active_values = values.astype(mx.float16) if fp16_compute else values
    active_weight = weight.astype(mx.float16) if fp16_compute else weight
    if (
        fused_unpack
        and dims == 3
        and outputs % 4 == 0
        and values.dtype == mx.float32
        and active_weight.dtype in (mx.float32, mx.float16)
        and (bias is None or bias.dtype == mx.float32)
    ):
        if (
            not fp16_compute and bias is not None and nax_available(mx) and not tf32_active()
            and (
                values.shape in ((1, 64, 64, 64, 64), (1, 32, 32, 32, 128))
                or apple_gpu_generation(mx) == 17
            )
        ):
            direct = project_2x2x2(values, weight, bias)
            if direct is not None:
                if settle:
                    mx.eval(direct)
                return direct
        weight_t = mx.reshape(mx.transpose(active_weight, (1, 2, 3, 0, 4)), (-1, channels)).T
        projected = mx.matmul(mx.reshape(active_values, (-1, channels)), weight_t)
        result = unpack_conv_transpose_3d(
            projected,
            bias,
            batch=int(batch),
            spatial=(int(spatial[0]), int(spatial[1]), int(spatial[2])),
            kernel=(int(kernel[0]), int(kernel[1]), int(kernel[2])),
            out_channels=int(outputs),
        )
        if settle:
            del projected
            mx.eval(result)
        return result
    weight_t = mx.reshape(active_weight, (-1, channels)).T
    projected = mx.matmul(mx.reshape(active_values, (-1, channels)), weight_t)
    blocks = mx.reshape(projected, (batch, *spatial, outputs, *kernel))
    # Adjacent input and kernel axes merge as input_index * stride + kernel_index.
    pairs = zip(range(1, dims + 1), range(dims + 2, 2 * dims + 2), strict=True)
    permutation = (0, *(axis for pair in pairs for axis in pair), dims + 1)
    extent = tuple(size * stride for size, stride in zip(spatial, kernel, strict=True))
    result = mx.reshape(mx.transpose(blocks, permutation), (batch, *extent, outputs))
    if settle:
        del projected, blocks
        mx.eval(result)
    if fp16_compute:
        result = result.astype(mx.float32)
    return result if bias is None else result + bias


class NonOverlappingConvTranspose3d(MlxModule):
    """3-D transposed convolution whose stride equals its kernel, computed as one matmul.

    With stride == kernel the output windows do not overlap, so each input voxel
    expands independently to a ``kernel_size`` block. Input (B, D, H, W, C_in) gives
    output (B, D * kD, H * kH, W * kW, C_out); the weight has MLX's transposed-conv
    layout (C_out, kD, kH, kW, C_in). Used instead of ``mlx.nn.ConvTranspose3d``
    because the native Metal transposed convolution drifts from the reference at
    intermediate stages (see ``_build_decoder_upsample``).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: SpatialShape,
        bias: bool,
    ) -> None:
        """Initialize transposed-convolution weights for disjoint output blocks."""
        super().__init__()
        initialized = _nn.ConvTranspose3d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=kernel_size,
            bias=bias,
        )
        self.weight = initialized.weight
        if bias:
            self.bias = initialized.bias
        self.compute_fp16 = False

    def __call__(self, values: array) -> array:
        """Expand input voxels by matmul and add optional channel bias."""
        return nonoverlapping_conv_transpose(
            values, self.weight, getattr(self, "bias", None), compute_fp16=self.compute_fp16,
            fused_unpack=not self.training,
        )

    def settled(self, values: array) -> array:
        """Apply the layer for inference, evaluating the unpacked output to free projection."""
        return nonoverlapping_conv_transpose(
            values, self.weight, getattr(self, "bias", None), compute_fp16=self.compute_fp16,
            settle=True, fused_unpack=not self.training,
        )


class ConvNorm(MlxModule):
    """Convolution (padding ``kernel // 2`` per axis) followed by instance norm."""

    _activates = False

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: SpatialShape,
        stride: SpatialShape,
        spec: NetworkSpec,
        bias: bool | None = None,
    ) -> None:
        """Build a padded convolution followed by spatial instance normalization."""
        super().__init__()
        self.conv = _convolution(spec.spatial_dims)(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=tuple(value // 2 for value in kernel_size),
            bias=spec.conv_bias if bias is None else bias,
        )
        self.norm = SpatialInstanceNorm(
            out_channels,
            eps=spec.norm_eps,
            affine=spec.norm_affine,
        )
        self._leaky_slope = spec.leaky_slope
        self.compute_fp16 = False

    def __call__(self, values: array) -> array:
        """Apply convolution and instance normalization to channels-last features."""
        return self._conv_norm(values)

    def concatenated(self, parts: tuple[array, array]) -> array:
        """Apply ``self`` to the channel concatenation of ``parts``."""
        return self._conv_norm(parts)

    def _conv_norm(self, values: array | tuple[array, array]) -> array:
        """Convolve ``values`` (or a concatenated pair), normalize and optionally activate.

        Native 3-D layers and 2-D inference pass the convolution bias and LeakyReLU to the
        normalization kernels, which gives the same bits as separate operations.
        Layers whose convolution or normalization was replaced (ordered
        arithmetic) run each operation separately.
        """
        conv, norm = self.conv, self.norm
        negative_slope = self._leaky_slope if self._activates else None
        # Ordered arithmetic swaps in a SpatialInstanceNorm subclass, hence the exact type.
        if (
            isinstance(conv, _nn.Conv3d)
            and type(norm) is SpatialInstanceNorm
            and not norm.differentiable
        ):
            convolved, sums = _convolve_for_norm(conv, values, compute_fp16=self.compute_fp16)
            return norm.normalize(
                convolved, raw_sums=sums,
                input_bias=conv.bias if "bias" in conv else None,
                negative_slope=negative_slope,
            )
        if isinstance(values, tuple):
            values = _mx().concatenate(values, axis=-1)
        if (
            type(conv) is _nn.Conv2d and not conv.training
            and type(norm) is SpatialInstanceNorm and not norm.differentiable
            and values.dtype == conv.weight.dtype == _mx().float32
        ):
            layer = cast("Conv2d", conv)
            return norm.normalize(
                _mx().conv2d(
                    values, layer.weight, layer.stride, layer.padding, layer.dilation, layer.groups,
                ),
                input_bias=conv.bias if "bias" in conv else None,
                negative_slope=negative_slope,
            )
        normalized = cast(ArrayTransform, norm)(cast(ArrayTransform, conv)(values))
        if negative_slope is None:
            return normalized
        return _nn.leaky_relu(normalized, negative_slope=negative_slope)

    def settled(self, inputs: list[_LayerInput]) -> array:
        """Apply the layer to the only entry of ``inputs`` and evaluate the result.

        ``inputs`` gives up its entry, and a native 3-D layer evaluates its
        convolution before normalization starts. Input buffers nothing else
        references therefore return to the allocator before the normalized
        output is allocated. The bits equal ``__call__``.
        """
        mx = _mx()
        conv, norm = self.conv, self.norm
        if (
            isinstance(conv, _nn.Conv3d)
            and type(norm) is SpatialInstanceNorm
            and not norm.differentiable
        ):
            convolved, sums = _convolve_for_norm(conv, inputs.pop(), compute_fp16=self.compute_fp16)
            mx.eval(convolved)
            result = norm.normalize(
                convolved, raw_sums=sums,
                input_bias=conv.bias if "bias" in conv else None,
                negative_slope=self._leaky_slope if self._activates else None,
            )
            del convolved
        else:
            result = self._conv_norm(inputs.pop())
        mx.eval(result)
        return result

    def with_residual(self, values: array, residual: array, *, negative_slope: float) -> array:
        """Apply conv-norm, add ``residual``, and apply LeakyReLU in one norm pass when eligible."""
        conv, norm = self.conv, self.norm
        if (
            isinstance(conv, _nn.Conv3d)
            and type(norm) is SpatialInstanceNorm
            and not norm.differentiable
            and residual.dtype == _mx().float32
        ):
            convolved = _unbiased_convolution(conv, values, compute_fp16=self.compute_fp16)
            if convolved.shape != residual.shape:
                raise ContractError("residual convolution and shortcut must share a shape")
            return norm.normalize(
                convolved,
                input_bias=conv.bias if "bias" in conv else None,
                residual=residual,
                negative_slope=negative_slope,
            )
        normalized = self._conv_norm(values)
        if normalized.shape != residual.shape:
            raise ContractError("residual convolution and shortcut must share a shape")
        return _nn.leaky_relu(normalized + residual, negative_slope=negative_slope)

    def settled_with_residual(
        self, inputs: list[_LayerInput], residual: list[array], *, negative_slope: float,
    ) -> array:
        """Inference form of ``with_residual`` that evaluates conv before fused norm+add+act."""
        mx = _mx()
        conv, norm = self.conv, self.norm
        if (
            isinstance(conv, _nn.Conv3d)
            and type(norm) is SpatialInstanceNorm
            and not norm.differentiable
            and residual[0].dtype == mx.float32
        ):
            convolved = _unbiased_convolution(conv, inputs.pop(), compute_fp16=self.compute_fp16)
            skip = residual.pop()
            if convolved.shape != skip.shape:
                raise ContractError("residual convolution and shortcut must share a shape")
            mx.eval(convolved)
            result = norm.normalize(
                convolved,
                input_bias=conv.bias if "bias" in conv else None,
                residual=skip,
                negative_slope=negative_slope,
            )
            del convolved, skip
            mx.eval(result)
            return result
        hidden = self.settled(inputs)
        skip = residual.pop()
        if hidden.shape != skip.shape:
            raise ContractError("residual convolution and shortcut must share a shape")
        total = hidden + skip
        del hidden, skip
        mx.eval(total)
        result = _nn.leaky_relu(total, negative_slope=negative_slope)
        del total
        mx.eval(result)
        return result


_SPLIT_WEIGHT_CACHE: dict[tuple[int, int, int, object], tuple[weakref.ref[array], array]] = {}
_ZERO_BIAS_CACHE: dict[tuple[int, object], array] = {}


@dataclass(slots=True)
class _CompiledTrace:
    """Record whether a traced forward reached a layer that must evaluate internally."""

    needs_evaluation: bool = False


_COMPILED_TRACE: ContextVar[_CompiledTrace | None] = ContextVar("_COMPILED_TRACE", default=None)


@contextmanager
def _compiled_trace(trace: _CompiledTrace) -> Generator[None]:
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


def _zero_bias(channels: int, dtype: Dtype) -> array:
    """Return a cached zero-bias vector for ``nax_conv3d``."""
    key = (channels, dtype)
    hit = _ZERO_BIAS_CACHE.get(key)
    if hit is not None:
        return hit
    zeros = _mx().zeros((channels,), dtype=dtype)
    _ZERO_BIAS_CACHE[key] = zeros
    return zeros


@lru_cache(maxsize=8)
def _scalar_f32(value: float) -> array:
    mx = _mx()
    return mx.array([value], dtype=mx.float32)


def _split_packed_weight(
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


def _nax_applies(
    conv: Conv3d,
    values: array,
    weight: array,
    *,
    in_channels: int | None = None,
) -> bool:
    """Return whether ``nax_conv3d`` supports and speeds up this 3x3x3 layer."""
    mx = _mx()
    if values.ndim != 5 or values.dtype != weight.dtype:
        return False
    if values.dtype not in (mx.float32, mx.float16):
        return False
    if not (_all_ones(conv.stride) and _all_ones(conv.padding) and _all_ones(conv.dilation)):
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


def _nax_applies_fp16(
    conv: Conv3d,
    values: array,
    weight: array,
    *,
    in_channels: int | None = None,
) -> bool:
    """Return whether FP16 ``nax_conv3d`` applies to this 3x3x3 layer with FP32 weights."""
    mx = _mx()
    if (
        values.ndim != 5
        or values.dtype != mx.float16
        or weight.dtype not in (mx.float32, mx.float16)
    ):
        return False
    if not (_all_ones(conv.stride) and _all_ones(conv.padding) and _all_ones(conv.dilation)):
        return False
    if not (nax_available(mx) and nax_eligible(weight, layout="ndhwc")):
        return False
    spatial = (int(values.shape[1]), int(values.shape[2]), int(values.shape[3]))
    channels = int(values.shape[-1]) if in_channels is None else in_channels
    return nax_conv3d_beneficial(
        spatial,
        channels,
        int(weight.shape[0]),
        stride=conv.stride,
        dtype_bits=16,
    ) and _traceable_nax(conv, values, weight, in_channels=channels, exact=False)


def configure_fast_fp16(model: Network) -> None:
    """Enable FP16 3-D convolution and transposed-conv compute while keeping weights in FP32."""
    if model.spec.spatial_dims != 3:
        raise ContractError("fast-fp16 inference is supported only for 3-D networks")
    model.inference_precision = "fast-fp16"
    for _, layer in model.named_modules():
        if isinstance(layer, (ConvNorm, NonOverlappingConvTranspose3d)):
            layer.compute_fp16 = True


def _convolve_part_fp16(conv: Conv3d, values: array, weight: array) -> array:
    """Dispatch FP16 3-D convolution to NAX or native MLX ``mx.conv3d``."""
    mx = _mx()
    if _nax_applies_fp16(conv, values, weight):
        packed = _facade.packed_weight_cache().get(
            weight, layout="ndhwc", dtype=mx.float16, mx=mx,
        )
        zero_bias = _zero_bias(int(weight.shape[0]), mx.float16)
        return nax_conv3d(values, packed, zero_bias, layout="ndhwc", mx=mx)
    return mx.conv3d(
        values, weight.astype(mx.float16), conv.stride, conv.padding, conv.dilation,
    )


def _large_nax_grid(x: array) -> bool:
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


def _convolve_with_sums(conv: Conv3d, values: _LayerInput) -> tuple[array, array]:
    """Pack the two decoder filters independently to preserve the sum's rounding."""
    mx = _mx()
    weight = conv.weight
    if isinstance(values, tuple):
        x, right = values
        channels = x.shape[-1]
        packed = _split_packed_weight(weight, 0, channels)
        skip = (right, _split_packed_weight(weight, channels, 2 * channels))
    else:
        x = values
        packed = _facade.packed_weight_cache().get(weight, layout="ndhwc", mx=mx)
        skip = None
    return nax_conv3d_with_sums(x, packed, conv.bias, skip=skip, mx=mx)


def _convolve_for_norm(
    conv: Conv3d, values: _LayerInput, *, compute_fp16: bool,
) -> tuple[array, array | None]:
    """Collect ordered sums while the convolution output is still in cache."""
    x = values[0] if isinstance(values, tuple) else values
    weight = conv.weight
    channels = x.shape[-1]
    if (
        not isinstance(values, tuple) and not compute_fp16 and not conv.training
        and weight.shape == (32, 3, 3, 3, 1) and "bias" in conv
        and conv.bias.shape == (32,) and conv.bias.dtype == x.dtype
        and _large_nax_grid(x) and _single_channel_kernel_applies(conv, x)
    ):
        return stem_with_sums(x, weight, conv.bias)
    if (
        not compute_fp16 and not conv.training and "bias" in conv
        and supports_nax_sums(x.shape)
        and (x.shape == (1, 128, 128, 128, 32) or _large_nax_grid(x))
        and x.dtype == _mx().float32
        and conv.bias.shape == (channels,) and conv.bias.dtype == x.dtype
        and weight.shape == (
            channels, 3, 3, 3, 2 * channels if isinstance(values, tuple) else channels,
        )
        and (not isinstance(values, tuple) or (
            values[1].shape == x.shape and values[1].dtype == x.dtype
        ))
        and _nax_applies(conv, x, weight)
    ):
        return _convolve_with_sums(conv, values)
    return _unbiased_convolution(conv, values, compute_fp16=compute_fp16), None


def _use_wide_strips(conv: Conv3d) -> bool:
    """Only the M1 generation has been qualified for these register tiles."""
    return (
        not conv.training
        and apple_gpu_generation(_mx()) == 13
        and not tf32_active()
    )


def _wide_conv_applies(conv: Conv3d, values: _LayerInput) -> bool:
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
        and _all_ones(conv.stride) and _all_ones(conv.dilation) and _all_ones(conv.padding)
        and _use_wide_strips(conv)
    )


def _unbiased_convolution(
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
        if _single_channel_kernel_applies(conv, values):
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
        and _nax_applies(conv, first, weight, in_channels=c_first)
    ):
        dtype = mx.float16 if compute_fp16 else mx.float32
        return nax_dual_conv3d(
            first, second, _split_packed_weight(weight, 0, c_first, dtype=dtype),
            _split_packed_weight(weight, c_first, c_first + c_second, dtype=dtype),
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
            and _nax_applies_fp16(conv, first16, weight, in_channels=c_first)
            and _nax_applies_fp16(conv, second16, weight, in_channels=c_second)
        ):
            packed_first = _split_packed_weight(weight, 0, c_first, dtype=mx.float16)
            packed_second = _split_packed_weight(
                weight, c_first, int(weight.shape[-1]), dtype=mx.float16
            )
            zero_bias = _zero_bias(int(weight.shape[0]), mx.float16)
            return (
                nax_conv3d(first16, packed_first, zero_bias, layout="ndhwc", mx=mx).astype(
                    mx.float32
                )
                + nax_conv3d(second16, packed_second, zero_bias, layout="ndhwc", mx=mx).astype(
                    mx.float32
                )
            )
        joined = mx.concatenate((first16, second16), axis=-1)
        return _convolve_part_fp16(conv, joined, weight).astype(mx.float32)
    if (
        c_first % 16 == 0
        and c_second % 16 == 0
        and _nax_applies(conv, first, weight, in_channels=c_first)
        and _nax_applies(conv, second, weight, in_channels=c_second)
    ):
        packed_first = _split_packed_weight(weight, 0, c_first)
        packed_second = _split_packed_weight(weight, c_first, int(weight.shape[-1]))
        zero_bias = _zero_bias(int(weight.shape[0]), first.dtype)
        return (
            _native_nax(conv, first, packed_first, zero_bias)
            + _native_nax(conv, second, packed_second, zero_bias)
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
    if _nax_applies(conv, values, weight):
        packed = _facade.packed_weight_cache().get(weight, layout="ndhwc", mx=mx)
        zero_bias = _zero_bias(int(weight.shape[0]), values.dtype)
        return _native_nax(conv, values, packed, zero_bias)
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
        and _all_ones(conv.padding) and _all_ones(conv.dilation) and nax_available(mx)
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
        and _all_ones(conv.stride)
        and _all_ones(conv.dilation)
        and _all_ones(conv.padding)
    ):
        if values.shape[3] >= 128 and _use_wide_strips(conv):
            return wide_conv3d(values, weight)
        if values.shape[3] != 192:
            return conv3d_32(values, weight)
    return mx.conv3d(values, weight, conv.stride, conv.padding, conv.dilation)


def _in_plane_conv_applies(conv: Conv3d, values: _LayerInput) -> bool:
    """Restrict 1x3x3 dispatch to the measured full-resolution FP32 layers."""
    first = values[0] if isinstance(values, tuple) else values
    if (
        first.ndim != 5 or first.shape[1] not in (64, 80, 96)
        or (first.shape[0] != 1 and (first.shape[0] != 4 or conv.training))
        or first.shape[2:4] != (96, 96)
        or first.dtype != _mx().float32 or conv.weight.dtype != first.dtype
        or conv.padding != (0, 1, 1) or not _all_ones(conv.stride) or not _all_ones(conv.dilation)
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
        and _all_ones(conv.stride)
        and _all_ones(conv.dilation)
        and _all_ones(conv.padding)
    )


def _single_channel_kernel_applies(conv: Conv3d, values: array) -> bool:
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
        and _all_ones(conv.stride)
        and _all_ones(conv.padding)
        and _all_ones(conv.dilation)
    )


def _all_ones(setting: int | tuple[int, ...]) -> bool:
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


class ConvNormAct(ConvNorm):
    """``ConvNorm`` followed by LeakyReLU with the spec's negative slope."""

    _activates = True

    def normalize_convolution(self, values: array, sums: array | None = None) -> array:
        """Apply the bias and activation once after an early or split convolution."""
        return self.norm.normalize(
            values, raw_sums=sums, input_bias=self.conv.bias, negative_slope=self._leaky_slope,
        )

    def skip_convolution(self, parts: tuple[array, array]) -> tuple[array, array | None]:
        """Convolve the upsampled features and add the encoder's projected skip."""
        x, skip = parts
        c = x.shape[-1]
        mx = _mx()
        packed = _split_packed_weight(self.conv.weight, 0, c)
        if c == 128:
            left = nax_conv3d(x, packed, _zero_bias(c, mx.float32), layout="ndhwc", mx=mx)
            return left + skip, None
        return nax_add_projected_skip(
            x, packed, skip, mx=mx, shift=self.conv.bias if c == 32 else None,
        )

    def add_skip(self, parts: tuple[array, array]) -> array:
        """Normalize the sum of the two decoder contributions."""
        return self.normalize_convolution(*self.skip_convolution(parts))

    def feed_next(
        self, values: array, sums: array | None, following: ConvNormAct, head: Conv3d | None,
    ) -> array:
        """Feed the next convolution and optionally project its normalized output."""
        result, raw = self.feed_convolution(values, sums, following, reuse_rows=head is None)
        if head is None:
            return following.normalize_convolution(result, raw)
        return following.project_convolution(result, raw, head)

    def feed_convolution(
        self, values: array, sums: array | None, following: ConvNorm, *, reuse_rows: bool,
    ) -> tuple[array, array]:
        """Apply this layer's normalization and activation in the next input registers."""
        mx = _mx()
        norm = self.norm
        mean, scale, bias = instance_norm_parameters(
            values, getattr(norm, "weight", None), getattr(norm, "bias", None), norm.eps,
            input_bias=self.conv.bias, raw_sums=sums,
        )
        slope = _scalar_f32(self._leaky_slope)
        activation = NaxActivation(mean, scale, bias, self.conv.bias, slope)
        conv = following.conv
        packed = _facade.packed_weight_cache().get(conv.weight, layout="ndhwc", mx=mx)
        return nax_conv3d_with_sums(
            values, packed, conv.bias, activation=activation, reuse_rows=reuse_rows, mx=mx,
        )

    def project_convolution(self, values: array, sums: array, head: Conv3d) -> array:
        """Apply the pointwise head in the normalization output kernel."""
        norm = self.norm
        return instance_norm(
            values, getattr(norm, "weight", None), getattr(norm, "bias", None), norm.eps,
            input_bias=self.conv.bias, raw_sums=sums, negative_slope=self._leaky_slope,
            projection=(head.weight, head.bias),
        )

    def project(self, features: array, head: Conv3d) -> array:
        """Fuse activation and a qualified head when the last convolution supplies sums."""
        conv, norm = self.conv, self.norm
        if (
            isinstance(conv, _nn.Conv3d) and type(norm) is SpatialInstanceNorm
            and not norm.differentiable and not self.compute_fp16
        ):
            values, sums = _convolve_for_norm(conv, features, compute_fp16=False)
            if sums is not None:
                return self.project_convolution(values, sums, head)
            activated = norm.normalize(
                values, input_bias=conv.bias if "bias" in conv else None,
                negative_slope=self._leaky_slope,
            )
        else:
            activated = self(features)
        return _apply_segmentation_head(self, head, activated)


def _native_block(layer: ConvNorm, kind: type[ConvNorm] = ConvNormAct) -> bool:
    """Require unmodified native FP32 inference arithmetic for cross-layer kernels."""
    return (
        type(layer) is kind and not layer.training and not layer.compute_fp16
        and type(layer.norm) is SpatialInstanceNorm and not layer.norm.differentiable
        and type(layer.conv) is _nn.Conv3d and not layer.conv.training
        and layer.conv.weight.dtype == _mx().float32 and "bias" in layer.conv
        and layer.conv.bias.dtype == _mx().float32
        and layer.conv.bias.shape == (layer.conv.weight.shape[0],)
    )


def _can_feed_next(
    layer: ConvNorm, x: array, *, channels: int = 32, kind: type[ConvNorm] = ConvNormAct,
) -> bool:
    """Require a channel-preserving NAX convolution at the input's spatial resolution."""
    return (
        _native_block(layer, kind) and layer.conv.weight.shape == (channels, 3, 3, 3, channels)
        and _nax_applies(cast("Conv3d", layer.conv), x, layer.conv.weight, in_channels=channels)
    )


class StackedConvs(MlxModule):
    """``count`` ``ConvNormAct`` blocks; only the first applies ``initial_stride``."""

    def __init__(
        self,
        count: int,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: SpatialShape,
        initial_stride: SpatialShape,
        spec: NetworkSpec,
    ) -> None:
        """Build the requested convolution blocks with stride on the first block."""
        super().__init__()
        self._count = count
        for index in range(count):
            setattr(
                self,
                f"block{index}",
                ConvNormAct(
                    in_channels if index == 0 else out_channels,
                    out_channels,
                    kernel_size=kernel_size,
                    stride=initial_stride if index == 0 else (1,) * spec.spatial_dims,
                    spec=spec,
                ),
            )

    def __call__(self, values: array) -> array:
        """Apply the configured convolution blocks in order."""
        return self._remaining(self._block(0)(values))

    def _remaining(self, values: array) -> array:
        for index in range(1, self._count):
            values = self._block(index)(values)
        return values

    def stem(self, x: array) -> array:
        """Fuse the two full-resolution encoder blocks on a single-channel tile."""
        if (
            self._count == 2 and not tf32_active()
            and (x.shape == (1, 128, 128, 128, 1) or (
                x.shape[-1] == 1 and _large_nax_grid(x)
            ))
        ):
            first, last = self._block(0), self._block(1)
            if (
                _native_block(first) and first.conv.weight.shape[0] == 32
                and _single_channel_kernel_applies(cast("Conv3d", first.conv), x)
                and _can_feed_next(last, x)
            ):
                values, sums = stem_with_sums(x, first.conv.weight, first.conv.bias)
                return first.feed_next(values, sums, last, None)
        return self(x)

    def downsample_with_skip(
        self, x: array, decoder: MlxModule, upsample: MlxModule,
    ) -> tuple[array, array] | None:
        """Run the stride-two stage while projecting its input for the matching decoder."""
        if (
            x.shape not in SKIP_SHAPES or x.dtype != _mx().float32 or tf32_active()
            or type(decoder) is not StackedConvs
            or type(upsample) is not NonOverlappingConvTranspose3d
            or upsample.compute_fp16 or upsample.weight.dtype != x.dtype
            or upsample.weight.shape != (x.shape[-1], 2, 2, 2, 2 * x.shape[-1])
        ):
            return None
        first, merge = self._block(0), decoder._block(0)
        if not _native_block(first) or not _native_block(merge):
            return None
        c = x.shape[-1]
        down, join = first.conv, cast("Conv3d", merge.conv)
        if (
            down.weight.shape != (2 * c, 3, 3, 3, c) or down.stride != (2, 2, 2)
            or not _all_ones(down.padding) or not _all_ones(down.dilation)
            or join.weight.shape != (c, 3, 3, 3, 2 * c) or not _nax_applies(join, x, join.weight)
        ):
            return None
        packed = _split_packed_weight(join.weight, c, 2 * c)
        skip, values = _facade.nax_skip_and_downsample(x, packed, down.weight, mx=_mx())
        return self._remaining(first.normalize_convolution(values)), skip

    def concatenated(self, parts: tuple[array, array]) -> array:
        """Apply the blocks to the channel concatenation of both inputs."""
        first = self._block(0)
        if type(first) is ConvNormAct:
            values = first.concatenated(parts)
        else:
            values = first(_mx().concatenate(parts, axis=-1))
        return self._remaining(values)

    def with_projected_skip(self, parts: tuple[array, array]) -> array:
        """Consume a skip projected during downsampling."""
        return self._remaining(self._block(0).add_skip(parts))

    def settled(self, inputs: list[_LayerInput]) -> array:
        """Apply the blocks to the only entry of ``inputs``, evaluating each in turn.

        The inference form of ``concatenated`` for large tensors: every block
        finishes, and releases its input, before the next block allocates.
        """
        cell: list[_LayerInput] = [_settled_layer(self._block(0), inputs)]
        for index in range(1, self._count):
            cell.append(_settled_layer(self._block(index), cell))
        return cast("array", cell.pop())

    def _block(self, index: int) -> ConvNormAct:
        """Return the convolution block at ``index``."""
        return getattr(self, f"block{index}")

    def settled_logits(self, inputs: list[_LayerInput], head: MlxModule) -> array | None:
        """Consume the last decoder pair before allocating logits or the next convolution."""
        if self.training or self._count not in (1, 2) or type(head) is not _nn.Conv3d:
            return None
        first = self._block(0)
        if not isinstance(inputs[0], tuple):
            return None
        x, skip = inputs[0]
        if (
            not _native_block(first) or first.conv.weight.shape != (32, 3, 3, 3, 64)
            or x.shape != skip.shape or x.shape[-1] != 32 or x.dtype != skip.dtype
            or not supports_nax_sums(x.shape) or not _large_nax_grid(x)
            or not _nax_applies(cast("Conv3d", first.conv), x, first.conv.weight)
        ):
            return None
        last = self._block(self._count - 1)
        project = (
            not head.training and _pointwise_head(head) and head.weight.shape[-1] == 32
            and head.weight.shape[0] in (3, 9, 18) and "bias" in head
            and head.bias.dtype == x.dtype and head.bias.shape == (head.weight.shape[0],)
        )
        if (self._count == 1 and not project) or (self._count == 2 and not _can_feed_next(last, x)):
            return None
        del x, skip
        values, sums = _convolve_with_sums(cast("Conv3d", first.conv), inputs.pop())
        mx = _mx()
        mx.eval(values, sums)
        if self._count == 2:
            values, sums = first.feed_convolution(values, sums, last, reuse_rows=False)
            mx.eval(values, sums)
        if project:
            return last.project_convolution(values, sums, head)
        features = last.normalize_convolution(values, sums)
        mx.eval(features)
        return _apply_segmentation_head(self, head, features)

    def projected(
        self, parts: tuple[array, array], head: MlxModule, *, precomputed: bool = False,
    ) -> array | None:
        """Skip the final 256 MiB feature volume when the native head can be fused."""
        if self._count != 2 or self.training or type(head) is not _nn.Conv3d:
            return None
        first, last = self._block(0), self._block(1)
        if type(first) is not ConvNormAct or type(last) is not ConvNormAct:
            return None
        mx = _mx()
        if (
            last.training or head.training
            or parts[0].shape[1:] != (128, 128, 128, 32)
            or parts[0].shape[0] not in (1, 2, 4) or parts[1].shape != parts[0].shape
            or parts[0].dtype != mx.float32 or parts[1].dtype != mx.float32
            or not _pointwise_head(head) or not projects_outputs(outputs := head.weight.shape[0])
            or head.weight.shape != (outputs, 1, 1, 1, 32)
            or "bias" not in head or head.bias.dtype != mx.float32 or head.bias.shape != (outputs,)
            or tf32_active()
        ):
            return None
        if precomputed and _can_feed_next(last, parts[0]):
            values, sums = first.skip_convolution(parts)
            return first.feed_next(values, sums, last, head)
        features = first.add_skip(parts) if precomputed else first.concatenated(parts)
        return last.project(features, head)


class PlainConvUNet(MlxModule):
    """Plan-driven ``PlainConvUNet`` following dynamic-network-architectures v0.4.4.

    Maps channels-last ``(B, *spatial, input_channels)`` to channels-last logits
    with ``num_classes`` channels. The highest-resolution decoder follows the
    first encoder stage; its output need not match the input spatial size for
    unusual admitted specs, such as a first-stage stride greater than one.
    """

    def __init__(self, spec: PlainConvUNetSpec) -> None:
        """Build the plain encoder and decoder from a validated topology."""
        super().__init__()
        self.spec = spec
        self.inference_precision = "fast-fp32"
        self.activation_checkpointing = 0
        self._build_encoder(spec)
        self._decoders = _build_decoder(self, spec)

    def _build_encoder(self, spec: PlainConvUNetSpec) -> None:
        """Attach the plain encoder stages from the topology."""
        in_channels = spec.input_channels
        for index, out_channels in enumerate(spec.features):
            setattr(
                self,
                f"enc{index}",
                StackedConvs(
                    spec.encoder_convs[index],
                    in_channels,
                    out_channels,
                    kernel_size=spec.kernel_sizes[index],
                    initial_stride=spec.strides[index],
                    spec=spec,
                ),
            )
            in_channels = out_channels
        self._stages = len(spec.features)

    def __call__(self, values: array) -> array:
        """Encode channels-last inputs and decode the highest-resolution logits."""
        materialize = not self.training and self.spec.spatial_dims == 3
        return self._forward(values, head=self.segmentation_head(), materialize=materialize)

    def lazy_logits(self, values: array) -> array:
        """Build the complete graph without evaluating stages during MLX compilation."""
        return self._forward(values, head=self.segmentation_head(), materialize=False)

    def segmentation_head(self) -> MlxModule:
        """Return the projection applied to the finest decoder features."""
        return cast("MlxModule", getattr(self, f"seg{self._decoders - 1}"))

    def decoder_features(self, values: array, *, materialize: bool = False) -> array:
        """Run up to the projection, optionally bounding the tiled inference graph."""
        return self._forward(values, head=None, materialize=materialize)

    def _forward(
        self, values: array, *, head: MlxModule | None, materialize: bool,
    ) -> array:
        """Run the encoder and decoder, optionally including the final projection."""
        recompute = self.activation_checkpointing if self.training else 0
        skips: list[array] = []
        early = (
            (head is not None or not materialize)
            and not self.training and self.inference_precision == "fast-fp32"
        )
        projected: set[int] = set()
        hidden = values
        for index in range(self._stages):
            stage = cast(MlxModule, getattr(self, f"enc{index}"))
            pair = None
            if early and index and type(stage) is StackedConvs:
                target = self._decoders - index
                pair = stage.downsample_with_skip(
                    hidden, getattr(self, f"dec{target}"), getattr(self, f"up{target}"),
                )
            if early and index == 0 and type(stage) is StackedConvs:
                hidden = stage.stem(hidden)
            elif pair is None:
                hidden = _run_stage(stage, hidden, recompute=index < recompute)
            else:
                hidden, skips[-1] = pair
                projected.add(self._decoders - index)
                del pair
            skips.append(hidden)
            if materialize and (
                hidden.nbytes >= _facade.plain_settle_bytes_threshold()
                or (head is None and index == 0)
            ):
                _mx().eval(hidden)
        return _decode(
            self,
            skips,
            self._decoders,
            head=head,
            projected_skips=projected,
            settle_bytes=_facade.plain_settle_bytes_threshold(),
            materialize=materialize,
            recompute=recompute,
        )


class ResidualBlock(MlxModule):
    """MLX ``BasicBlockD`` and ``BottleneckD`` with a shared shortcut.

    The skip path average-pools when ``stride`` is not 1 and applies a bias-free
    1x1 conv-norm projection when the channel count changes.
    The convolution and pooled skip must have compatible spatial shapes.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: SpatialShape,
        stride: SpatialShape,
        spec: ResidualEncoderUNetSpec,
        bottleneck_channels: int | None = None,
    ) -> None:
        """Build the residual convolutions in checkpoint order before the shortcut."""
        super().__init__()
        unit_stride = (1,) * spec.spatial_dims
        self.conv3: ConvNorm | None = None
        if bottleneck_channels is None:
            self.conv1 = ConvNormAct(
                in_channels, out_channels, kernel_size=kernel_size, stride=stride, spec=spec,
            )
            self.conv2 = ConvNorm(
                out_channels, out_channels, kernel_size=kernel_size, stride=unit_stride, spec=spec,
            )
        else:
            self.conv1 = ConvNormAct(
                in_channels, bottleneck_channels,
                kernel_size=unit_stride, stride=unit_stride, spec=spec,
            )
            self.conv2 = ConvNormAct(
                bottleneck_channels, bottleneck_channels,
                kernel_size=kernel_size, stride=stride, spec=spec,
            )
            self.conv3 = ConvNorm(
                bottleneck_channels, out_channels,
                kernel_size=unit_stride, stride=unit_stride, spec=spec,
            )
        self.pool, self.proj = _build_residual_skip(
            in_channels,
            out_channels,
            stride=stride,
            spec=spec,
        )
        self._in_channels = in_channels
        self._out_channels = out_channels
        self._stride = stride
        self._stride_volume = prod(stride)
        self._leaky_slope = spec.leaky_slope

    def output_bytes(self, values: array) -> int:
        """Estimate output bytes for ``values`` to gate per-layer inference settling."""
        return (values.nbytes * self._out_channels) // (self._in_channels * self._stride_volume)

    def _shortcut(self, values: array) -> array:
        """Apply the pooled and/or projected residual shortcut."""
        if self.pool is not None:
            if (
                not self.training
                and type(self.pool) is _nn.AvgPool3d
                and self._stride == (2, 2, 2)
                and values.ndim == 5
                and values.dtype == _mx().float32
                and values.shape[-1] % 4 == 0
                and all(size >= 2 and size % 2 == 0 for size in values.shape[1:4])
            ):
                residual = avg_pool3d_2x2x2(values)
            else:
                residual = self.pool(values)
        else:
            residual = values
        return self.proj(residual) if self.proj is not None else residual

    def __call__(self, values: array) -> array:
        """Apply the residual convolutions and activate their sum with the shortcut."""
        residual = self._shortcut(values)
        if self.conv3 is None:
            hidden = self.conv1(values)
            last = self.conv2
        else:
            hidden = self.conv2(self.conv1(values))
            last = self.conv3
        if type(last) is ConvNorm:
            return last.with_residual(hidden, residual, negative_slope=self._leaky_slope)
        hidden = last(hidden)
        if hidden.shape != residual.shape:
            raise ContractError("residual convolution and shortcut must share a shape")
        return _nn.leaky_relu(hidden + residual, negative_slope=self._leaky_slope)

    def settled(self, values: array) -> array:
        """Run the block for inference with fused residual normalization and bounded live tensors.

        Eligible identity blocks apply the first activation in the second
        convolution. The final normalization adds the shortcut before LeakyReLU.
        Other blocks evaluate their layers separately.
        """
        if (
            self.conv3 is None and self.pool is None and self.proj is None
            and supports_nax_sums(values.shape) and _large_nax_grid(values)
            and _can_feed_next(self.conv1, values, channels=values.shape[-1])
            and _can_feed_next(self.conv2, values, channels=values.shape[-1], kind=ConvNorm)
        ):
            # Keep the shortcut until the final affine pass. Retire the first
            # raw volume before allocating the residual output.
            mx = _mx()
            first, sums = _convolve_with_sums(cast("Conv3d", self.conv1.conv), values)
            result, raw = self.conv1.feed_convolution(first, sums, self.conv2, reuse_rows=True)
            del first, sums
            mx.eval(result, raw)
            output = self.conv2.norm.normalize(
                result, input_bias=self.conv2.conv.bias, raw_sums=raw,
                residual=values, negative_slope=self._leaky_slope,
            )
            mx.eval(output)
            return output
        if self.pool is not None or self.proj is not None:
            residual = self._shortcut(values)
            _mx().eval(residual)
        else:
            residual = values
        cell: list[_LayerInput] = [_settled_layer(self.conv1, [values])]
        del values
        if self.conv3 is None:
            last = self.conv2
        else:
            cell.append(_settled_layer(self.conv2, cell))
            last = self.conv3
        if type(last) is ConvNorm:
            res_cell = [residual]
            del residual
            return last.settled_with_residual(
                cell, res_cell, negative_slope=self._leaky_slope,
            )
        hidden = _settled_layer(last, cell)
        if hidden.shape != residual.shape:
            raise ContractError("residual convolution and shortcut must share a shape")
        total = hidden + residual
        del hidden, residual
        _mx().eval(total)
        result = _nn.leaky_relu(total, negative_slope=self._leaky_slope)
        del total
        _mx().eval(result)
        return result


def _build_residual_skip(
    in_channels: int,
    out_channels: int,
    *,
    stride: SpatialShape,
    spec: ResidualEncoderUNetSpec,
) -> tuple[AvgPool2d | AvgPool3d | None, ConvNorm | None]:
    """Create the pooled or projected shortcut required by stride and channel changes."""
    unit_stride = (1,) * spec.spatial_dims
    pool = (
        _average_pool(spec.spatial_dims)(kernel_size=stride, stride=stride)
        if stride != unit_stride
        else None
    )
    projection = (
        ConvNorm(
            in_channels,
            out_channels,
            kernel_size=unit_stride,
            stride=unit_stride,
            spec=spec,
            bias=False,
        )
        if in_channels != out_channels
        else None
    )
    return pool, projection


class ResidualStack(MlxModule):
    """``count`` residual blocks; only the first applies ``initial_stride``."""

    def __init__(
        self,
        count: int,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: SpatialShape,
        initial_stride: SpatialShape,
        spec: ResidualEncoderUNetSpec,
        bottleneck_channels: int | None,
    ) -> None:
        """Build basic or bottleneck residual blocks with stride in the first block."""
        super().__init__()
        self._count = count
        for index in range(count):
            block_input_channels = in_channels if index == 0 else out_channels
            block_stride = initial_stride if index == 0 else (1,) * spec.spatial_dims
            block = ResidualBlock(
                block_input_channels, out_channels, kernel_size=kernel_size,
                stride=block_stride, spec=spec, bottleneck_channels=bottleneck_channels,
            )
            setattr(self, f"block{index}", block)

    def __call__(self, values: array) -> array:
        """Apply the residual blocks in order."""
        for index in range(self._count):
            values = getattr(self, f"block{index}")(values)
        return values

    def settled(self, inputs: list[array]) -> array:
        """Apply the blocks for inference, evaluating each block fed a large tensor.

        ``inputs`` holds the stage input, which is taken out so the caller keeps
        no reference to it. Smaller blocks stay lazy and keep queued execution.
        """
        values = inputs.pop()
        for index in range(self._count):
            block = getattr(self, f"block{index}")
            if type(block) is ResidualBlock:
                large_grid = _large_nax_grid(values)
                limit = (
                    _facade.residual_block_bytes_threshold()
                    if large_grid and _native_block(block.conv1)
                    else _facade.settle_bytes_threshold()
                )
                if values.nbytes >= limit and block.output_bytes(values) >= limit:
                    values = block.settled(values)
                    continue
            values = block(values)
        return values


class ResidualEncoderUNet(MlxModule):
    """nnU-Net ``ResidualEncoderUNet``: residual stem and stages, plain decoder.

    ``inference_precision``, ``inference_input_shape`` and ``inference_source_profile``
    are set by ``nnunet_mlx.prediction.arithmetic`` when ordered ``source-fp32``
    arithmetic is applied; when ``inference_input_shape`` is set, other input shapes
    are rejected.
    """

    def __init__(self, spec: ResidualEncoderUNetSpec) -> None:
        """Build the residual encoder, stem and plain decoder from the topology."""
        super().__init__()
        self.spec = spec
        self.inference_precision = "fast-fp32"
        self.inference_input_shape: tuple[int, ...] | None = None
        self.inference_source_profile: str | None = None
        self.activation_checkpointing = 0
        self.stem = ConvNormAct(
            spec.input_channels,
            spec.effective_stem_channels,
            kernel_size=spec.kernel_sizes[0],
            stride=(1,) * spec.spatial_dims,
            spec=spec,
        )
        in_channels = spec.effective_stem_channels
        for index, out_channels in enumerate(spec.features):
            setattr(
                self,
                f"res{index}",
                ResidualStack(
                    spec.encoder_blocks[index],
                    in_channels,
                    out_channels,
                    kernel_size=spec.kernel_sizes[index],
                    initial_stride=spec.strides[index],
                    spec=spec,
                    bottleneck_channels=(
                        None
                        if spec.bottleneck_channels is None
                        else spec.bottleneck_channels[index]
                    ),
                ),
            )
            in_channels = out_channels
        self._stages = len(spec.features)
        self._decoders = _build_decoder(self, spec)

    def __call__(self, values: array) -> array:
        """Run the residual encoder and decoder with its normal final upsample."""
        return self.forward_with_final_upsample(values, final_upsample=None)

    def forward_with_final_upsample(
        self, values: array, *, final_upsample: ArrayTransform | None
    ) -> array:
        """Run the residual network with an optional replacement final upsample."""
        if (
            self.inference_input_shape is not None
            and tuple(values.shape) != self.inference_input_shape
        ):
            raise ContractError("ordered residual inference requires its qualified input shape")
        materialize = _metal_residual_inference_materialization(self)
        recompute = self.activation_checkpointing if self.training else 0
        hidden = _run_stage(self.stem, values, recompute=recompute > 0)
        skips: list[array] = []
        for index in range(self._stages):
            stage = cast(MlxModule, getattr(self, f"res{index}"))
            if (
                materialize
                and hidden.nbytes >= _facade.settle_bytes_threshold()
                and type(stage) is ResidualStack
            ):
                # One graph for the whole encoder keeps every activation of a
                # large patch allocated until its command buffer completes.
                _mx().eval(hidden)
                stage_input = [hidden]
                del hidden
                hidden = stage.settled(stage_input)
                _mx().eval(hidden)
            else:
                hidden = _run_stage(stage, hidden, recompute=index < recompute)
            skips.append(hidden)
        return _decode(
            self,
            skips,
            self._decoders,
            head=getattr(self, f"seg{self._decoders - 1}"),
            final_upsample=final_upsample,
            materialize=materialize,
            recompute=recompute,
        )

    def final_upsample(self) -> MlxModule:
        """Return the final decoder upsample module."""
        return cast("MlxModule", getattr(self, f"up{self._decoders - 1}"))


class _CompiledPlainInference:
    """Run a compiled plain U-Net wherever compilation keeps the uncompiled result.

    Packed convolutions larger than one slab evaluate between slabs, which MLX cannot
    trace. Input shapes that need one run the ordinary forward instead.
    """

    def __init__(self, model: PlainConvUNet) -> None:
        """Compile the complete forward against the model's current state."""
        self._model = model
        self._trace = _CompiledTrace()
        self._uncompiled: set[tuple[tuple[int, ...], Dtype]] = set()

        def forward(values: array) -> array:
            with _compiled_trace(self._trace):
                return model.lazy_logits(values)

        self._compiled = _mx().compile(forward, inputs=model.state)

    def __call__(self, values: array) -> array:
        """Return logits identical to the uncompiled model."""
        key = (tuple(values.shape), values.dtype)
        if key not in self._uncompiled:
            # Only a new shape is traced. The traced output is lazy, so dropping
            # it below costs no computation.
            self._trace.needs_evaluation = False
            output = self._compiled(values)
            if not self._trace.needs_evaluation:
                return output
            del output
            self._uncompiled.add(key)
        return self._model(values)


def compile_plain_inference_model(model: PlainConvUNet) -> _CompiledPlainInference:
    """Compile a fixed-state plain U-Net without changing its logits."""
    return _CompiledPlainInference(model)


class _CompiledResidualInference:
    """Callable wrapper that runs a residual model with a compiled final upsample."""

    compilation_scope = "final_upsample"

    def __init__(self, model: ResidualEncoderUNet) -> None:
        """Compile the model's final upsample; every other layer runs as uncompiled."""
        self.model = model
        self.spec = model.spec
        final_upsample = model.final_upsample()
        self._final_upsample = _mx().compile(
            cast(ArrayTransform, final_upsample),
            inputs=final_upsample.state,
        )

    def __call__(self, values: array) -> array:
        """Run the model with the compiled final upsample."""
        return self.model.forward_with_final_upsample(
            values,
            final_upsample=self._final_upsample,
        )


def compile_residual_inference_model(model: ResidualEncoderUNet) -> _CompiledResidualInference:
    """Compile the final upsample of a fixed-state residual model.

    Normalization stays on the fused native kernels: compiling it separately,
    as earlier releases did, bypassed the fused convolution bias and LeakyReLU
    and the split decoder convolution, making 3-D residual forwards slower. Stage
    materialization and convolution dispatch remain unchanged, and the
    caller's model is not modified. Whole-network compilation is unsupported.
    """

    return _CompiledResidualInference(model)


def _build_decoder(owner: MlxModule, spec: NetworkSpec) -> int:
    """Attach ``up``/``dec``/``seg`` modules per decoder stage to ``owner``; return the count."""
    # A segmentation head is created for every decoder stage so that upstream
    # checkpoints (which store all ``seg_layers``) load with ``strict=True``;
    # only the finest head contributes to the returned logits.
    segmentation_conv = _convolution(spec.spatial_dims)
    for decoder_index in range(len(spec.features) - 1):
        source_index = len(spec.features) - 1 - decoder_index
        below = spec.features[source_index]
        skip = spec.features[source_index - 1]
        stride = spec.strides[source_index]
        setattr(
            owner,
            f"up{decoder_index}",
            _build_decoder_upsample(
                spec,
                in_channels=below,
                out_channels=skip,
                stride=stride,
            ),
        )
        setattr(
            owner,
            f"dec{decoder_index}",
            StackedConvs(
                spec.decoder_convs[decoder_index],
                2 * skip,
                skip,
                kernel_size=spec.kernel_sizes[source_index - 1],
                initial_stride=(1,) * spec.spatial_dims,
                spec=spec,
            ),
        )
        setattr(
            owner,
            f"seg{decoder_index}",
            segmentation_conv(skip, spec.num_classes, 1),
        )
    return len(spec.features) - 1


def _build_decoder_upsample(
    spec: NetworkSpec,
    *,
    in_channels: int,
    out_channels: int,
    stride: SpatialShape,
) -> MlxModule:
    """Select the decoder upsample implementation for the spatial dimensionality."""
    if spec.spatial_dims == 3:
        # Native Metal transpose convolution also drifts at intermediate CADS stages.
        return NonOverlappingConvTranspose3d(
            in_channels,
            out_channels,
            kernel_size=stride,
            bias=spec.conv_bias,
        )
    return _transposed_convolution(spec.spatial_dims)(
        in_channels,
        out_channels,
        kernel_size=stride,
        stride=stride,
        bias=spec.conv_bias,
    )


def _decode(
    owner: MlxModule,
    skips: list[array],
    decoders: int,
    *,
    head: MlxModule | None = None,
    projected_skips: set[int] | None = None,
    final_upsample: ArrayTransform | None = None,
    materialize: bool = False,
    settle_bytes: int | None = None,
    recompute: int = 0,
) -> array:
    """Pop encoder ``skips`` from deepest to shallowest and optionally project the finest features.

    ``final_upsample`` optionally replaces the last stage's upsample module, and
    ``materialize`` evaluates each stage to bound the Metal graph size.
    Consumed skips leave the caller-owned list before evaluation, so Python
    references do not retain their buffers after the graph's last use.
    """
    resolved_settle = _facade.settle_bytes_threshold() if settle_bytes is None else settle_bytes
    hidden = skips.pop()
    for index in range(decoders):
        upsample = (
            final_upsample
            if final_upsample is not None and index == decoders - 1
            else getattr(owner, f"up{index}")
        )
        skip = skips.pop()
        decoder = getattr(owner, f"dec{index}")
        # A projected skip already contains its convolution. Only raw skips
        # can enter the settled concatenation path.
        early = projected_skips is not None and index in projected_skips
        # Inference arithmetic may fuse upsampling, concatenation and padding.
        fused = getattr(decoder, "upsample_concat", None)
        if fused is not None and upsample is not final_upsample:
            hidden = fused(upsample, hidden, skip, settle=materialize and index == decoders - 1)
            del skip
            if materialize and hidden.nbytes >= resolved_settle:
                _mx().eval(hidden)
        elif (
            materialize and not early and skip.nbytes >= resolved_settle
            and type(decoder) is StackedConvs
        ):
            # Drain smaller decoder stages first, then finish the upsample and
            # each decoder layer before the next allocates.
            _mx().eval(hidden)
            raise_ = (
                upsample.settled if isinstance(upsample, NonOverlappingConvTranspose3d)
                else upsample
            )
            hidden = _match_spatial(raise_(hidden), skip)
            _mx().eval(hidden)
            parts: list[_LayerInput] = [(hidden, skip)]
            del hidden, skip
            if head is not None and index == decoders - 1 and not owner.training:
                logits = decoder.settled_logits(parts, head)
                if logits is not None:
                    return logits
            hidden = decoder.settled(parts)
        else:
            hidden = _match_spatial(upsample(hidden), skip)
            if type(decoder) is StackedConvs:
                if (
                    head is not None and index == decoders - 1 and not owner.training
                    and isinstance(owner, PlainConvUNet)
                ):
                    logits = decoder.projected((hidden, skip), head, precomputed=early)
                    if logits is not None:
                        return logits
                forward = decoder.with_projected_skip if early else decoder.concatenated
                if index >= decoders - recompute:
                    forward = _checkpoint(decoder, forward)
                hidden = forward((hidden, skip))
            else:
                hidden = decoder(_mx().concatenate((hidden, skip), axis=-1))
            del skip
            if materialize and hidden.nbytes >= resolved_settle:
                _mx().eval(hidden)
        if index < decoders - 1:
            _eval_stage(hidden, enabled=materialize)
    return hidden if head is None else _apply_segmentation_head(owner, head, hidden)


@lru_cache(maxsize=2)
def _pointwise_matmul(*, has_bias: bool) -> Callable[..., array]:
    """Compile 1x1x1 head projection and optional bias into one fused epilogue."""
    mx = _mx()
    if has_bias:
        def forward_biased(values: array, weight_t: array, bias: array) -> array:
            return mx.matmul(values, weight_t) + bias

        return mx.compile(forward_biased, shapeless=True)

    def forward_unbiased(values: array, weight_t: array) -> array:
        return mx.matmul(values, weight_t)

    return mx.compile(forward_unbiased, shapeless=True)


def _pointwise_head(head: Conv3d) -> bool:
    """Identify an FP32 projection that preserves spatial indices."""
    return (
        head.weight.dtype == _mx().float32 and tuple(head.weight.shape[1:4]) == (1, 1, 1)
        and _all_ones(head.stride) and head.padding == (0, 0, 0) and _all_ones(head.dilation)
    )


def _apply_segmentation_head(owner: MlxModule, head: MlxModule, values: array) -> array:
    """Apply the final 1x1x1 head via compiled matmul+bias during 3-D inference."""
    mx = _mx()
    if (
        not owner.training
        and type(head) is _nn.Conv3d
        and values.ndim == 5
        and values.dtype == mx.float32
        and _pointwise_head(head)
    ):
        c_out, _, _, _, c_in = head.weight.shape
        weight_t = mx.reshape(head.weight, (int(c_out), int(c_in))).T
        if "bias" in head:
            return _pointwise_matmul(has_bias=True)(values, weight_t, head.bias)
        return _pointwise_matmul(has_bias=False)(values, weight_t)
    return cast(ArrayTransform, head)(values)


def configure_training_forward(
    model: Network, *, recompute: bool, recompute_stages: int = 0,
) -> None:
    """Configure activation recomputation and active heads for training."""
    stages = len(model.spec.features)
    if not 0 <= recompute_stages <= stages:
        raise ContractError(f"recompute_stages must be between 0 and {stages}")
    model.activation_checkpointing = stages if recompute else recompute_stages
    # Keep every head in the checkpoint and exclude unused heads from optimization.
    for index in range(stages - 2):
        head = cast(MlxModule, getattr(model, f"seg{index}"))
        head.freeze()


def _run_stage(stage: MlxModule, values: array, *, recompute: bool) -> array:
    """Retain only stage inputs and outputs for the backward pass when requested."""
    forward = cast(ArrayTransform, stage)
    if recompute:
        forward = _checkpoint(stage, forward)
    return forward(values)


def _checkpoint[T](module: MlxModule, forward: Callable[[T], array]) -> Callable[[T], array]:
    from mlx.nn.utils import checkpoint

    return checkpoint(module, forward)


def _metal_residual_inference_materialization(model: ResidualEncoderUNet) -> bool:
    # Use inference-only boundaries for repeatable large 3-D residual graphs on Metal.
    """Enable stage materialization for 3D residual inference."""
    return not bool(getattr(model, "training", True)) and model.spec.spatial_dims == 3


def _settled_layer(layer: ConvNorm, inputs: list[_LayerInput]) -> array:
    """Apply ``layer`` to the only entry of ``inputs`` and evaluate its output.

    A layer swapped for an inference-arithmetic subclass runs through its own
    ``__call__`` on the concatenated input.
    """
    if type(layer) in (ConvNorm, ConvNormAct):
        return layer.settled(inputs)
    mx = _mx()
    values = inputs.pop()
    if isinstance(values, tuple):
        values = mx.concatenate(values, axis=-1)
    result = layer(values)
    del values
    mx.eval(result)
    return result


def _eval_stage(value: array, *, enabled: bool) -> None:
    """Asynchronously evaluate a decoder stage output to release consumed skips without stalling."""
    if enabled:
        _mx().async_eval(value)


def _mx():
    """Resolve the admitted MLX runtime for graph operations."""
    mx, _ = import_mlx()
    return mx


def _match_spatial(values: array, reference: array) -> array:
    # Centered crop (or zero-pad) of the upsampled tensor to the skip tensor's size.
    # A no-op when every spatial size is divisible by its stride, the normal case for
    # nnU-Net patch sizes.
    """Center-crop or zero-pad an upsampled tensor to match its skip connection."""
    mx = _mx()
    for axis in range(1, values.ndim - 1):
        delta = int(values.shape[axis] - reference.shape[axis])
        if delta > 0:
            start = delta // 2
            slices: list[slice] = [slice(None)] * values.ndim
            slices[axis] = slice(start, start + int(reference.shape[axis]))
            values = values[tuple(slices)]
        elif delta < 0:
            before = (-delta) // 2
            padding: list[tuple[int, int]] = [(0, 0)] * values.ndim
            padding[axis] = (before, -delta - before)
            values = mx.pad(values, padding)
    return values
