"""Residual upsampling compared with the pinned Torch transpose convolution."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from math import prod
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from nnunet_reference.arrays import host_array

from nnunet_mlx.errors import ContractError
from nnunet_mlx.model.topology import ResidualEncoderUNetSpec
from nnunet_mlx.runtime import import_mlx

if TYPE_CHECKING:
    from mlx.core import array


@pytest.mark.metal
@settings(max_examples=16, deadline=None, derandomize=True)
@given(
    dims=st.sampled_from((2, 3)),
    grid=st.tuples(*(st.integers(1, 4) for _ in range(3))),
    kernel_extents=st.tuples(*(st.integers(1, 3) for _ in range(3))),
    batch=st.integers(1, 3),
    has_bias=st.booleans(),
)
@example(dims=3, grid=(2, 3, 4), kernel_extents=(3, 1, 2), batch=2, has_bias=True)
def test_nonoverlapping_transpose_places_every_kernel_tap(
    dims: int, grid: tuple[int, ...], kernel_extents: tuple[int, ...], batch: int, has_bias: bool,
) -> None:
    """Compare both decoder layouts with an independent strided placement of each tap."""
    from nnunet_mlx.model.network import NonOverlappingConvTranspose3d
    from nnunet_mlx.prediction.arithmetic import NonOverlappingConvTranspose2d

    mx, nn = import_mlx()
    spatial, kernel = grid[:dims], kernel_extents[:dims]
    rng = np.random.default_rng(214)
    data = rng.integers(-5, 6, size=(batch, *spatial, 2)).astype(np.float32)
    weight = rng.integers(-7, 8, size=(3, *kernel, 2)).astype(np.float32)
    bias = np.array([1, -1, 2] if has_bias else [0, 0, 0], dtype=np.float32)
    layer = (
        NonOverlappingConvTranspose2d(
            nn.ConvTranspose2d(2, 3, kernel, stride=kernel, bias=has_bias),
        )
        if dims == 2 else NonOverlappingConvTranspose3d(2, 3, kernel_size=kernel, bias=has_bias)
    )
    layer.eval()
    layer.weight = mx.array(weight)
    if has_bias:
        layer.bias = mx.array(bias)
    extent = tuple(size * stride for size, stride in zip(spatial, kernel, strict=True))
    expected = np.empty((batch, *extent, 3), dtype=np.float32)
    for tap in np.ndindex(kernel):
        placement = tuple(slice(offset, None, k) for offset, k in zip(tap, kernel, strict=True))
        expected[:, *placement, :] = data @ weight[:, *tap, :].T + bias
    np.testing.assert_array_equal(host_array(layer(mx.array(data))), expected, strict=True)


@pytest.mark.metal
@settings(max_examples=12, deadline=None, derandomize=True)
@given(
    axis=st.integers(0, 2),
    width=st.integers(3, 10),
    stride=st.sampled_from((2, 3)),
    bottleneck=st.booleans(),
)
@example(axis=0, width=3, stride=2, bottleneck=False)
@example(axis=2, width=3, stride=2, bottleneck=True)
def test_residual_shortcut_requires_matching_window_grid(
    tiny_residual_spec: ResidualEncoderUNetSpec,
    axis: int, width: int, stride: int, bottleneck: bool,
) -> None:
    """A singleton pooled shortcut cannot stand in for two convolution output planes."""
    from nnunet_mlx.model.network import ResidualBlock

    mx, _ = import_mlx()
    spatial = tuple(width if current == axis else 4 for current in range(3))
    steps = tuple(stride if current == axis else 1 for current in range(3))
    layer = ResidualBlock(
        2, 4, kernel_size=(3, 3, 3), stride=steps, spec=tiny_residual_spec,
        bottleneck_channels=2 if bottleneck else None,
    )
    values = mx.ones((1, *spatial, 2), dtype=mx.float32)
    if width % stride:
        with pytest.raises(ContractError, match="shortcut must share a shape"):
            layer(values)
    else:
        result = layer(values)
        expected = tuple(size // step for size, step in zip(spatial, steps, strict=True))
        assert result.shape == (1, *expected, 4)
        assert bool(mx.all(mx.isfinite(result)).item())


@pytest.mark.metal
@settings(max_examples=8, deadline=None, derandomize=True)
@given(
    shape=st.tuples(*(st.integers(2, 4).map(lambda size: size * 4) for _ in range(3))),
    backing_stride=st.sampled_from((512, 1024, 1536)),
)
def test_eval_residual_decoder_releases_consumed_skip_storage(
    tiny_residual_spec: ResidualEncoderUNetSpec,
    shape: tuple[int, int, int],
    backing_stride: int,
) -> None:
    """A strided intermediate skip should release its backing before the final upsample."""
    from nnunet_mlx.model.network import ResidualEncoderUNet

    mx, _ = import_mlx()
    model = ResidualEncoderUNet(tiny_residual_spec)
    model.eval()
    values = mx.reshape(mx.arange(prod(shape), dtype=mx.float32), (1, *shape, 1)) / prod(shape)
    first_skip = cast("Callable[[array], array]", model["res1"])
    final_upsample = cast("Callable[[array], array]", model.final_upsample())
    active: list[int] = []

    def observe(tensor: array) -> array:
        mx.synchronize()
        active.append(mx.get_active_memory())
        return final_upsample(tensor)

    def strided_skip(tensor: array) -> array:
        skip = first_skip(tensor)
        backing = mx.contiguous(mx.broadcast_to(skip[..., None], (*skip.shape, backing_stride)))
        return backing[..., 0]

    baseline = host_array(model.forward_with_final_upsample(values, final_upsample=observe))
    model["res1"] = strided_skip
    actual = host_array(model.forward_with_final_upsample(values, final_upsample=observe))
    np.testing.assert_array_equal(actual, baseline)
    skip_bytes = prod(size // 2 for size in shape) * tiny_residual_spec.features[1] * 4
    assert active[1] - active[0] < skip_bytes * backing_stride // 2


@pytest.mark.oracle
@pytest.mark.metal
def test_intermediate_residual_upsample_repeats_at_cads_shape(
    tiny_residual_spec: ResidualEncoderUNetSpec,
) -> None:
    """Check repeated intermediate residual upsampling at the CADS shape."""
    torch = pytest.importorskip("torch")
    mx, _ = import_mlx()
    spec = replace(tiny_residual_spec, features=(32, 64, 128), encoder_blocks=(1, 1, 1))
    from nnunet_mlx.model.network import NonOverlappingConvTranspose3d, ResidualEncoderUNet

    model = ResidualEncoderUNet(spec)
    layer = cast(NonOverlappingConvTranspose3d, model["up0"])
    source = torch.nn.ConvTranspose3d(128, 64, kernel_size=2, stride=2).eval()
    torch.manual_seed(83)
    with torch.no_grad():
        source.weight.uniform_(-0.05, 0.05)
        source.bias.uniform_(-0.05, 0.05)
    layer.weight = mx.array(source.weight.detach().numpy().transpose(1, 2, 3, 4, 0))
    layer.bias = mx.array(source.bias.detach().numpy())
    values = np.random.default_rng(83).normal(size=(1, 128, 64, 40, 40)).astype(np.float32)
    with torch.inference_mode():
        expected = np.moveaxis(source(torch.from_numpy(values)).numpy(), 1, -1)
    inputs = mx.array(np.moveaxis(values, 1, -1))
    reference = None
    for _ in range(3):
        output = layer(inputs)
        mx.eval(output)
        actual = host_array(output, copy=True)
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)
        if reference is not None:
            np.testing.assert_array_equal(actual, reference)
        reference = actual
