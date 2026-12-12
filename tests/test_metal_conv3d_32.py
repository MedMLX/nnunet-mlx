"""Check the float32 reduction order of the tiled convolutions on Metal."""

from __future__ import annotations

import numpy as np
import pytest
from nnunet_reference.arrays import host_array

from nnunet_mlx.kernels.metal_conv3d_32 import bottleneck_conv3d, conv3d_32, conv3d_to_16
from nnunet_mlx.runtime import import_mlx


@pytest.mark.metal
@pytest.mark.parametrize(
    ("inputs", "outputs", "width"), [(32, 32, 32), (32, 32, 48), (16, 16, 32), (32, 16, 32)],
)
def test_tiled_conv3d_matches_native_bits_for_strided_inputs_and_weights(
    inputs: int, outputs: int, width: int,
) -> None:
    """Cover strip boundaries, zero padding, and both weight slices of a decoder layer."""
    mx, _ = import_mlx()
    rng = np.random.default_rng(291)
    features = mx.array(rng.standard_normal((2, 5, 7, width, inputs * 2), dtype=np.float32))
    weights = mx.array(rng.standard_normal((outputs, 3, 3, 3, inputs * 2), dtype=np.float32))
    convolve = conv3d_32 if outputs == 32 else conv3d_to_16
    for start in (0, inputs):
        values = features[..., start:start + inputs]
        weight = weights[..., start:start + inputs]
        actual = host_array(convolve(values, weight), copy=True)
        expected = host_array(mx.conv3d(values, weight, 1, 1), copy=True)
        np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


@pytest.mark.metal
def test_bottleneck_matches_native_bits_for_strided_views() -> None:
    """Check channel offsets, padding and all 320 output features."""
    mx, _ = import_mlx()
    rng = np.random.default_rng(128)
    values = mx.array(rng.standard_normal((1, 8, 8, 8, 321), dtype=np.float32))[..., 1:]
    weight = mx.array(rng.standard_normal((320, 3, 3, 3, 321), dtype=np.float32))[..., 1:]
    result = bottleneck_conv3d(values, weight)
    assert result is not None
    actual = host_array(result, copy=True)
    expected = host_array(mx.conv3d(values, weight, 2, 1), copy=True)
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
