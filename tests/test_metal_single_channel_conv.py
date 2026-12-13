"""Single-channel Metal convolution compared with MLX's native convolution."""

from __future__ import annotations

import numpy as np
import pytest
from nnunet_reference.arrays import host_array

from nnunet_mlx.kernels.metal_single_channel_conv import single_channel_conv3d, stem_with_sums
from nnunet_mlx.runtime import import_mlx


@pytest.mark.metal
@pytest.mark.parametrize("outputs", [16, 32])
def test_single_channel_conv_reproduces_native_convolution_bits(outputs: int) -> None:
    """Compare the kernel with ``mx.conv3d`` bit for bit for the two dispatched channel counts.

    The network replaces the native convolution with this kernel on the strength
    of that equality, so a changed accumulation order on either side must fail here.
    """
    mx, _ = import_mlx()
    rng = np.random.default_rng(1117)
    values = rng.normal(size=(2, 9, 12, 10, 1)).astype(np.float32)
    values[0, :2] = 0.0  # exact zeros next to the zero padding
    weight = rng.uniform(-0.2, 0.2, (outputs, 3, 3, 3, 1)).astype(np.float32)
    inputs, weights = mx.array(values), mx.array(weight)
    got = host_array(single_channel_conv3d(inputs, weights), copy=True)
    expected = host_array(mx.conv3d(inputs, weights, 1, 1, 1), copy=True)
    assert got.dtype == np.float32
    np.testing.assert_array_equal(got.view(np.uint32), expected.view(np.uint32))


@pytest.mark.metal
@pytest.mark.parametrize(
    ("batch", "spatial"), [(1, (128, 128, 128)), (2, (17, 32, 40)), (4, (8, 16, 32))],
)
def test_stem_sums_preserve_convolution_and_bias_order(
    batch: int, spatial: tuple[int, ...],
) -> None:
    """Exercise padding at the first and last partitions and the two channel halves."""
    mx, _ = import_mlx()
    rng = np.random.default_rng(321)
    data = rng.standard_normal((batch, *spatial, 1), dtype=np.float32)
    data[:, :spatial[0] // 4] = 0
    x = mx.array(data)
    w = mx.array(rng.standard_normal((32, 3, 3, 3, 1), dtype=np.float32))
    offsets = rng.standard_normal(32, dtype=np.float32)
    actual, sums = stem_with_sums(x, w, mx.array(offsets))
    expected = host_array(single_channel_conv3d(x, w))
    np.testing.assert_array_equal(host_array(actual).view(np.uint32), expected.view(np.uint32))
    rows = expected.reshape(-1, 256, 32)
    ordered = np.zeros((len(rows), 32), dtype=np.float32)
    for i in range(256):
        ordered += rows[:, i] + offsets
    np.testing.assert_array_equal(
        host_array(sums).view(np.uint32), ordered.reshape(batch, -1, 32, 1).view(np.uint32),
    )
