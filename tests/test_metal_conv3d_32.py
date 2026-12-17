"""Check the float32 reduction order of the tiled convolutions on Metal."""

from __future__ import annotations

import numpy as np
import pytest
from nnunet_reference.arrays import host_array

from nnunet_mlx.errors import ContractError
from nnunet_mlx.kernels.metal_conv3d_32 import (
    bottleneck_conv3d,
    conv3d_32,
    conv3d_to_16,
    wide_conv3d,
)
from nnunet_mlx.runtime import import_mlx


@pytest.mark.metal
@pytest.mark.parametrize(
    ("inputs", "outputs", "width"),
    [(32, 32, 32), (32, 32, 48), (32, 32, 128), (32, 32, 192), (16, 16, 32), (32, 16, 32)],
)
def test_tiled_conv3d_matches_native_bits_for_strided_inputs_and_weights(
    inputs: int, outputs: int, width: int,
) -> None:
    """Cover strip boundaries, zero padding, and both weight slices of a decoder layer."""
    mx, _ = import_mlx()
    rng = np.random.default_rng(291)
    features = mx.array(rng.standard_normal((2, 5, 7, width, inputs * 2), dtype=np.float32))
    weights = mx.array(rng.standard_normal((outputs, 3, 3, 3, inputs * 2), dtype=np.float32))
    for start in (0, inputs):
        values = features[..., start:start + inputs]
        weight = weights[..., start:start + inputs]
        if width >= 128:
            result = wide_conv3d(values, weight)
        elif outputs == 32:
            result = conv3d_32(values, weight)
        else:
            result = conv3d_to_16(values, weight)
        actual = host_array(result, copy=True)
        expected = host_array(mx.conv3d(values, weight, 1, 1), copy=True)
        np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


@pytest.mark.metal
@pytest.mark.parametrize("batch", [1, 4])
def test_bottleneck_matches_native_bits_for_strided_views(batch: int) -> None:
    """Check channel offsets, padding and all 320 output features."""
    mx, _ = import_mlx()
    rng = np.random.default_rng(128)
    values = mx.array(rng.standard_normal((batch, 8, 8, 8, 321), dtype=np.float32))[..., 1:]
    weight = mx.array(rng.standard_normal((320, 3, 3, 3, 321), dtype=np.float32))[..., 1:]
    result = bottleneck_conv3d(values, weight)
    assert result is not None
    actual = host_array(result, copy=True)
    expected = host_array(mx.conv3d(values, weight, 2, 1), copy=True)
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


@pytest.mark.metal
@pytest.mark.parametrize(
    ("width", "channels"), [(96, 64), (64, 64), (48, 128), (32, 128), (24, 256)]
)
def test_wide_conv_matches_native_bits_for_encoder_and_decoder(width: int, channels: int) -> None:
    """Check the channel tile boundary and transitions between decoder buffers."""
    mx, _ = import_mlx()
    rng = np.random.default_rng(125)
    values = mx.array(rng.standard_normal((1, 8, 9, width, channels * 2), dtype=np.float32))
    weight = mx.array(rng.standard_normal((channels, 3, 3, 3, channels * 2), dtype=np.float32))
    first, second = values[..., :channels], values[..., channels:]
    first_weight = weight[..., :channels]
    for actual, expected in (
        (wide_conv3d(first, first_weight), mx.conv3d(first, first_weight, 1, 1)),
        (wide_conv3d((first, second), weight), mx.conv3d(values, weight, 1, 1)),
    ):
        np.testing.assert_array_equal(
            host_array(actual, copy=True).view(np.uint32),
            host_array(expected, copy=True).view(np.uint32),
        )


@pytest.mark.metal
def test_conv3d_validates_preconditions() -> None:
    """Reject malformed rank, dtype, tuple pairing, alignment, channel, kernel, and uint32 args."""
    mx, _ = import_mlx()
    valid_x = mx.zeros((1, 4, 4, 32, 32), dtype=mx.float32)
    valid_w = mx.zeros((32, 3, 3, 3, 32), dtype=mx.float32)

    with pytest.raises(ContractError, match="5-D"):
        conv3d_32(mx.zeros((4, 4, 32, 32), dtype=mx.float32), valid_w)
    with pytest.raises(ContractError, match="5-D"):
        wide_conv3d(mx.zeros((4, 4, 32, 32), dtype=mx.float32), valid_w)
    with pytest.raises(ContractError, match="5-D"):
        conv3d_32(mx.zeros((1, 0, 4, 32, 32), dtype=mx.float32), valid_w)
    with pytest.raises(ContractError, match="float32"):
        conv3d_32(valid_x.astype(mx.float16), valid_w)
    with pytest.raises(ContractError, match="float32"):
        conv3d_32(valid_x, valid_w.astype(mx.float16))
    with pytest.raises(ContractError, match="5-D"):
        conv3d_32(valid_x, mx.zeros((32, 3, 3, 32), dtype=mx.float32))
    with pytest.raises(ContractError, match="matching"):
        conv3d_to_16(
            (valid_x, mx.zeros((1, 4, 4, 16, 32), dtype=mx.float32)),
            mx.zeros((16, 3, 3, 3, 64), dtype=mx.float32),
        )
    with pytest.raises(ContractError, match="matching"):
        conv3d_to_16(
            (valid_x, valid_x.astype(mx.float16)),
            mx.zeros((16, 3, 3, 3, 64), dtype=mx.float32),
        )
    with pytest.raises(ContractError, match="divisible by 16"):
        conv3d_32(mx.zeros((1, 4, 4, 32, 8), dtype=mx.float32), mx.zeros((32, 3, 3, 3, 8)))
    with pytest.raises(ContractError, match="do not match"):
        conv3d_32(valid_x, mx.zeros((32, 3, 3, 3, 16), dtype=mx.float32))
    with pytest.raises(ContractError, match="1x3x3 and 3x3x3"):
        conv3d_32(valid_x, mx.zeros((32, 5, 3, 3, 32), dtype=mx.float32))
    with pytest.raises(ContractError, match="1x3x3 and 3x3x3"):
        conv3d_32(valid_x, mx.zeros((32, 1, 1, 3, 32), dtype=mx.float32))
    with pytest.raises(ContractError, match="8 \\* rows"):
        conv3d_32(mx.zeros((1, 4, 4, 24, 32), dtype=mx.float32), valid_w)
    with pytest.raises(ContractError, match="8 \\* rows"):
        wide_conv3d(mx.zeros((1, 4, 4, 16, 32), dtype=mx.float32), valid_w)
    with pytest.raises(ContractError, match="8-channel tiles"):
        conv3d_32(valid_x, mx.zeros((4, 3, 3, 3, 32), dtype=mx.float32))
    with pytest.raises(ContractError, match="8-channel tiles"):
        conv3d_32(valid_x, mx.zeros((12, 3, 3, 3, 32), dtype=mx.float32))
    with pytest.raises(ContractError, match="8-channel tiles"):
        conv3d_32(valid_x, mx.zeros((40, 3, 3, 3, 32), dtype=mx.float32))
    with pytest.raises(ContractError, match="uint32"):
        conv3d_32(mx.zeros((1, 2048, 2048, 32, 32), dtype=mx.float32), valid_w)
