"""Numerical and memory contracts for native U-Net layers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from math import prod
from typing import TYPE_CHECKING, cast
from weakref import ref

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from nnunet_reference.arrays import host_array

from nnunet_mlx.errors import ContractError
from nnunet_mlx.model.topology import PlainConvUNetSpec, ResidualEncoderUNetSpec
from nnunet_mlx.runtime import import_mlx

if TYPE_CHECKING:
    from mlx.core import array
    from mlx.nn import Conv3d


@pytest.mark.metal
def test_decoder_normalization_reuses_ordered_sums(tiny_spec: PlainConvUNetSpec) -> None:
    """Compare ordinary and settled inference with a separately normalized decoder."""
    from medmlx_core.nax_conv import nax_available, pack_weight
    from medmlx_core.nax_dual_conv import nax_dual_conv3d

    from nnunet_mlx.model.network import ConvNormAct

    mx, _ = import_mlx()
    if not nax_available(mx):
        pytest.skip("M5 NAX required")
    rng = np.random.default_rng(287)
    layer = ConvNormAct(64, 32, kernel_size=(3, 3, 3), stride=(1, 1, 1), spec=tiny_spec)
    layer.eval()
    layer.conv.bias = mx.array(rng.standard_normal(32, dtype=np.float32))
    shape = (1, 128, 128, 128, 32)
    pair = (
        mx.array(rng.standard_normal(shape, dtype=np.float32)),
        mx.array(rng.standard_normal(shape, dtype=np.float32)),
    )
    left = pack_weight(layer.conv.weight[..., :32], mx, layout="ndhwc")
    right = pack_weight(layer.conv.weight[..., 32:], mx, layout="ndhwc")
    expected = layer.norm.normalize(
        nax_dual_conv3d(*pair, left, right, compute_fp16=False, mx=mx), input_bias=layer.conv.bias,
        negative_slope=tiny_spec.leaky_slope,
    )
    reference = host_array(expected).view(np.uint32)
    for result in (layer.concatenated(pair), layer.settled([pair])):
        np.testing.assert_array_equal(host_array(result).view(np.uint32), reference)


@pytest.mark.metal
def test_decoder_head_matches_separate_feature_projection(
    tiny_spec: PlainConvUNetSpec, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compare logits with all three output columns projected from materialized features."""
    from medmlx_core.nax_conv import nax_available
    from medmlx_core.runtime import tf32_active

    from nnunet_mlx.model import network
    from nnunet_mlx.model.network import PlainConvUNet

    mx, nn = import_mlx()
    if not nax_available(mx) or tf32_active():
        pytest.skip("M5 FP32 matrix products required")
    mx.random.seed(275)
    model = PlainConvUNet(replace(tiny_spec, features=(32, 64)))
    model.eval()
    data = mx.random.normal((1, 128, 128, 128, 1))
    head = model.segmentation_head()
    assert isinstance(head, nn.Conv3d)
    calls: list[tuple[int, ...]] = []
    normalized: list[bool] = []
    original = network.nax_skip_and_downsample
    feed = network.ConvNormAct.feed_next

    def record_feed(
        layer: network.ConvNormAct, values: array, sums: array | None,
        following: network.ConvNormAct, head: Conv3d | None,
    ) -> array:
        normalized.append(head is not None)
        return feed(layer, values, sums, following, head)


    def record(x: array, packed: array, weight: array, **kwargs: object) -> tuple[array, array]:
        calls.append(x.shape)
        return original(x, packed, weight, mx=mx)

    monkeypatch.setattr(network, "nax_skip_and_downsample", record)
    monkeypatch.setattr(network.ConvNormAct, "feed_next", record_feed)
    features = model.decoder_features(data, materialize=True)
    assert not calls and not normalized
    expected = mx.matmul(features, mx.reshape(head.weight, (3, 32)).T) + head.bias
    reference = host_array(expected, copy=True)
    del features, expected
    np.testing.assert_array_equal(
        host_array(model(data)).view(np.uint32), reference.view(np.uint32),
    )
    assert calls == [(1, 128, 128, 128, 32)]
    assert normalized == [False, True]


@pytest.mark.metal
@pytest.mark.parametrize(
    ("batch", "spatial", "channels"),
    [(1, (32, 32, 32), 128), (1, (64, 64, 64), 64), (2, (48, 40, 32), 64)],
)
def test_direct_decoder_projection_matches_interleaved_matmul(
    batch: int, spatial: tuple[int, ...], channels: int,
) -> None:
    """Exercise all eight offsets, nonzero bias and noncontiguous input views."""
    from medmlx_core.nax_conv import nax_available
    from medmlx_core.runtime import tf32_active

    from nnunet_mlx.kernels.metal_residual_ops import project_2x2x2
    from nnunet_mlx.model.network import nonoverlapping_conv_transpose

    mx, _ = import_mlx()
    if not nax_available(mx) or tf32_active():
        pytest.skip("M5 FP32 matrix products required")
    rng = np.random.default_rng(495)
    shape = (batch, *spatial, channels + 1)
    values = mx.array(rng.standard_normal(shape, dtype=np.float32))[..., 1:]
    kernel = (channels // 2, 2, 2, 2, channels)
    weight = mx.array(rng.standard_normal(kernel, dtype=np.float32))
    bias = mx.array(rng.standard_normal(channels // 2, dtype=np.float32))
    expected = nonoverlapping_conv_transpose(values, weight, bias)
    actual = project_2x2x2(values, weight, bias)
    assert actual is not None
    np.testing.assert_array_equal(
        host_array(actual).view(np.uint32), host_array(expected).view(np.uint32),
    )


@pytest.mark.metal
def test_native_projection_uses_each_views_normalization() -> None:
    """Separate large offsets force each view to use its own mean and scale."""
    from nnunet_mlx.kernels.metal_native_norm import instance_norm

    mx, _ = import_mlx()
    rng = np.random.default_rng(91)
    data = rng.standard_normal((4, 8, 4, 16, 32), dtype=np.float32)
    data += np.arange(4, dtype=np.float32)[:, None, None, None, None] * 32
    x = mx.array(data)
    offsets = mx.array(rng.standard_normal(32, dtype=np.float32))
    head = mx.array(rng.standard_normal((3, 1, 1, 1, 32), dtype=np.float32))
    bias = mx.array(rng.standard_normal(3, dtype=np.float32))

    def project(features: array) -> array:
        return instance_norm(
            features, None, None, 1e-5, input_bias=offsets, negative_slope=0.01,
            projection=(head, bias),
        )

    expected = mx.concatenate([project(x[i:i + 1]) for i in range(4)])
    np.testing.assert_array_equal(
        host_array(project(x)).view(np.uint32), host_array(expected).view(np.uint32),
    )


@pytest.mark.metal
@pytest.mark.parametrize("channels", [1, 16, 32])
def test_in_plane_layers_match_native_volume_bits(
    tiny_spec: PlainConvUNetSpec, channels: int,
) -> None:
    """Keep independent planes, decoder channel order and 3-D normalization intact."""
    from nnunet_mlx.model.network import ConvNorm

    mx, _ = import_mlx()
    rng = np.random.default_rng(819)
    layer = ConvNorm(channels, 16, kernel_size=(1, 3, 3), stride=(1, 1, 1), spec=tiny_spec)
    layer.eval()
    layer.conv.weight = mx.array(rng.standard_normal((16, 1, 3, 3, channels), dtype=np.float32))
    values = mx.array(rng.standard_normal((1, 80, 96, 96, channels), dtype=np.float32))
    expected = layer.norm(layer.conv(values))
    actual = (
        layer.concatenated((values[..., :16], values[..., 16:]))
        if channels == 32 else layer(values)
    )
    np.testing.assert_array_equal(
        host_array(actual).view(np.uint32), host_array(expected).view(np.uint32),
    )


@pytest.mark.metal
@pytest.mark.parametrize(
    ("dims", "out_channels", "has_bias"),
    [(2, 3, False), (2, 4, True), (3, 3, False), (3, 4, True)],
)
@settings(max_examples=4, deadline=None, derandomize=True)
@given(
    grid=st.tuples(*(st.integers(1, 4) for _ in range(3))),
    kernel_extents=st.tuples(*(st.integers(1, 3) for _ in range(3))),
    batch=st.integers(1, 3),
)
@example(grid=(2, 3, 4), kernel_extents=(3, 1, 2), batch=2)
def test_nonoverlapping_transpose_places_every_kernel_tap(
    dims: int,
    grid: tuple[int, ...],
    kernel_extents: tuple[int, ...],
    batch: int,
    out_channels: int,
    has_bias: bool,
) -> None:
    """Compare both decoder layouts with an independent strided placement of each tap."""
    from nnunet_mlx.model.network import NonOverlappingConvTranspose3d
    from nnunet_mlx.prediction.arithmetic import NonOverlappingConvTranspose2d

    mx, nn = import_mlx()
    spatial, kernel = grid[:dims], kernel_extents[:dims]
    rng = np.random.default_rng(214)
    data = rng.integers(-5, 6, size=(batch, *spatial, 2)).astype(np.float32)
    weight = rng.integers(-7, 8, size=(out_channels, *kernel, 2)).astype(np.float32)
    bias = (
        rng.integers(-3, 4, size=(out_channels,)).astype(np.float32)
        if has_bias else np.zeros((out_channels,), dtype=np.float32)
    )
    layer = (
        NonOverlappingConvTranspose2d(
            nn.ConvTranspose2d(2, out_channels, kernel, stride=kernel, bias=has_bias),
        )
        if dims == 2
        else NonOverlappingConvTranspose3d(2, out_channels, kernel_size=kernel, bias=has_bias)
    )
    layer.eval()
    layer.weight = mx.array(weight)
    if has_bias:
        layer.bias = mx.array(bias)
    extent = tuple(size * stride for size, stride in zip(spatial, kernel, strict=True))
    expected = np.empty((batch, *extent, out_channels), dtype=np.float32)
    for tap in np.ndindex(kernel):
        placement = tuple(slice(offset, None, k) for offset, k in zip(tap, kernel, strict=True))
        expected[:, *placement, :] = data @ weight[:, *tap, :].T + bias
    np.testing.assert_array_equal(host_array(layer(mx.array(data))), expected, strict=True)


@pytest.mark.metal
@pytest.mark.parametrize("compute_fp16", [False, True])
def test_transpose_observes_updated_weights(compute_fp16: bool) -> None:
    from nnunet_mlx.model.network import nonoverlapping_conv_transpose

    mx, _ = import_mlx()
    values = mx.ones((1, 1, 1, 1, 1))
    weight = mx.ones((1, 2, 2, 2, 1))
    for scale in (1, 3):
        weight[:] = scale
        actual = nonoverlapping_conv_transpose(values, weight, None, compute_fp16=compute_fp16)
        np.testing.assert_array_equal(host_array(actual), np.full((1, 2, 2, 2, 1), scale))


@pytest.mark.metal
@pytest.mark.parametrize(("stride", "bottleneck"), [(2, False), (2, True), (3, False), (3, True)])
@settings(max_examples=4, deadline=None, derandomize=True)
@given(
    axis=st.integers(0, 2),
    width=st.integers(3, 10),
)
@example(axis=0, width=3)
@example(axis=2, width=3)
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
@pytest.mark.parametrize("backing_stride", (512, 1024, 1536))
@settings(max_examples=4, deadline=None, derandomize=True)
@given(
    shape=st.tuples(*(st.integers(2, 4).map(lambda size: size * 4) for _ in range(3))),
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


@pytest.mark.host
@pytest.mark.parametrize("precision", ["source-fp32", "fast-fp32"])
def test_totalsegmentator_profile_admits_source_and_fast_fp32(precision: str) -> None:
    """TotalSegmentator CT profile admits both source-fp32 and fast-fp32."""
    from nnunet_mlx.prediction.source import (
        TOTALSEGMENTATOR_CT_SOURCE_PROFILE,
        resolve_inference_source_profile,
        validate_inference_model_identity,
    )

    profile = resolve_inference_source_profile(TOTALSEGMENTATOR_CT_SOURCE_PROFILE)
    validate_inference_model_identity(
        profile,
        plans_json={"dataset_name": "Dataset291_TotalSegmentator_part1_organs_1559subj"},
        trainer_name="nnUNetTrainerNoMirroring",
        configuration="3d_fullres",
        precision=precision,
    )


@pytest.mark.metal
def test_nax_3d_unet_matches_fallback_across_multichannel_stem_and_decoder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compare NAX fast-fp32 3D U-Net (2..4ch stem + 16-aligned decoder) with non-NAX fallback."""
    from nnunet_mlx.model.network import PlainConvUNet
    from nnunet_mlx.model.topology import PlainConvUNetSpec

    mx, _ = import_mlx()
    mx.random.seed(905)
    spec = PlainConvUNetSpec(
        input_channels=3,
        num_classes=3,
        features=(16, 32),
        kernel_sizes=((3, 3, 3), (3, 3, 3)),
        strides=((1, 1, 1), (2, 2, 2)),
        encoder_convs=(2, 2),
        decoder_convs=(2,),
        conv_bias=True,
    )
    model = PlainConvUNet(spec)
    model.eval()
    values = mx.array(np.random.default_rng(905).normal(size=(1, 16, 16, 16, 3)).astype(np.float32))
    monkeypatch.setenv("MEDMLX_NAX_CONV", "1")
    nax_out = host_array(model(values), copy=True)
    monkeypatch.setenv("MEDMLX_NAX_CONV", "0")
    fallback_out = host_array(model(values), copy=True)
    np.testing.assert_allclose(nax_out, fallback_out, rtol=1e-4, atol=1e-4)


@pytest.mark.metal
@pytest.mark.parametrize("bottleneck", [False, True])
@pytest.mark.parametrize("fast_fp16", [False, True])
def test_settled_residual_inference_matches_lazy_bitwise(
    monkeypatch: pytest.MonkeyPatch,
    bottleneck: bool,
    fast_fp16: bool,
) -> None:
    """Settling every tensor must match lazy residual inference bit for bit.

    Covers basic and bottleneck blocks, identity/pooled/projected shortcuts,
    fast-fp16, a ``final_upsample`` override, and both crop and pad in
    ``_match_spatial``.
    """
    from nnunet_mlx.model import network

    mx, _ = import_mlx()
    mx.random.seed(911)
    spec = ResidualEncoderUNetSpec(
        input_channels=1,
        num_classes=3,
        stem_channels=4,
        features=(8, 8, 16),
        kernel_sizes=((3, 3, 3), (3, 3, 3), (3, 3, 3)),
        strides=((1, 1, 1), (2, 2, 2), (2, 2, 2)),
        encoder_blocks=(2, 2, 1),
        decoder_convs=(2, 2),
        conv_bias=True,
        bottleneck_channels=(4, 4, 8) if bottleneck else None,
    )
    model = network.ResidualEncoderUNet(spec)
    model.eval()
    if fast_fp16:
        network.configure_fast_fp16(model)
    values = mx.array(np.random.default_rng(911).normal(size=(1, 8, 8, 8, 1)).astype(np.float32))
    base_upsample = cast("Callable[[array], array]", model.final_upsample())

    def mismatched_upsample(tensor: array) -> array:
        """Expand axis 1 and shrink axis 2 so ``_match_spatial`` both crops and pads."""
        raised = base_upsample(tensor)
        padded = mx.pad(raised, [(0, 0), (1, 2), (0, 0), (0, 0), (0, 0)])
        return padded[:, :, 1:-2, :, :]

    for override in (None, mismatched_upsample):
        monkeypatch.setattr(network, "_SETTLE_BYTES", 1 << 62)
        lazy = host_array(
            model.forward_with_final_upsample(values, final_upsample=override),
            copy=True,
        )
        monkeypatch.setattr(network, "_SETTLE_BYTES", 0)
        monkeypatch.setattr(network, "_RESIDUAL_BLOCK_BYTES", 0)
        settled = host_array(
            model.forward_with_final_upsample(values, final_upsample=override),
            copy=True,
        )
        assert np.all(np.isfinite(settled))
        np.testing.assert_array_equal(settled.view(np.uint32), lazy.view(np.uint32), strict=True)


@pytest.mark.metal
@pytest.mark.parametrize("channels", [32, 64])
def test_residual_register_activation_matches_materialized_shortcut(
    tiny_residual_spec: ResidualEncoderUNetSpec, channels: int, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fold replacement must release packed filters and use the new normalization parameters."""
    from medmlx_core.nax_conv import PackedWeightCache, nax_available
    from medmlx_core.runtime import apple_gpu_generation, tf32_active

    from nnunet_mlx.model import network

    mx, _ = import_mlx()
    if (
        not nax_available(mx) or tf32_active()
        or apple_gpu_generation(mx) != 17
    ):
        pytest.skip("M5 Max FP32 matrix products required")
    cache = PackedWeightCache()
    monkeypatch.setattr(network, "_PACKED_WEIGHT_CACHE", cache)
    mx.random.seed(450)
    block = network.ResidualBlock(
        channels, channels, kernel_size=(3, 3, 3), stride=(1, 1, 1), spec=tiny_residual_spec,
    )
    block.eval()
    x = mx.random.normal((1, 64, 96, 96, channels))
    block.conv1.conv.bias = mx.random.normal((channels,))
    block.conv2.conv.bias = mx.random.normal((channels,))
    for _ in range(2):
        block.conv1.norm.bias = mx.random.normal((channels,))
        block.conv1.norm.weight = mx.random.normal((channels,))
        reference = host_array(block(x), copy=True)
        actual = host_array(block.settled(x))
        np.testing.assert_array_equal(actual.view(np.uint32), reference.view(np.uint32))
        packed = cache.get(block.conv2.conv.weight, layout="ndhwc", mx=mx)
        previous = ref(packed)
        del packed
        block.conv2.conv.weight = mx.random.normal(block.conv2.conv.weight.shape) * 0.01
        assert previous() is None


@pytest.mark.metal
@pytest.mark.parametrize(
    ("layers", "classes", "width"),
    [(1, 3, 96), (1, 9, 96), (1, 18, 96), (2, 3, 96), (2, 118, 96), (2, 3, 112)],
)
def test_residual_decoder_logits_match_materialized_projection(
    tiny_residual_spec: ResidualEncoderUNetSpec, layers: int, classes: int,
    width: int, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise the partial final matrix fragment and both independently rounded branches."""
    from medmlx_core.nax_conv import nax_available
    from medmlx_core.runtime import apple_gpu_generation, tf32_active

    from nnunet_mlx.model import network

    mx, nn = import_mlx()
    if (
        not nax_available(mx) or tf32_active()
        or apple_gpu_generation(mx) != 17
    ):
        pytest.skip("M5 Max FP32 matrix products required")
    mx.random.seed(905)
    decoder = network.StackedConvs(
        layers, 64, 32, kernel_size=(3, 3, 3), initial_stride=(1, 1, 1), spec=tiny_residual_spec,
    )
    head = nn.Conv3d(32, classes, 1)
    decoder.eval()
    head.eval()
    head.bias = mx.random.normal((classes,))
    shape = (1, 64, 96, width, 32)
    pair = (mx.random.normal(shape), mx.random.normal(shape))
    features = decoder.concatenated(pair)
    reference = mx.matmul(features, mx.reshape(head.weight, (classes, 32)).T) + head.bias
    inputs: list[array | tuple[array, array]] = [pair]
    with monkeypatch.context() as disabled:
        disabled.setenv("MEDMLX_NAX_CONV", "0")
        assert decoder.settled_logits(inputs, head) is None
        assert inputs[0] is pair
    actual = decoder.settled_logits(inputs, head)
    assert actual is not None
    assert not inputs
    np.testing.assert_array_equal(
        host_array(actual).view(np.uint32), host_array(reference).view(np.uint32),
    )


@pytest.mark.metal
@pytest.mark.parametrize("channels", [6, 8])
def test_fused_residual_inference_kernels_match_unfused_bitwise(channels: int) -> None:
    """Fused residual norm, 2x2x2 pool and unpack transpose match unfused equivalents bitwise."""
    from nnunet_mlx.kernels.metal_native_norm import instance_norm
    from nnunet_mlx.kernels.metal_residual_ops import avg_pool3d_2x2x2
    from nnunet_mlx.model.network import NonOverlappingConvTranspose3d, ResidualEncoderUNet

    mx, nn = import_mlx()
    rng = np.random.default_rng(912 + channels)
    values = mx.array(rng.normal(size=(2, 4, 6, 4, channels)).astype(np.float32))
    residual = mx.array(rng.normal(size=(2, 4, 6, 4, channels)).astype(np.float32))
    weight = mx.array(rng.normal(size=(channels,)).astype(np.float32))
    bias = mx.array(rng.normal(size=(channels,)).astype(np.float32))
    input_bias = mx.array(rng.normal(size=(channels,)).astype(np.float32))

    expected_norm = nn.leaky_relu(
        instance_norm(values, weight, bias, 1e-5, input_bias=input_bias) + residual,
        negative_slope=0.01,
    )
    actual_norm = instance_norm(
        values, weight, bias, 1e-5, input_bias=input_bias, residual=residual, negative_slope=0.01,
    )
    np.testing.assert_array_equal(
        host_array(actual_norm).view(np.uint32),
        host_array(expected_norm).view(np.uint32),
        strict=True,
    )
    if channels % 4 == 0:
        np.testing.assert_array_equal(
            host_array(avg_pool3d_2x2x2(values)).view(np.uint32),
            host_array(nn.AvgPool3d((2, 2, 2))(values)).view(np.uint32),
            strict=True,
        )
    up = NonOverlappingConvTranspose3d(channels, channels, kernel_size=(2, 2, 2), bias=True)
    up.train()
    up_unfused = host_array(up(values), copy=True)
    up.eval()
    up_fused = host_array(up(values), copy=True)
    np.testing.assert_array_equal(up_fused.view(np.uint32), up_unfused.view(np.uint32), strict=True)

    mx.random.seed(913 + channels)
    spec = ResidualEncoderUNetSpec(
        input_channels=1,
        num_classes=5,
        features=(channels, channels * 2),
        kernel_sizes=((3, 3, 3), (3, 3, 3)),
        strides=((1, 1, 1), (2, 2, 2)),
        encoder_blocks=(1, 1),
        decoder_convs=(1,),
        conv_bias=True,
    )
    model = ResidualEncoderUNet(spec)
    patch = mx.array(rng.normal(size=(1, 8, 8, 8, 1)).astype(np.float32))
    model.train()
    unfused = host_array(model(patch), copy=True)
    model.eval()
    fused = host_array(model(patch), copy=True)
    # train() routes norms through differentiable MLX ops whose reduction differs slightly in ULP.
    np.testing.assert_allclose(fused, unfused, rtol=1e-5, atol=1e-5)


@pytest.mark.metal
def test_model_train_enables_differentiable_norms(tiny_spec: PlainConvUNetSpec) -> None:
    """Calling train() enables differentiable instance normalization without separate setup."""
    from mlx import core as mx
    from mlx.nn import value_and_grad

    from nnunet_mlx.model.network import PlainConvUNet, SpatialInstanceNorm

    model = PlainConvUNet(tiny_spec)
    model.eval()
    norms = [mod for _, mod in model.named_modules() if isinstance(mod, SpatialInstanceNorm)]
    assert norms and all(not norm.differentiable for norm in norms)
    model.train()
    assert all(norm.differentiable for norm in norms)
    x = mx.ones((1, 8, 8, 8, tiny_spec.input_channels), dtype=mx.float32)

    def objective(inp: mx.array) -> mx.array:
        return mx.mean(model(inp) ** 2)

    loss, _ = value_and_grad(model, objective)(x)
    loss_host = host_array(loss)
    assert np.all(np.isfinite(loss_host)) and np.all(loss_host >= 0.0)
