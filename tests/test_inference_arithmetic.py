"""Ordered 3-D convolution and normalization against the pinned CPU oracle."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import cast
from weakref import ReferenceType, ref

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from nnunet_reference.arrays import host_array
from nnunet_reference.oracle.fixtures import raw_inference_fixture

from nnunet_mlx.errors import ContractError
from nnunet_mlx.kernels.metal_instance_norm import (
    affine_from_statistics,
    instance_norm,
    inverse_standard_deviation,
    spatial_statistics,
)
from nnunet_mlx.model.topology import PlainConvUNetSpec, ResidualEncoderUNetSpec
from nnunet_mlx.runtime import import_mlx, tree_flatten, validate_inference_execution


@pytest.mark.oracle
@pytest.mark.metal
@pytest.mark.parametrize(
    ("channels", "outputs", "stride"),
    [
        (1, 8, (1, 1, 1)),
        (32, 8, (1, 1, 1)),
        (128, 8, (1, 1, 1)),
        (1, 64, (1, 1, 1)),
        (3, 64, (1, 1, 1)),
        (32, 64, (2, 1, 2)),
    ],
)
def test_ordered_convolution_matches_bias_first_cpu_reduction(
    channels: int,
    outputs: int,
    stride: tuple[int, int, int],
) -> None:
    """Match ordered convolution to the recorded bias-first CPU reduction."""
    torch = pytest.importorskip("torch")
    mx, nn = import_mlx()
    torch.manual_seed(813)
    source = torch.nn.Conv3d(channels, outputs, 3, padding=1, stride=stride).eval()
    native = nn.Conv3d(channels, outputs, 3, padding=1, stride=stride)
    native.weight = mx.array(np.moveaxis(source.weight.detach().numpy(), 1, -1))
    native.bias = mx.array(source.bias.detach().numpy())
    from nnunet_mlx.prediction.arithmetic import OrderedConv3d

    candidate = OrderedConv3d(native)
    candidate.eval()
    data = np.random.default_rng(34).normal(size=(2, channels, 8, 8, 8)).astype(np.float32)
    with torch.inference_mode():
        expected = source(torch.from_numpy(data)).numpy()
    actual = candidate(mx.array(np.moveaxis(data, 1, -1)))
    mx.eval(actual)
    np.testing.assert_array_equal(np.moveaxis(host_array(actual), -1, 1), expected)


@pytest.mark.oracle
@pytest.mark.metal
def test_ordered_normalization_matches_cpu_statistics_and_affine() -> None:
    """Compare ordered normalization statistics and affine output with CPU results."""
    torch = pytest.importorskip("torch")
    mx, _ = import_mlx()
    rng = np.random.default_rng(39)
    data = rng.normal(size=(2, 5, 8, 8, 8)).astype(np.float32)
    weight = rng.normal(size=5).astype(np.float32)
    bias = rng.normal(size=5).astype(np.float32)
    with torch.inference_mode():
        expected = torch.nn.functional.instance_norm(
            torch.from_numpy(data), weight=torch.from_numpy(weight), bias=torch.from_numpy(bias),
            eps=1e-5,
        ).numpy()
    actual = instance_norm(
        mx.array(np.moveaxis(data, 1, -1)), mx.array(weight), mx.array(bias), 1e-5,
    )
    mx.eval(actual)
    np.testing.assert_array_equal(np.moveaxis(host_array(actual), -1, 1), expected)


def test_inverse_square_root_resolves_near_float32_midpoint() -> None:
    """Check inverse-square-root rounding near an FP32 midpoint."""
    mx, _ = import_mlx()
    # One correction rounded down; the CPU oracle rounds to the upper neighbor.
    variance = mx.array([0.0005881802062503994], dtype=mx.float32)
    actual = inverse_standard_deviation(variance, 1e-5)
    mx.eval(actual)
    np.testing.assert_array_equal(host_array(actual), np.array([40.88688278198242], np.float32))


@pytest.mark.oracle
@pytest.mark.metal
@pytest.mark.parametrize("output_fma", [False, True])
@pytest.mark.parametrize(
    "shape",
    [
        (1, 5, 5, 512),
        (1, 10, 10, 512),
        (1, 20, 20, 512),
        (1, 40, 40, 512),
        (1, 80, 80, 256),
        (1, 160, 160, 128),
        (1, 320, 320, 64),
        (1, 640, 640, 32),
        (2, 17, 19, 7),
        (2, 3, 5, 257),
        (1, 1, 3, 5),
        (1, 3, 3, 3, 2),
        (1, 5, 7, 11, 7),
    ],
)
def test_ordered_normalization_arbitrary_spatial_statistics_and_affine(
    shape: tuple[int, ...],
    output_fma: bool,
) -> None:
    """Compare ordered statistics and affine output across spatial sizes."""
    torch = pytest.importorskip("torch")
    mx, _ = import_mlx()
    rng = np.random.default_rng(604)
    values = rng.normal(size=shape).astype(np.float32)
    weight = rng.normal(size=shape[-1]).astype(np.float32)
    bias = rng.normal(size=shape[-1]).astype(np.float32)
    axes = tuple(range(1, len(shape) - 1))
    source = torch.from_numpy(values)
    mean = source.double().mean(dim=axes, keepdim=True).float()
    variance = ((source - mean) ** 2).double().sum(dim=axes, keepdim=True).float()
    variance = variance / int(np.prod(shape[1:-1]))
    inverse = (variance.double() + 1e-5).rsqrt().float()
    alpha = inverse * torch.from_numpy(weight)
    beta = (-mean.double() * alpha.double() + torch.from_numpy(bias).double()).float()
    affine = (
        (source.double() * alpha.double() + beta.double()).float()
        if output_fma
        else source * alpha + beta
    ).numpy()
    arguments = (mx.array(values), mx.array(weight), mx.array(bias), 1e-5)
    actual_stats = spatial_statistics(mx.array(values), 1e-5)
    actual = instance_norm(*arguments, output_fma=output_fma)
    mx.eval(*actual_stats, actual)
    for observed, expected in zip(actual_stats, (mean, variance, inverse), strict=True):
        assert observed.shape == (shape[0], *((1,) * len(axes)), shape[-1])
        np.testing.assert_array_equal(host_array(observed), expected.numpy())
    np.testing.assert_array_equal(host_array(actual), affine)
    with torch.inference_mode():
        nchw = torch.from_numpy(np.ascontiguousarray(np.moveaxis(values, -1, 1)))
        _, saved_mean, saved_inverse = torch.ops.aten.native_batch_norm.default(
            nchw.reshape(1, shape[0] * shape[-1], *shape[1:-1]),
            torch.from_numpy(weight).repeat(shape[0]), torch.from_numpy(bias).repeat(shape[0]),
            None, None, True, 0.0, 1e-5,
        )
        expected_output = torch.nn.functional.instance_norm(
            nchw, weight=torch.from_numpy(weight), bias=torch.from_numpy(bias), eps=1e-5,
        ).numpy()
    np.testing.assert_allclose(
        np.moveaxis(host_array(actual), -1, 1), expected_output, rtol=1e-6, atol=1e-6,
    )
    np.testing.assert_array_equal(host_array(actual_stats[0]).reshape(-1), saved_mean.numpy())
    np.testing.assert_array_equal(host_array(actual_stats[2]).reshape(-1), saved_inverse.numpy())
    injected = affine_from_statistics(
        mx.array(values), mx.array(saved_mean.numpy()), mx.array(saved_inverse.numpy()),
        mx.array(weight), mx.array(bias), output_fma=output_fma,
    )
    np.testing.assert_array_equal(host_array(actual), host_array(injected))
    repeated = instance_norm(*arguments, output_fma=output_fma)
    np.testing.assert_array_equal(host_array(actual), host_array(repeated))


@pytest.mark.parametrize(
    ("encoder_convs", "decoder_convs"),
    [((2, 2), (2,)), ((1, 3), (1,)), ((3, 1), (3,))],
)
def test_totalsegmentator_fusions_preserve_logits_and_checkpoint_updates(
    tiny_spec: PlainConvUNetSpec,
    encoder_convs: tuple[int, ...],
    decoder_convs: tuple[int, ...],
) -> None:
    """Preserve logits and checkpoint changes through qualified fusions."""
    from nnunet_mlx.prediction.source import TOTALSEGMENTATOR_CT_SOURCE_PROFILE

    mx, _ = import_mlx()
    mx.random.seed(412)
    spec = replace(tiny_spec, encoder_convs=encoder_convs, decoder_convs=decoder_convs)
    from nnunet_mlx.model.network import PlainConvUNet
    from nnunet_mlx.prediction.arithmetic import apply_inference_arithmetic

    generic, optimized = PlainConvUNet(spec), PlainConvUNet(spec)
    for model in (generic, optimized):
        model.eval()
    parameters = tree_flatten(generic.parameters())
    optimized.load_weights(parameters)
    apply_inference_arithmetic(generic, "source-fp32")
    apply_inference_arithmetic(
        optimized, "source-fp32", source_profile=TOTALSEGMENTATOR_CT_SOURCE_PROFILE,
    )
    values = mx.random.normal((1, 8, 8, 8, 1))
    expected, actual = host_array(generic(values)), host_array(optimized(values))
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))

    updated = [(name, parameter + 0.125) for name, parameter in parameters]
    generic.load_weights(updated)
    optimized.load_weights(updated)
    expected_updated = host_array(generic(values))
    actual_updated = host_array(optimized(values))
    assert np.any(expected_updated != expected)
    np.testing.assert_array_equal(actual_updated.view(np.uint32), expected_updated.view(np.uint32))
    optimized.train()
    with pytest.raises(ContractError):
        optimized(values)


@pytest.mark.oracle
@pytest.mark.metal
@pytest.mark.parametrize(
    "values",
    [
        [1.0, 1.0, 1.0],
        [1.0, 1.0000001192092896, 0.9999999403953552],
        [100000000.0, 1.0, -100000000.0],
        [0.125] * 127 + [-0.125, 0.25],
    ],
)
def test_ordered_norm_nonpower_reduction_edges(
    values: list[float],
) -> None:
    """Check ordered normalization at non-power-of-two reduction sizes."""
    torch = pytest.importorskip("torch")
    mx, _ = import_mlx()
    source = torch.tensor(values, dtype=torch.float32).reshape(1, 1, -1, 1)
    mean = source.double().mean(dim=(1, 2), keepdim=True).float()
    variance = ((source - mean) ** 2).double().sum(dim=(1, 2), keepdim=True).float()
    variance = variance / source.numel()
    inverse = (variance.double() + 1e-5).rsqrt().float()
    actual_stats = spatial_statistics(mx.array(source.numpy()), 1e-5)
    for actual, expected in zip(actual_stats, (mean, variance, inverse), strict=True):
        np.testing.assert_array_equal(host_array(actual), expected.numpy())
    with torch.inference_mode():
        expected_output = torch.nn.functional.instance_norm(source.movedim(-1, 1)).numpy()
    actual_output = instance_norm(mx.array(source.numpy()), mx.ones((1,)), mx.zeros((1,)), 1e-5)
    np.testing.assert_array_equal(np.moveaxis(host_array(actual_output), -1, 1), expected_output)


@pytest.mark.metal
def test_fast_fp16_preserves_fp32_weights_and_closely_matches_fast_fp32(
    tmp_path: Path,
    tiny_residual_spec: ResidualEncoderUNetSpec,
) -> None:
    """fast-fp16 runs 3-D convs in FP16 while keeping parameters and outputs FP32."""
    from nnunet_mlx.model.folder import load_model_bundle
    from nnunet_mlx.model.network import (
        PlainConvUNet,
        ResidualEncoderUNet,
        configure_fast_fp16,
    )
    from nnunet_mlx.plans import PlansContract
    from nnunet_mlx.prediction.pipeline import ModelFolderPredictor
    from nnunet_mlx.storage.checkpoint import (
        CheckpointIdentity,
        InferenceCheckpointState,
        save_inference_checkpoint,
    )

    mx, _ = import_mlx()
    mx.random.seed(907)
    plain_spec = PlainConvUNetSpec(
        input_channels=1,
        num_classes=3,
        features=(16, 32),
        kernel_sizes=((3, 3, 3), (3, 3, 3)),
        strides=((1, 1, 1), (2, 2, 2)),
        encoder_convs=(2, 2),
        decoder_convs=(2,),
        conv_bias=True,
    )
    res_spec = replace(tiny_residual_spec, features=(16, 32, 32))
    values = mx.random.normal((1, 8, 8, 8, 1))

    pairs: tuple[
        tuple[PlainConvUNet | ResidualEncoderUNet, PlainConvUNet | ResidualEncoderUNet], ...
    ] = (
        (PlainConvUNet(plain_spec), PlainConvUNet(plain_spec)),
        (ResidualEncoderUNet(res_spec), ResidualEncoderUNet(res_spec)),
    )
    for model32, model16 in pairs:
        model32.eval()
        model16.eval()
        params = tree_flatten(model32.parameters())
        model16.load_weights(params)
        configure_fast_fp16(model16)
        validate_inference_execution(model16)
        assert model16.inference_precision == "fast-fp16"
        assert all(value.dtype == mx.float32 for _, value in tree_flatten(model16.parameters()))

        logits32 = model32(values)
        logits16 = model16(values)
        assert logits16.dtype == mx.float32
        arr32 = host_array(logits32)
        arr16 = host_array(logits16)
        assert np.all(np.isfinite(arr16))
        assert float(np.max(np.abs(arr32 - arr16))) < 0.05
        equal = np.argmax(arr32, axis=-1) == np.argmax(arr16, axis=-1)
        agreement = int(np.count_nonzero(equal)) / equal.size
        assert agreement > 0.99

    plans, dataset = raw_inference_fixture()
    folder_spec = PlainConvUNetSpec.from_plans(
        PlansContract.from_payload(plans, configuration="3d_fullres").topology_payload(),
        configuration="3d_fullres",
        input_channels=1,
        num_classes=2,
    )
    folder = tmp_path / "model"
    folder.mkdir()
    (folder / "plans.json").write_text(json.dumps(plans), encoding="utf-8")
    (folder / "dataset.json").write_text(json.dumps(dataset), encoding="utf-8")
    save_inference_checkpoint(
        folder / "fold_0" / "checkpoint_final",
        model=PlainConvUNet(folder_spec),
        state=InferenceCheckpointState(
            identity=CheckpointIdentity("nnUNetTrainer", "3d_fullres", 0),
            current_epoch=1000,
            spatial_dims=3,
            inference_allowed_mirroring_axes=(0, 1, 2),
            dropped_source_keys=(),
        ),
    )
    bundle = load_model_bundle(folder, configuration="3d_fullres", precision="fast-fp16")
    assert bundle.precision == "fast-fp16"
    assert getattr(bundle.models[0], "inference_precision", None) == "fast-fp16"
    with pytest.raises(ContractError, match="compile_models=False"):
        ModelFolderPredictor(bundle, compile_models=True)


@pytest.mark.metal
@settings(max_examples=12, deadline=None, derandomize=True)
@given(
    residual=st.booleans(),
    in_channels=st.integers(1, 3),
    num_classes=st.integers(2, 5),
    conv_bias=st.booleans(),
    seed=st.integers(0, 500),
)
def test_fast_fp16_preserves_fp32_parameters_and_tracks_fp32_across_topologies(
    tiny_residual_spec: ResidualEncoderUNetSpec,
    residual: bool,
    in_channels: int,
    num_classes: int,
    conv_bias: bool,
    seed: int,
) -> None:
    """Enable FP16 conv/upsample compute while keeping FP32 parameters and outputs."""
    from nnunet_mlx.model.network import (
        ConvNorm,
        NonOverlappingConvTranspose3d,
        PlainConvUNet,
        ResidualEncoderUNet,
        configure_fast_fp16,
    )

    mx, _ = import_mlx()
    mx.random.seed(seed)
    if residual:
        spec = replace(
            tiny_residual_spec,
            input_channels=in_channels,
            num_classes=num_classes,
            features=(16, 32, 32),
            conv_bias=conv_bias,
        )
        model32: PlainConvUNet | ResidualEncoderUNet = ResidualEncoderUNet(spec)
        model16: PlainConvUNet | ResidualEncoderUNet = ResidualEncoderUNet(spec)
    else:
        plain_spec = PlainConvUNetSpec(
            input_channels=in_channels,
            num_classes=num_classes,
            features=(16, 32),
            kernel_sizes=((3, 3, 3), (3, 3, 3)),
            strides=((1, 1, 1), (2, 2, 2)),
            encoder_convs=(2, 2),
            decoder_convs=(2,),
            conv_bias=conv_bias,
        )
        model32 = PlainConvUNet(plain_spec)
        model16 = PlainConvUNet(plain_spec)

    model32.eval()
    model16.eval()
    model16.load_weights(tree_flatten(model32.parameters()))
    configure_fast_fp16(model16)
    validate_inference_execution(model16)

    assert model16.inference_precision == "fast-fp16"
    assert all(value.dtype == mx.float32 for _, value in tree_flatten(model16.parameters()))
    for _, layer in model16.named_modules():
        if isinstance(layer, (ConvNorm, NonOverlappingConvTranspose3d)):
            assert layer.compute_fp16 is True

    raw_input = np.random.default_rng(seed).normal(
        size=(1, 8, 8, 8, in_channels)
    ).astype(np.float32)
    values = mx.array(raw_input)
    out32 = host_array(model32(values))
    logits16 = model16(values)
    assert logits16.dtype == mx.float32
    out16 = host_array(logits16)
    assert np.all(np.isfinite(out16))
    assert float(np.max(np.abs(out32 - out16))) < 0.1


@pytest.mark.host
@settings(max_examples=20, deadline=None, derandomize=True)
@given(
    count=st.integers(1, 5),
    accumulation=st.sampled_from(("float32", "nnunet-fp16")),
    negative_zero=st.booleans(),
    seed=st.integers(0, 1000),
)
@example(count=1, accumulation="nnunet-fp16", negative_zero=True, seed=0)
@example(count=3, accumulation="nnunet-fp16", negative_zero=False, seed=7)
def test_combine_fold_logits_streams_exact_accumulation_and_releases_folds(
    count: int, accumulation: str, negative_zero: bool, seed: int,
) -> None:
    """Stream folds in accumulation order, preserve -0.0 at count=1, and release prior folds."""
    from nnunet_mlx.prediction.inference import LogitArray, combine_fold_logits

    rng = np.random.default_rng(seed)
    dtype = np.float16 if accumulation == "nnunet-fp16" else np.float32
    raw_folds: list[LogitArray] = []
    for index in range(count):
        arr = cast(LogitArray, rng.normal(scale=4.0, size=(2, 3, 4)).astype(dtype))
        if index == 0 and negative_zero:
            arr[0, 0, 0] = dtype(-0.0)
        raw_folds.append(arr)

    if count == 3 and accumulation == "nnunet-fp16":
        # Non-associative cancellation check: 2048 + 1 - 2048 == 0 in order.
        raw_folds[0][0, 0, 0] = np.float16(2048.0)
        raw_folds[1][0, 0, 0] = np.float16(1.0)
        raw_folds[2][0, 0, 0] = np.float16(-2048.0)

    expected = raw_folds[0].copy()
    if count > 1:
        for arr in raw_folds[1:]:
            expected += arr
        expected /= np.float32(count)

    refs: list[ReferenceType[LogitArray]] = []

    def stream_folds() -> Iterator[LogitArray]:
        for idx, arr in enumerate(raw_folds):
            if idx >= 2:
                assert refs[-1]() is None
            fold = arr.copy()
            if idx >= 1:
                refs.append(ref(fold))
            yield fold
            del fold
        raw_folds.clear()

    actual = combine_fold_logits(stream_folds(), count=count, accumulation=accumulation)
    view_type = np.uint16 if accumulation == "nnunet-fp16" else np.uint32
    assert actual.dtype == np.dtype(dtype)
    np.testing.assert_array_equal(actual.view(view_type), expected.view(view_type), strict=True)

    bad: list[LogitArray] = [
        cast(LogitArray, np.ones((2, 2, 2), dtype=dtype)) for _ in range(count)
    ]
    bad[-1][0, 0, 0] = dtype(float("inf"))
    with pytest.raises(ContractError, match="non-finite"):
        combine_fold_logits(iter(bad), count=count, accumulation=accumulation)
