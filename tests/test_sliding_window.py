"""Sliding-window accumulation compared with pinned upstream, and compiled inference."""

from __future__ import annotations

from dataclasses import replace
from math import prod
from typing import TYPE_CHECKING, Literal, cast

if TYPE_CHECKING:
    from mlx.core import array

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from nnunet_reference.arrays import host_array
from nnunet_reference.oracle.network import real_image_input

from nnunet_mlx.model.topology import PlainConvUNetSpec, ResidualEncoderUNetSpec
from nnunet_mlx.prediction.sliding_window import nnunet_fp16_gaussian, predict_logits
from nnunet_mlx.runtime import compile_inference_model, import_mlx


class PointwiseModel:
    def __init__(self, scale: float = 1.0) -> None:
        self.scale = scale

    def __call__(self, values: array) -> array:
        """Return deterministic pointwise logits for tile tests."""
        mx, _ = import_mlx()
        return mx.concatenate((values * self.scale, -values * self.scale), axis=-1)


@pytest.mark.metal
@pytest.mark.parametrize("depth, step", [(11, 0.5), (8, 1.0), (5, 0.25)])
def test_ordered_multiclass_tiles_match_dense_sums(
    depth: int, step: float, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Carry each overlap once and round products before adding the next class score."""
    from itertools import product

    from nnunet_mlx.prediction import sliding_window as sw

    mx, _ = import_mlx()
    shape = (depth, 6, 7)
    patch = (4, 5, 6)
    classes = 33
    rng = np.random.default_rng(117)
    weights = sw.gaussian_importance(patch)[..., None]
    sums = np.zeros((*shape, classes), dtype=np.float32)
    counts = np.zeros((*shape, 1), dtype=np.float32)
    tiles: list[array] = []
    for start in product(*sw.compute_steps(shape, patch, step_fraction=step)):
        window = tuple(slice(i, i + n) for i, n in zip(start, patch, strict=True))
        scores = rng.standard_normal((*patch, classes), dtype=np.float32)
        sums[window] += scores * weights
        counts[window] += weights
        tiles.append(mx.array(scores[None]))
    predictions = iter(tiles)
    monkeypatch.setattr(sw, "_FINALIZE_SLAB_BUDGET_BYTES", 1)
    actual = predict_logits(
        lambda _: next(predictions), np.zeros((1, *shape), dtype=np.float32),
        patch_size=patch, num_classes=classes, step_fraction=step,
    )
    expected = np.moveaxis(sums / counts, -1, 0)
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


@pytest.mark.metal
@pytest.mark.parametrize("classes", [3, 30])
def test_mirrored_running_sum_preserves_order_bitwise(classes: int) -> None:
    """Materializing each running sum retains the original ordered FP32 arithmetic."""
    from itertools import combinations

    from nnunet_mlx.prediction.sliding_window import mirrored_prediction

    mx, nn = import_mlx()
    mx.random.seed(715)
    model = nn.Conv3d(1, classes, 3, padding=1)
    shape = (1, 8, 7, 6, 1) if classes == 3 else (1, 64, 64, 72, 1)
    tile = mx.array(np.random.default_rng(715).normal(size=shape).astype(np.float32))
    outputs = [host_array(model(tile)).astype(np.float32, copy=False)]
    for count in range(1, 4):
        for selected in combinations((1, 2, 3), count):
            output = model(mx.contiguous(mx.flip(tile, axis=selected)))
            outputs.append(
                host_array(mx.flip(output, axis=selected)).astype(np.float32, copy=False)
            )
    expected = outputs[0].copy()
    for output in outputs[1:]:
        expected += output
    expected /= len(outputs)
    actual = mirrored_prediction(
        model, tile, (0, 1, 2), mx, num_classes=classes,
    )
    mx.eval(actual)
    np.testing.assert_array_equal(host_array(actual), expected)


@pytest.mark.metal
@pytest.mark.parametrize("residual", [False, True])
@settings(max_examples=10, deadline=None, derandomize=True)
@given(
    coordinate=st.tuples(st.integers(0, 7), st.integers(0, 7), st.integers(9, 11)),
    changed=st.floats(min_value=0.0, max_value=8.0, width=32),
)
@example(coordinate=(3, 5, 11), changed=7)
def test_constant_and_nearly_constant_host_tiles_match_all_device_views(
    tiny_spec: PlainConvUNetSpec, tiny_residual_spec: ResidualEncoderUNetSpec, residual: bool,
    coordinate: tuple[int, int, int], changed: float,
) -> None:
    """Cover asymmetric padding on a constant tile and one off-center voxel on the next."""
    from nnunet_mlx.model.network import PlainConvUNet, ResidualEncoderUNet

    mx, _ = import_mlx()
    mx.random.seed(173)
    model = (
        ResidualEncoderUNet(replace(tiny_residual_spec, input_channels=2))
        if residual else PlainConvUNet(replace(tiny_spec, input_channels=2))
    )
    model.eval()
    data = np.ones((2, 8, 8, 12), dtype=np.float32)
    data[1] = -2
    data[1, *coordinate] = changed
    from_host, from_device = (
        predict_logits(model, source, patch_size=(8, 8, 8), num_classes=3, mirroring_axes=(0, 1, 2))
        for source in (data, mx.array(data))
    )
    np.testing.assert_array_equal(from_host.view(np.uint32), from_device.view(np.uint32))


@pytest.mark.metal
@settings(max_examples=12, deadline=None, derandomize=True)
@given(
    axes=st.lists(st.integers(0, 2), unique=True, max_size=3).map(tuple),
    first=st.integers(-64, 64), spacing=st.integers(1, 8),
)
@example(axes=(0, 1, 2), first=1, spacing=1)
def test_constant_tile_preserves_stateful_callable_predictions(
    axes: tuple[int, ...], first: int, spacing: int,
) -> None:
    """A custom predictor can return a different score for each identical input."""
    mx, _ = import_mlx()
    views = 1 << len(axes)
    scores = iter(range(first, first + views * spacing, spacing))

    def next_score(tile: array) -> array:
        return mx.full(tile.shape, next(scores), dtype=mx.float32)

    actual = predict_logits(
        next_score, np.zeros((1, 1, 1, 1), dtype=np.float32),
        patch_size=(1, 1, 1), num_classes=1, mirroring_axes=axes,
    )
    assert actual.item() == first + spacing * (views - 1) / 2


@pytest.mark.metal
@settings(max_examples=16, deadline=None, derandomize=True)
@given(
    accumulation=st.sampled_from(("float32", "nnunet-fp16")),
    shape=st.tuples(st.integers(1, 4), st.integers(2, 8), st.integers(2, 9)),
    axes=st.sampled_from(((), (0,), (1,), (0, 1))),
    folds=st.integers(1, 2),
)
@example(accumulation="nnunet-fp16", shape=(4, 7, 9), axes=(0, 1), folds=2)
def test_2d_volume_logits_match_ordered_slice_stack(
    accumulation: str, shape: tuple[int, int, int], axes: tuple[int, ...], folds: int,
) -> None:
    """Keep slice placement and fold/half rounding equal to separate slice outputs."""
    from nnunet_mlx.prediction.inference import average_fold_logits

    data = real_image_input(shape, 1)
    models = tuple(PointwiseModel(scale) for scale in (1.0, 0.7)[:folds])
    expected = None
    for model in models:
        current = np.stack([
            predict_logits(
                model, data[:, index], patch_size=(4, 5), num_classes=2,
                mirroring_axes=axes, accumulation=accumulation,
            ) for index in range(shape[0])
        ], axis=1)
        if accumulation == "nnunet-fp16":
            current = current.astype(np.float16)
        if expected is None:
            expected = current
        else:
            expected += current
    assert expected is not None
    expected /= np.float32(folds)
    actual = average_fold_logits(
        models, data, patch_size=(4, 5), num_outputs=2,
        mirroring_axes=axes, accumulation=accumulation,
    )
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.metal
@settings(max_examples=10, deadline=None, derandomize=True)
@given(
    shape=st.tuples(st.integers(4, 5), st.integers(61, 65), st.integers(61, 67)),
    axes=st.sampled_from(((), (0, 1))),
    accumulation=st.sampled_from(("float32", "nnunet-fp16")),
)
@example(shape=(4, 64, 64), axes=(), accumulation="float32")
@example(shape=(5, 63, 63), axes=(), accumulation="nnunet-fp16")
def test_native_2d_stack_preserves_independent_slice_bits(
    shape: tuple[int, int, int], axes: tuple[int, ...], accumulation: str,
) -> None:
    """Protect slice logits when batching would cross MLX's 2-D convolution thresholds."""
    from nnunet_mlx.model.network import PlainConvUNet
    from nnunet_mlx.prediction.inference import average_fold_logits

    mx, _ = import_mlx()
    mx.random.seed(812)
    model = PlainConvUNet(PlainConvUNetSpec(
        input_channels=1, num_classes=3, features=(8, 128),
        kernel_sizes=((3, 3), (3, 3)), strides=((1, 1), (2, 2)),
        encoder_convs=(1, 2), decoder_convs=(1,),
    ))
    model.eval()
    slices, height, width = shape
    image = real_image_input((height + slices - 1, width), 1)
    data = np.stack([image[:, index : index + height] for index in range(slices)], axis=1)
    patch_size = (64, 64)
    expected = np.stack([
        predict_logits(
            model, plane, patch_size=patch_size, num_classes=3,
            mirroring_axes=axes, accumulation=accumulation,
        ) for plane in np.moveaxis(data, 1, 0)
    ], axis=1)
    actual = average_fold_logits(
        [model], data, patch_size=patch_size, num_outputs=3,
        mirroring_axes=axes, accumulation=accumulation,
    )
    np.testing.assert_array_equal(
        actual.astype(np.float32).view(np.uint32), expected.view(np.uint32),
    )


@pytest.mark.metal
@settings(max_examples=10, deadline=None, derandomize=True)
@given(
    patch=st.tuples(st.integers(3, 6), st.integers(5, 12), st.integers(13, 23)),
    stride=st.sampled_from((512, 1024, 2048)),
)
def test_fp16_window_releases_previous_tile_storage(
    patch: tuple[int, int, int], stride: int,
) -> None:
    """After the weighted update, the next forward can reuse the prior tile's storage."""
    mx, _ = import_mlx()
    active: list[int] = []
    shape = (1, patch[0] + 1, *patch[1:])
    backing_elements = prod(patch) * 2 * stride

    def model(tile: array) -> array:
        mx.synchronize()
        active.append(mx.get_active_memory())
        storage = mx.arange(backing_elements, dtype=mx.float32) / backing_elements
        return mx.reshape(storage, (*tile.shape[:-1], 2, stride))[..., 0]

    predict_logits(
        model, np.zeros(shape, dtype=np.float32), patch_size=patch, num_classes=2,
        accumulation="nnunet-fp16", step_fraction=1,
    )
    before_first, before_second = active
    assert before_second - before_first < backing_elements * np.dtype(np.float32).itemsize // 2


@pytest.mark.oracle
@settings(max_examples=24, deadline=None, derandomize=True)
@given(st.lists(st.integers(1, 64), min_size=2, max_size=3).map(tuple))
@example((31, 38))
@example((112, 112, 128))
@example((128, 128, 128))
def test_fp16_gaussian_matches_pinned_upstream(patch: tuple[int, ...]) -> None:
    """Compare the FP16 Gaussian importance map with the pinned source."""
    torch = pytest.importorskip("torch")
    sliding_window = pytest.importorskip("nnunetv2.inference.sliding_window_prediction")

    actual = nnunet_fp16_gaussian(patch)
    expected = sliding_window.compute_gaussian(
        patch, value_scaling_factor=10, device=torch.device("cpu")
    ).numpy()
    assert actual.dtype == np.float16
    assert np.array_equal(actual, expected)
    assert actual.min() > 0


@pytest.mark.metal
@settings(max_examples=16, deadline=None, derandomize=True)
@given(
    shape=st.tuples(*(st.integers(2, 9) for _ in range(3))),
    patch=st.tuples(*(st.integers(3, 8) for _ in range(3))),
    folds=st.integers(1, 3),
    accumulation=st.sampled_from(("float32", "nnunet-fp16")),
)
@example(shape=(2, 7, 5), patch=(5, 4, 8), folds=3, accumulation="nnunet-fp16")
def test_device_fold_destination_matches_padding_then_cropping(
    shape: tuple[int, int, int], patch: tuple[int, int, int], folds: int, accumulation: str,
) -> None:
    """Place overlapping logits on the original grid even when padding is asymmetric."""
    from nnunet_mlx.prediction.inference import average_fold_device_logits

    data = np.linspace(-2, 3, num=int(np.prod(shape)), dtype=np.float32).reshape(1, *shape)
    padding = tuple(max(0, tile - size) for size, tile in zip(shape, patch, strict=True))
    before = tuple(total // 2 for total in padding)
    pad_width = tuple((left, total - left) for left, total in zip(before, padding, strict=True))
    padded = np.pad(data, ((0, 0), *pad_width))
    crop = tuple(slice(b, b + size) for b, size in zip(before, shape, strict=True))
    models = tuple(PointwiseModel(scale) for scale in (1.0, 0.7, -0.4)[:folds])
    full = average_fold_device_logits(
        models, padded, patch_size=patch, num_outputs=2, accumulation=accumulation,
    )
    actual = average_fold_device_logits(
        models, data, patch_size=patch, num_outputs=2, accumulation=accumulation,
    )
    np.testing.assert_array_equal(host_array(actual), host_array(full)[crop], strict=True)


@pytest.fixture(scope="module")
def ct_window() -> np.ndarray[tuple[int, ...], np.dtype[np.float32]]:
    """Load one CT crop for varied sliding-window schedules."""
    return real_image_input((8, 9, 11), 1)


@pytest.mark.oracle
@settings(max_examples=12, deadline=None, derandomize=True)
@given(
    shape=st.tuples(st.integers(3, 8), st.integers(4, 9), st.integers(5, 11)),
    step=st.sampled_from((0.18, 0.5, 1.0)),
)
@example(shape=(7, 9, 11), step=0.5)
@example(shape=(6, 6, 7), step=0.18)
def test_fp16_multitile_accumulation_matches_pinned_upstream(
    ct_window: np.ndarray[tuple[int, ...], np.dtype[np.float32]],
    shape: tuple[int, int, int], step: float,
) -> None:
    """Match padded, overlapping and repeated starts in upstream tile order."""
    torch = pytest.importorskip("torch")
    prediction = pytest.importorskip("nnunetv2.inference.predict_from_raw_data")
    labels = pytest.importorskip("nnunetv2.utilities.label_handling.label_handling")
    plans = pytest.importorskip("nnunetv2.utilities.plans_handling.plans_handler")

    class TorchPointwise(torch.nn.Module):
        def forward(self, values: array) -> array:
            """Return source pointwise logits for the FP16 tile comparison."""
            return torch.cat((values, -values), dim=1)

    values = ct_window[:, :shape[0], :shape[1], :shape[2]].copy()
    predictor = prediction.nnUNetPredictor(
        tile_step_size=step, device=torch.device("cpu"), perform_everything_on_device=False,
        use_mirroring=False, allow_tqdm=False,
    )
    predictor.network = TorchPointwise()
    predictor.configuration_manager = plans.ConfigurationManager(
        {"patch_size": [4, 5, 6], "architecture": {}}
    )
    predictor.label_manager = labels.LabelManager({"background": 0, "foreground": 1}, None)
    returned = predictor.predict_sliding_window_return_logits(torch.tensor(values))
    assert isinstance(returned, torch.Tensor)
    expected = returned.numpy()
    actual = predict_logits(
        PointwiseModel(), values, patch_size=(4, 5, 6), num_classes=2,
        accumulation="nnunet-fp16", step_fraction=step,
    )
    assert actual.dtype == np.float32
    assert np.array_equal(actual, expected.astype(np.float32))


@pytest.mark.parametrize(
    ("spec", "shape"), [("tiny_spec", (9, 11, 13)), ("tiny_residual_spec", (9, 11, 13))],
)
def test_compiled_model_preserves_multitile_logits(
    request: pytest.FixtureRequest, spec: str, shape: tuple[int, int, int],
) -> None:
    """Preserve logits exactly under compilation for qualified plain and residual models."""
    mx, _ = import_mlx()
    mx.random.seed(43)
    from nnunet_mlx.model.network import PlainConvUNet, ResidualEncoderUNet

    topology = cast(PlainConvUNetSpec | ResidualEncoderUNetSpec, request.getfixturevalue(spec))
    model = (
        PlainConvUNet(topology)
        if isinstance(topology, PlainConvUNetSpec)
        else ResidualEncoderUNet(topology)
    )
    # Match loaded inference models, including residual stage evaluation boundaries.
    model.eval()
    values = real_image_input(shape, 1)
    reference, compiled = (
        predict_logits(
            candidate, values, patch_size=(8, 8, 8), num_classes=3, mirroring_axes=(0, 1, 2),
        )
        for candidate in (model, compile_inference_model(model))
    )
    assert np.array_equal(compiled, reference)


@pytest.mark.metal
@pytest.mark.parametrize(
    ("accumulation", "value", "fold_count"),
    [("nnunet-fp16", 6400.0, 11), ("float32", float(np.finfo(np.float32).max) * 0.6, 2)],
)
@pytest.mark.parametrize("overflow_policy", ["warn", "raise"])
def test_host_fold_overflow_raises_contract_error_with_caller_numpy_policy(
    accumulation: str, value: float, fold_count: int, overflow_policy: Literal["warn", "raise"],
) -> None:
    """Reject a nonfinite ordered sum without leaking NumPy overflow diagnostics."""
    import warnings

    from nnunet_mlx.errors import ContractError
    from nnunet_mlx.prediction.inference import average_fold_logits

    data = np.ones((1, 8, 8, 8), dtype=np.float32)
    caller_policy = np.geterr()
    with np.errstate(over=overflow_policy), warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        scoped_policy = np.geterr()
        with pytest.raises(ContractError, match="fold averaging produced non-finite logits"):
            average_fold_logits(
                (PointwiseModel(value),) * fold_count, data,
                patch_size=(8, 8, 8), num_outputs=2, accumulation=accumulation,
            )
        assert np.geterr() == scoped_policy
    assert np.geterr() == caller_policy


@pytest.mark.metal
@pytest.mark.parametrize("subnormal", [False, True])
def test_host_fold_mean_keeps_finite_half_results_under_strict_numpy_policy(
    subnormal: bool,
) -> None:
    """Retain finite near-limit sums and half means that validly round to zero."""
    from nnunet_mlx.prediction.inference import average_fold_device_logits, average_fold_logits

    data = np.ones((1, 8, 8, 8), dtype=np.float32)
    models = (
        (PointwiseModel(2.0**-24), PointwiseModel(0.0)) if subnormal
        else (PointwiseModel(6400.0),) * 10
    )
    device = average_fold_device_logits(
        models, data, patch_size=(8, 8, 8), num_outputs=2, accumulation="nnunet-fp16",
    )
    expected = np.moveaxis(host_array(device), -1, 0)
    caller_policy = np.geterr()
    with np.errstate(over="raise", under="raise"):
        scoped_policy = np.geterr()
        actual = average_fold_logits(
            models, data, patch_size=(8, 8, 8), num_outputs=2, accumulation="nnunet-fp16",
        )
        assert np.geterr() == scoped_policy
    assert np.geterr() == caller_policy
    assert actual.dtype == np.float16
    assert actual[0, 4, 4, 4] == (0 if subnormal else 6400)
    np.testing.assert_array_equal(actual.view(np.uint16), expected.view(np.uint16))


@pytest.mark.metal
@pytest.mark.parametrize("shape", [(9, 3, 5), (2, 5, 5)])
@pytest.mark.parametrize("accumulation", ["float32", "nnunet-fp16"])
def test_chunked_wrapped_ring_finalizers_match_single_chunk_bitwise(
    monkeypatch: pytest.MonkeyPatch,
    shape: tuple[int, int, int],
    accumulation: str,
) -> None:
    """Chunking wrapped ring spans preserves bits across host, device and label paths."""
    import numpy.typing as npt

    from nnunet_mlx.prediction import sliding_window as sw
    from nnunet_mlx.prediction.inference import average_fold_device_logits

    data = real_image_input(shape, 1)
    patch = (4, 5, 5)
    models = (PointwiseModel(1.0), PointwiseModel(-0.6))

    def run_all() -> tuple[
        sw.LogitArray,
        npt.NDArray[np.generic],
        npt.NDArray[np.uint16],
        npt.NDArray[np.uint16],
    ]:
        host = sw.predict_host_logits(
            models[0], data, patch_size=patch, num_classes=2,
            step_fraction=0.5, accumulation=accumulation,
        )
        device = host_array(
            average_fold_device_logits(
                models, data, patch_size=patch, num_outputs=2,
                step_fraction=0.5, accumulation=accumulation,
            ),
            copy=True,
        )
        labels = sw.predict_labels(
            models[0], data, patch_size=patch, num_classes=2,
            step_fraction=0.5, accumulation=accumulation,
        )
        streamed = np.empty_like(labels)
        cursor = 0

        def consume(offset: int, slab: npt.NDArray[np.uint16]) -> None:
            nonlocal cursor
            assert offset == cursor
            cursor += slab.shape[0]
            streamed[offset:cursor] = slab

        sw.visit_validation_label_slabs(
            models[0], data, patch_size=patch, num_classes=2, consume=consume,
        )
        assert cursor == data.shape[1]
        return host, device, labels, streamed

    monkeypatch.setattr(sw, "_FINALIZE_SLAB_BUDGET_BYTES", 1 << 62)
    single_host, single_device, single_labels, single_streamed = run_all()
    monkeypatch.setattr(sw, "_FINALIZE_SLAB_BUDGET_BYTES", 1)
    chunk_host, chunk_device, chunk_labels, chunk_streamed = run_all()

    view_type = np.uint16 if accumulation == "nnunet-fp16" else np.uint32
    np.testing.assert_array_equal(
        chunk_host.view(view_type), single_host.view(view_type), strict=True,
    )
    np.testing.assert_array_equal(
        chunk_device.view(view_type), single_device.view(view_type), strict=True,
    )
    np.testing.assert_array_equal(chunk_labels, single_labels, strict=True)
    np.testing.assert_array_equal(chunk_streamed, single_streamed, strict=True)
