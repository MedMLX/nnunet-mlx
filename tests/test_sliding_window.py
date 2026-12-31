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
from nnunet_mlx.prediction.sliding_window import nnunet_fp16_gaussian, predict_host_logits
from nnunet_mlx.runtime import compile_inference_model, import_mlx


class PointwiseModel:
    def __init__(self, scale: float = 1.0) -> None:
        self.scale = scale

    def __call__(self, values: array) -> array:
        """Return deterministic pointwise logits for tile tests."""
        mx, _ = import_mlx()
        return mx.concatenate((values * self.scale, -values * self.scale), axis=-1)


@pytest.mark.metal
@pytest.mark.parametrize("patch", [(4, 4, 4), (4, 4)])
@pytest.mark.parametrize("accumulation", ["float32", "nnunet-fp16"])
def test_cascade_tiles_match_dense_channels(patch: tuple[int, ...], accumulation: str) -> None:
    """Exercise overlapping windows, odd padding, label order, and 2-D slice dispatch."""
    from nnunet_mlx.data.preprocessing import labelmap_to_one_hot
    from nnunet_mlx.prediction.inference import average_fold_logits
    from nnunet_mlx.prediction.sliding_window import CascadeInput, HostArray

    rng = np.random.default_rng(340)
    images = rng.normal(size=(2, 5, 7, 3)).astype(np.float32)
    labels = rng.choice([-1, 0, 1, 5], size=images.shape[1:]).astype(np.int32)
    classes = (0, 5, 1, 300)
    compact = CascadeInput.prepare(images, labels, classes)
    dense = np.concatenate((images, labelmap_to_one_hot(labels, classes)))
    assert compact.nbytes == images.nbytes + labels.size
    assert compact.shape == dense.shape

    def predict(data: HostArray | CascadeInput) -> HostArray:
        return average_fold_logits(
            [PointwiseModel()], data, patch_size=patch, num_outputs=10,
            mirroring_axes=(0, 1), accumulation=accumulation,
        )

    np.testing.assert_array_equal(predict(compact), predict(dense), strict=True)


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
    actual = predict_host_logits(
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
def test_inverse_mirror_add_keeps_each_fp32_rounding_boundary() -> None:
    """Exercise all flips in a noncanonical order and check cancellation before division."""
    from itertools import combinations

    from nnunet_mlx.kernels.metal_mirror import add_mirrored_view

    mx, _ = import_mlx()
    rng = np.random.default_rng(41)
    shape = (1, 4, 8, 16, 3)
    expected = rng.standard_normal(shape, dtype=np.float32)
    expected[..., 0] = 2**24
    total = mx.array(expected.copy())
    for count in range(1, 4):
        for axes in combinations((2, 0, 1), count):
            data = rng.standard_normal(shape, dtype=np.float32)
            data[..., 0] = -(2**24) if axes == (0,) else 1
            total = add_mirrored_view(total, mx.array(data), axes)
            expected += np.flip(data, axis=tuple(axis + 1 for axis in axes))
            if count == 3:
                expected /= 8
            np.testing.assert_array_equal(
                host_array(total).view(np.uint32), expected.view(np.uint32)
            )


@pytest.mark.metal
def test_inverse_mirror_add_checks_the_metal_buffer_layout() -> None:
    """The kernel indexes both buffers as contiguous three-class FP32 voxels."""
    from nnunet_mlx.errors import ContractError
    from nnunet_mlx.kernels.metal_mirror import add_mirrored_view

    mx, _ = import_mlx()
    scores = mx.zeros((1, 4, 8, 16, 3))
    for other in (scores[..., :2], scores.astype(mx.float16), scores[:, :1]):
        with pytest.raises(ContractError, match="single-tile"):
            add_mirrored_view(scores, other, (0,))
        with pytest.raises(ContractError, match="single-tile"):
            add_mirrored_view(other, scores, (0,))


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
        predict_host_logits(
            model, source, patch_size=(8, 8, 8), num_classes=3, mirroring_axes=(0, 1, 2),
        )
        for source in (data, mx.array(data))
    )
    np.testing.assert_array_equal(from_host.view(np.uint32), from_device.view(np.uint32))


@pytest.mark.metal
@pytest.mark.parametrize("axes", [(), (0, 1)])
@pytest.mark.parametrize("accumulation", ["float32", "nnunet-fp16"])
def test_repeated_constant_tiles_match_separate_forwards(
    tiny_spec: PlainConvUNetSpec, axes: tuple[int, ...], accumulation: str,
) -> None:
    """A second channel distinguishes two pairs of constant tiles and a near match."""
    from nnunet_mlx.model.network import PlainConvUNet

    mx, _ = import_mlx()
    mx.random.seed(764)
    model = PlainConvUNet(replace(tiny_spec, input_channels=2))
    model.eval()
    data = np.ones((2, 8, 8, 40), dtype=np.float32)
    data[1, :, :, 16:] = -3
    data[1, 5, 5, 37] = 8
    from_host, from_device = (
        predict_host_logits(
            model, source, patch_size=(8, 8, 8), num_classes=3, step_fraction=1,
            mirroring_axes=axes, accumulation=accumulation,
        )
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
    scores = iter(range(first, first + 2 * views * spacing, spacing))

    def next_score(tile: array) -> array:
        return mx.full(tile.shape, next(scores), dtype=mx.float32)

    actual = predict_host_logits(
        next_score, np.zeros((1, 1, 1, 2), dtype=np.float32),
        patch_size=(1, 1, 1), num_classes=1, mirroring_axes=axes, step_fraction=1,
    )
    expected = first + spacing * (views - 1) / 2
    np.testing.assert_array_equal(actual.ravel(), [expected, expected + spacing * views])


@pytest.mark.metal
@pytest.mark.parametrize(
    ("accumulation", "axes"),
    [
        ("float32", ()),
        ("nnunet-fp16", (0,)),
        ("float32", (1,)),
        ("nnunet-fp16", (0, 1)),
    ],
)
@settings(max_examples=6, deadline=None, derandomize=True)
@given(
    shape=st.tuples(st.integers(1, 4), st.integers(2, 8), st.integers(2, 9)),
    folds=st.integers(1, 2),
)
@example(shape=(4, 7, 9), folds=2)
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
            predict_host_logits(
                model, data[:, index], patch_size=(4, 5), num_classes=2,
                mirroring_axes=axes, accumulation=accumulation,
            ) for index in range(shape[0])
        ], axis=1)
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
@pytest.mark.parametrize(
    ("axes", "accumulation"),
    [
        ((), "float32"),
        ((), "nnunet-fp16"),
        ((0, 1), "float32"),
        ((0, 1), "nnunet-fp16"),
    ],
)
@pytest.mark.parametrize("shape", [(4, 64, 64), (5, 63, 63), (4, 61, 67)])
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
        predict_host_logits(
            model, plane, patch_size=patch_size, num_classes=3,
            mirroring_axes=axes, accumulation=accumulation,
        ) for plane in np.moveaxis(data, 1, 0)
    ], axis=1)
    actual = average_fold_logits(
        [model], data, patch_size=patch_size, num_outputs=3,
        mirroring_axes=axes, accumulation=accumulation,
    )
    np.testing.assert_array_equal(
        actual.view(np.uint8), expected.view(np.uint8), strict=True,
    )


@pytest.mark.metal
@pytest.mark.parametrize(("slices", "accumulation"), [(4, "nnunet-fp16"), (5, "float32")])
def test_cardiac_stack_matches_independent_unfused_slices(slices: int, accumulation: str) -> None:
    """Protect the 32x32 Winograd boundary, asymmetric crop and both partial groups."""
    from nnunet_mlx.model.network import PlainConvUNet
    from nnunet_mlx.prediction.inference import average_fold_logits

    mx, _ = import_mlx()
    mx.random.seed(342)
    model = PlainConvUNet(PlainConvUNetSpec(
        input_channels=2, num_classes=19, features=(32, 64, 128, 256, 512, 512, 512),
        kernel_sizes=((3, 3),) * 7, strides=((1, 1),) + ((2, 2),) * 6,
        encoder_convs=(2,) * 7, decoder_convs=(2,) * 6,
    ))
    data = np.random.default_rng(342).standard_normal((2, slices, 127, 199), dtype=np.float32)
    model.eval()
    expected = np.stack([
        predict_host_logits(
            model, plane, patch_size=(256, 256), num_classes=19, accumulation=accumulation,
        ) for plane in np.moveaxis(data, 1, 0)
    ], axis=1)
    actual = average_fold_logits(
        [model], data, patch_size=(256, 256), num_outputs=19, accumulation=accumulation,
    )
    np.testing.assert_array_equal(
        actual.view(np.uint8), expected.view(np.uint8), strict=True,
    )


@pytest.mark.metal
@settings(max_examples=4, deadline=None, derandomize=True)
@given(patch=st.tuples(st.integers(3, 6), st.integers(5, 12), st.integers(13, 23)))
def test_fp16_window_releases_previous_tile_storage(patch: tuple[int, int, int]) -> None:
    """After the weighted update, the next forward can reuse the prior tile's storage."""
    mx, _ = import_mlx()
    active: list[int] = []
    stride = 1024
    shape = (1, patch[0] + 1, *patch[1:])
    backing_elements = prod(patch) * 2 * stride

    def model(tile: array) -> array:
        mx.synchronize()
        active.append(mx.get_active_memory())
        storage = mx.arange(backing_elements, dtype=mx.float32) / backing_elements
        return mx.reshape(storage, (*tile.shape[:-1], 2, stride))[..., 0]

    predict_host_logits(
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
@pytest.mark.parametrize("accumulation", ("float32", "nnunet-fp16"))
@settings(max_examples=8, deadline=None, derandomize=True)
@given(
    shape=st.tuples(*(st.integers(2, 9) for _ in range(3))),
    patch=st.tuples(*(st.integers(3, 8) for _ in range(3))),
    folds=st.integers(1, 3),
)
@example(shape=(2, 7, 5), patch=(5, 4, 8), folds=3)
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
@pytest.mark.metal
@pytest.mark.parametrize("step", (0.18, 0.5, 1.0))
@settings(max_examples=4, deadline=None, derandomize=True)
@given(shape=st.tuples(st.integers(3, 8), st.integers(4, 9), st.integers(5, 11)))
@example(shape=(7, 9, 11))
@example(shape=(6, 6, 7))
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
    actual = predict_host_logits(
        PointwiseModel(), values, patch_size=(4, 5, 6), num_classes=2,
        accumulation="nnunet-fp16", step_fraction=step,
    )
    np.testing.assert_array_equal(actual, expected, strict=True)


@pytest.mark.metal
@pytest.mark.parametrize(
    ("depth", "accumulation", "axes"),
    [(64, "float32", ()), (80, "nnunet-fp16", ()), (64, "float32", (2, 0, 1))],
)
def test_native_in_plane_tile_batch_matches_individual_volumes(
    depth: int, accumulation: str, axes: tuple[int, ...],
) -> None:
    """Retain independent statistics and score order across tile and mirror batches."""
    from nnunet_mlx.model.network import PlainConvUNet
    from nnunet_mlx.prediction.sliding_window import predict_device_logits

    mx, _ = import_mlx()
    mx.random.seed(57)
    spec = PlainConvUNetSpec(
        input_channels=1, num_classes=3, features=(16, 32, 64, 128, 192),
        kernel_sizes=((1, 3, 3),) + ((3, 3, 3),) * 4,
        strides=((1, 1, 1), (2 if depth == 64 else 1, 2, 2)) + ((2, 2, 2),) * 3,
        encoder_convs=(2,) * 5, decoder_convs=(2,) * 4,
    )
    model = PlainConvUNet(spec)
    model.eval()
    planes = depth if axes else depth * 3 - 19
    image = np.random.default_rng(57).standard_normal((1, planes, 96, 96), dtype=np.float32)

    def individual(tile: array) -> array:
        return model(tile)

    expected, actual = (
        predict_device_logits(
            predictor, image, patch_size=(depth, 96, 96), num_classes=3, accumulation=accumulation,
            mirroring_axes=axes,
        )
        for predictor in (individual, model)
    )
    bits = np.uint16 if accumulation == "nnunet-fp16" else np.uint32
    np.testing.assert_array_equal(
        host_array(actual).view(bits), host_array(expected).view(bits),
    )


@pytest.mark.metal
@pytest.mark.parametrize("patch", [(8, 8, 10), (6, 6, 10)])
def test_ordered_head_preserves_half_rounding_across_wrapped_windows(
    tiny_spec: PlainConvUNetSpec, patch: tuple[int, int, int],
) -> None:
    """Cover both channel grids, including a partial final row block and depth wrap."""
    from nnunet_mlx.model.network import PlainConvUNet
    from nnunet_mlx.prediction.arithmetic import apply_inference_arithmetic
    from nnunet_mlx.prediction.sliding_window import predict_device_logits
    from nnunet_mlx.prediction.source import TOTALSEGMENTATOR_CT_SOURCE_PROFILE

    mx, _ = import_mlx()
    mx.random.seed(37)
    model = PlainConvUNet(replace(tiny_spec, features=(32, 64), num_classes=118))
    model.eval()
    apply_inference_arithmetic(
        model, "source-fp32", source_profile=TOTALSEGMENTATOR_CT_SOURCE_PROFILE,
    )
    image = np.random.default_rng(37).standard_normal((1, 11, 10, 12), dtype=np.float32)

    def full_logits(tile: array) -> array:
        return model(tile)

    reference, actual = (
        predict_device_logits(
            predictor, image, patch_size=patch, num_classes=118, accumulation="nnunet-fp16",
        )
        for predictor in (full_logits, model)
    )
    np.testing.assert_array_equal(
        host_array(actual).view(np.uint16), host_array(reference).view(np.uint16),
    )


@pytest.mark.metal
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
        predict_host_logits(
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


@pytest.mark.metal
def test_compiled_plain_unet_keeps_exact_logits_on_multislab_shapes() -> None:
    """Keep uncompiled logits bit for bit where packed layers evaluate between slabs."""
    import gc

    from nnunet_mlx.model.network import PlainConvUNet

    mx, _ = import_mlx()
    gc.collect()
    mx.clear_cache()
    previous_cache_limit = mx.set_cache_limit(0)
    try:
        mx.random.seed(613)
        spec = PlainConvUNetSpec(
            input_channels=1,
            num_classes=2,
            features=(128, 128),
            kernel_sizes=((3, 3, 3), (3, 3, 3)),
            strides=((1, 1, 1), (2, 2, 2)),
            encoder_convs=(2, 2),
            decoder_convs=(2,),
            conv_bias=True,
        )
        model = PlainConvUNet(spec)
        model.eval()
        compiled = compile_inference_model(model)
        values = mx.random.normal((4, 64, 64, 64, 1))
        mx.eval(values)
        compiled_out = compiled(values)
        actual = host_array(compiled_out, copy=True)
        del compiled_out, compiled
        mx.clear_cache()
        expected_out = model(values)
        expected = host_array(expected_out, copy=True)
        del expected_out, values, model
        np.testing.assert_array_equal(actual, expected, strict=True)
    finally:
        mx.set_cache_limit(previous_cache_limit)
        mx.clear_cache()


@pytest.mark.metal
def test_inverse_mirror_add_guards_nonmultiple_grid_and_validates_axes() -> None:
    """Guard thread indices past D*H*W and reject invalid or duplicate flip axes."""
    from nnunet_mlx.errors import ContractError
    from nnunet_mlx.kernels.metal_mirror import add_mirrored_view

    mx, _ = import_mlx()
    rng = np.random.default_rng(719)
    shape = (1, 2, 3, 5, 3)
    previous = rng.standard_normal(shape, dtype=np.float32)
    scores = rng.standard_normal(shape, dtype=np.float32)
    result = add_mirrored_view(mx.array(previous), mx.array(scores), (0, 2))
    expected = previous + np.flip(scores, axis=(1, 3))
    np.testing.assert_array_equal(host_array(result).view(np.uint32), expected.view(np.uint32))

    bad_bool = cast(int, True)
    for bad_axes in ((0, 0), (3,), (-1,), (bad_bool,)):
        with pytest.raises(ContractError, match="mirrored view axes"):
            add_mirrored_view(mx.array(previous), mx.array(scores), bad_axes)


@pytest.mark.metal
def test_normalized_labels_and_gaussian_slab_work_across_dynamic_shapes() -> None:
    """Pass dynamic extents via uint32 buffers and validate Gaussian slab depth bounds."""
    from nnunet_mlx.errors import ContractError
    from nnunet_mlx.kernels.metal_gaussian_slab import gaussian_slab_weights
    from nnunet_mlx.kernels.metal_normalized_labels import INVALID_LABEL, normalized_labels
    from nnunet_mlx.prediction.sliding_window import compute_steps

    mx, _ = import_mlx()
    for shape in ((2, 3, 4), (3, 5, 7)):
        logits = mx.array(
            np.arange(prod(shape) * 4, dtype=np.float32).reshape(*shape, 4),
        )
        weights_host = np.ones((*shape, 1), dtype=np.float32)
        weights_host[0, 0, 0, 0] = 0.0
        labels = normalized_labels(logits, mx.array(weights_host))
        actual = np.asarray(labels, dtype=np.uint16)
        assert actual.shape == shape
        assert actual[0, 0, 0] == INVALID_LABEL
        assert np.all(actual.reshape(-1)[1:] == 3)

    spatial, patch = (5, 6, 7), (3, 4, 5)
    steps = compute_steps(spatial, patch, step_fraction=0.5)
    gather = gaussian_slab_weights(steps, spatial, patch, mx.ones((*patch, 1), dtype=mx.float32))
    assert gather(0, 2).shape == (2, 6, 7, 1)
    assert gather(2, 5).shape == (3, 6, 7, 1)
    with pytest.raises(ContractError, match="depth bounds"):
        gather(3, 3)
    with pytest.raises(ContractError, match="depth bounds"):
        gather(0, 6)
