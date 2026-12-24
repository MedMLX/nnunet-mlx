"""Contracts at native held-out validation, independent of model predictions."""

from __future__ import annotations

from dataclasses import replace
from math import exp
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from nnunet_mlx.data.labels import parse_dataset_label_semantics
from nnunet_mlx.errors import ContractError
from nnunet_mlx.model.topology import PlainConvUNetSpec
from nnunet_mlx.plans import PlansContract
from nnunet_mlx.training.data import PreparedDataset, Split

if TYPE_CHECKING:
    from mlx.core import array


@pytest.mark.metal
@pytest.mark.parametrize(
    ("classes", "seed", "strided", "has_ignore", "shape"),
    [
        (64, None, True, True, (16, 256, 256)),
        (64, 17, False, True, (16, 256, 256)),
        (118, 101, True, True, (16, 256, 256)),
        (118, 503, False, True, (16, 256, 256)),
        (117, None, True, False, (1, 400, 800)),
        (117, None, True, True, (1, 400, 800)),
    ],
)
def test_validation_pools_exclusive_labels_and_excludes_ignore(
    tiny_spec: PlainConvUNetSpec,
    classes: int,
    seed: int | None,
    strided: bool,
    has_ignore: bool,
    shape: tuple[int, int, int],
) -> None:
    """Pool signed and unsigned target counts across held-out cases."""
    from nnunet_reference.oracle.fixtures import raw_inference_fixture

    from nnunet_mlx.model.network import PlainConvUNet
    from nnunet_mlx.training import validation

    labels = {"background": 0, **{f"label_{i}": i for i in range(1, classes)}}
    if has_ignore:
        labels["ignore"] = classes
    dataset: dict[str, object] = {"labels": labels}
    plans = PlansContract.from_payload(raw_inference_fixture()[0], configuration="3d_fullres")
    if seed is not None:
        rng = np.random.default_rng(seed)
        pairs = [
            (
                rng.integers(0, classes + int(has_ignore), size=width),
                rng.integers(0, classes, size=width),
            )
            for width in (128, 257)
        ]
    elif classes == 117:
        # Exercise a small-case (<1 MiB) >=96-class histogram with tail labels past block 0.
        pairs = [
            (
                np.array([3, 9, 1, 96, 117 if has_ignore else 3, 116]),
                np.array([3, 9, 3, 96, 9, 116]),
            ),
            (np.array([0]), np.array([0])),
        ]
    else:
        pairs = [
            (np.array([1, 2, 2, 64, 0, 63]), np.array([1, 0, 2, 63, 3, 1])),
            (np.array([1, 1, 2, 63, 64, 0]), np.array([0, 1, 2, 63, 1, 0])),
        ]

    case_ids = ("left", "right")
    predictions: list[npt.NDArray[np.uint16]] = []
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as monkeypatch:
        folder = Path(directory)
        for number, (name, (truth, guess)) in enumerate(zip(case_ids, pairs, strict=True)):
            case = folder / "cases" / name
            case.mkdir(parents=True)
            dtype = np.uint64 if number == 0 else np.int32
            target = np.zeros(shape, dtype=dtype)
            if shape[0] == 1 and number == 0:
                target[0, 0, : truth.size - 1] = truth[:-1]
                target[-1, -1, -1] = truth[-1]
            else:
                target.flat[: truth.size] = truth
            if strided:
                target = np.asfortranarray(target)
            np.save(case / "image.npy", np.full((*shape, 1), number, dtype=np.float32))
            np.save(case / "labels.npy", target)
            if strided and shape[0] == 1:
                predicted = np.zeros((*shape[:-1], shape[-1] * 2), dtype=np.uint16)[..., ::2]
            else:
                predicted = np.zeros(shape, dtype=np.uint16)
            if shape[0] == 1 and number == 0:
                predicted[0, 0, : guess.size - 1] = guess[:-1]
                predicted[-1, -1, -1] = guess[-1]
            else:
                predicted.flat[: guess.size] = guess
            if strided and shape[0] != 1:
                predicted = predicted[::-1].copy()[::-1]
            predictions.append(predicted)

        def fixed_labels(
            _model: object, values: npt.NDArray[np.float32], **_options: object,
        ) -> npt.NDArray[np.uint16]:
            return predictions[int(values[0, 0, 0, 0])]

        monkeypatch.setattr(validation, "predict_labels", fixed_labels)
        data = PreparedDataset(
            folder=folder, identifier="synthetic", fold=0, split=Split(("train",), case_ids),
            plans=plans, dataset=dataset, semantics=parse_dataset_label_semantics(dataset),
            channels=1,
        )
        model = PlainConvUNet(replace(tiny_spec, num_classes=classes))
        result = validation.validate_cases(model, data)

    expected: list[float | None] = []
    for label in range(1, classes):
        masks = [
            (
                truth == label,
                (guess == label) & (truth != classes if has_ignore else True),
            )
            for truth, guess in pairs
        ]
        intersection = sum(int(np.count_nonzero(a & b)) for a, b in masks)
        total = sum(int(np.count_nonzero(a)) + int(np.count_nonzero(b)) for a, b in masks)
        expected.append(2 * intersection / total if total else None)
    assert result.per_output == tuple(expected)
    measured = [score for score in expected if score is not None]
    assert result.dice == (fmean(measured) if measured else None)


@pytest.mark.metal
@settings(max_examples=16, deadline=None, derandomize=True)
@given(code=st.integers(0x33BFF000, 0x33C01000))
@example(code=0x33000000)
@example(code=0x33C00000)
@example(code=0x33C00001)
def test_region_validation_preserves_strict_sigmoid_tie(
    tiny_spec: PlainConvUNetSpec, code: int,
) -> None:
    """A small positive logit can round to probability 0.5 and remain inactive."""
    from mlx import core as mx
    from nnunet_reference.oracle.fixtures import raw_inference_fixture

    from nnunet_mlx.model.network import PlainConvUNet
    from nnunet_mlx.training.validation import validate_cases

    value = np.uint32(code).view(np.float32)
    exponent = np.float32(exp(-float(value)))
    probability = np.float32(1) / (np.float32(1) + exponent)
    expected = float(probability > np.float32(0.5))
    dataset: dict[str, object] = {
        "labels": {"background": 0, "organ": [1, 2], "lesion": 2},
        "regions_class_order": [1, 2],
    }
    plans = PlansContract.from_payload(raw_inference_fixture()[0], configuration="3d_fullres")
    plans = replace(plans, configuration=replace(plans.configuration, patch_size=(1, 1, 1)))

    class FixedRegionLogits(PlainConvUNet):
        def __call__(self, values: array) -> array:
            """Use the exact fixture score for the first region."""
            return mx.concatenate([values, -mx.ones_like(values)], axis=-1)

    with TemporaryDirectory() as directory:
        folder = Path(directory)
        path = folder / "cases" / "region"
        path.mkdir(parents=True)
        np.save(path / "image.npy", np.full((1, 1, 1, 1), value, dtype=np.float32))
        np.save(path / "labels.npy", np.ones((1, 1, 1), dtype=np.uint8))
        data = PreparedDataset(
            folder=folder, identifier="synthetic", fold=0, split=Split(("train",), ("region",)),
            plans=plans, dataset=dataset, semantics=parse_dataset_label_semantics(dataset),
            channels=1,
        )
        result = validate_cases(FixedRegionLogits(replace(tiny_spec, num_classes=2)), data)
    assert result.per_output == (expected, None)
    assert result.dice == expected


@pytest.mark.metal
def test_validation_accepts_highest_declared_label_and_checks_cropped_logits(
    tmp_path: Path, tiny_model_plans: dict[str, object], tiny_spec: PlainConvUNetSpec,
) -> None:
    """Score the uint16 endpoint as a class, but reject real invalid logits."""
    from mlx import core as mx

    from nnunet_mlx.model.network import PlainConvUNet
    from nnunet_mlx.training.validation import validate_cases

    classes = 65_536
    names = {"background": 0, **{f"label_{i}": i for i in range(1, classes)}}
    dataset: dict[str, object] = {"labels": names}
    plans = PlansContract.from_payload(tiny_model_plans, configuration="3d_fullres")
    plans = replace(plans, configuration=replace(plans.configuration, patch_size=(2, 2, 4)))

    data = PreparedDataset(
        folder=tmp_path, identifier="synthetic", fold=0,
        split=Split(("unused-train",), ("validation",)),
        plans=plans, dataset=dataset,
        semantics=parse_dataset_label_semantics(dataset), channels=1,
    )
    path = tmp_path / "cases" / "validation"
    path.mkdir(parents=True)
    image = np.array([1, 2, 1, 2, 3, 2], dtype=np.float32).reshape(1, 2, 3, 1)
    targets = np.array([1, classes - 1, 1, 0, 0, classes - 1], dtype=np.uint16)
    np.save(path / "image.npy", image, allow_pickle=False)
    np.save(path / "labels.npy", targets.reshape(1, 2, 3), allow_pickle=False)

    class FixedLogits(PlainConvUNet):
        def __call__(self, values: array) -> array:
            # Input 0 only occurs in minimum-patch padding. Padding-only NaN
            # must be dropped before the whole-case finiteness gate.
            winner = mx.where(values == 2, classes - 1, mx.where(values == 1, 1, 0))
            logits = (winner == mx.arange(classes)).astype(mx.float32)
            return mx.where((values == 0) | (values == 4), float("nan"), logits)

    model = FixedLogits(replace(tiny_spec, num_classes=classes))
    result = validate_cases(model, data)
    assert result.per_output == (1.0, *(None,) * (classes - 3), 4 / 5)
    assert result.dice == fmean((1.0, 4 / 5))

    image[0, 0, 0, 0] = 4
    np.save(path / "image.npy", image, allow_pickle=False)
    with pytest.raises(ContractError, match="non-finite logits"):
        validate_cases(model, data)
