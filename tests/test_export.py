"""Restoration of logits to the original grid compared with the pinned upstream export."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, cast
from zipfile import ZipFile

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from nnunet_mlx.data.labels import parse_dataset_label_semantics
from nnunet_mlx.plans import PlansContract
from nnunet_mlx.prediction.export import restore_prediction

if TYPE_CHECKING:
    from mlx.core import array
    from torch import Tensor

FOLD_SCALES = (1.0, 0.7)


@pytest.mark.oracle
def test_five_class_restoration_matches_source_resampling_crop_and_axes(
    tiny_model_plans: dict[str, object],
) -> None:
    """Compare five-class restoration with source resampling and geometry."""
    from functools import partial
    from types import SimpleNamespace

    export = pytest.importorskip("nnunetv2.inference.export_prediction")
    source_resampling = pytest.importorskip("nnunetv2.preprocessing.resampling.default_resampling")
    labels = pytest.importorskip("nnunetv2.utilities.label_handling.label_handling")
    configurations = cast(dict[str, object], tiny_model_plans["configurations"])
    assert isinstance(configurations, dict)
    base = configurations["base"]
    assert isinstance(base, dict)
    base["spacing"] = [2.0, 1.0, 1.5]
    base["resampling_fn_probabilities_kwargs"] = {
        "is_seg": False,
        "order": 1,
        "order_z": 0,
        "force_separate_z": False,
    }
    dataset = {"labels": {"background": 0, "a": 1, "b": 2, "c": 3, "d": 4}}
    properties = {
        "spacing": [1.0, 1.5, 1.0],
        "shape_after_cropping_and_before_resampling": [8, 6, 10],
        "shape_before_cropping": [12, 10, 14],
        "bbox_used_for_cropping": [[2, 10], [1, 7], [3, 13]],
    }
    logits = np.random.default_rng(1729).normal(size=(5, 4, 6, 10)).astype(np.float32)
    expected = export.convert_predicted_logits_to_segmentation_with_correct_shape(
        logits.copy(),
        SimpleNamespace(transpose_forward=[2, 0, 1], transpose_backward=[1, 2, 0]),
        SimpleNamespace(
            spacing=[2.0, 1.0, 1.5],
            resampling_fn_probabilities=partial(
                source_resampling.resample_data_or_seg_to_shape,
                is_seg=False,
                order=1,
                order_z=0,
                force_separate_z=False,
            ),
        ),
        labels.LabelManager(dataset["labels"], regions_class_order=None),
        properties,
        num_threads_torch=1,
    )
    actual = restore_prediction(
        logits,
        properties,
        PlansContract.from_payload(tiny_model_plans, configuration="3d_fullres"),
        parse_dataset_label_semantics(dataset),
        return_probabilities=False,
    ).segmentation
    assert actual.shape == (10, 14, 12)
    np.testing.assert_array_equal(actual, expected)
    assert set(np.unique(actual)) == {0, 1, 2, 3, 4}


class _ScaledModel:
    def __init__(self, scale: float) -> None:
        """Bind the fold's float32 scale."""
        self.scale = scale

    def __call__(self, values: array) -> array:
        """Return the scaled tile, so the logits are the preprocessed channels."""
        return values * self.scale


@pytest.mark.metal
@pytest.mark.parametrize("accumulation", ["float32", "nnunet-fp16"])
@pytest.mark.parametrize("target", [(9, 7, 8), (14, 5, 11), (3, 8, 7)])
def test_file_backed_fold_labels_preserve_grid_and_ties(
    tiny_model_plans: dict[str, object], monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    accumulation: str, target: tuple[int, int, int],
) -> None:
    """Compare cropped, transposed labels across slab boundaries with in-memory restoration."""
    import tempfile

    import mlx.core as mx

    from nnunet_mlx.prediction import export
    from nnunet_mlx.prediction.inference import ArrayPredictor

    plans = PlansContract.from_payload(tiny_model_plans, configuration="3d_fullres")
    semantics = parse_dataset_label_semantics({"labels": {"background": 0, "a": 1, "b": 2}})
    data = np.random.default_rng(312).normal(size=(3, 9, 7, 8)).astype(np.float32)
    data[2, 3:6] = data[1, 3:6]
    properties = {
        "spacing": [1.0, 1.0, 1.0],
        "shape_before_cropping": tuple(n + 3 for n in target),
        "shape_after_cropping_and_before_resampling": target,
        "bbox_used_for_cropping": [[1, n + 1] for n in target],
    }
    runner = ArrayPredictor(
        tuple(_ScaledModel(scale) for scale in (1.0, -0.9, 0.01)), patch_size=(4, 5, 6),
        num_outputs=3, accumulation=accumulation, mirroring_axes=(1,),
    )
    expected = export.restore_device_segmentation(
        runner.predict_device_logits_from_preprocessed_data(data), properties, plans, semantics,
    )
    assert expected is not None
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(mx, "get_memory_limit", lambda: 1)
    monkeypatch.setattr(export, "_ENSEMBLE_SLAB_BYTES", 1)
    actual, _ = export.infer_prediction(
        runner, data, properties, plans, semantics, host_logits=False,
    )
    assert isinstance(actual, export.RestoredPrediction)
    np.testing.assert_array_equal(actual.segmentation, expected.segmentation, strict=True)
    assert not list(tmp_path.iterdir())


@pytest.mark.oracle
@pytest.mark.metal
@pytest.mark.parametrize("save_probabilities", [False, True])
@pytest.mark.parametrize(
    ("spacing", "threshold"),
    [((1.5, 0.8, 0.7), 3.0), ((4.0, 0.8, 0.7), 3.0),
     ((4.0, 0.8, 0.7), 10.0), ((1.5, 0.8, 0.7), 1.5)],
    ids=["joint", "separate-z", "threshold-joint", "threshold-separate-z"],
)
def test_fp16_prediction_restores_like_the_pinned_predictor(
    spacing: tuple[float, float, float], threshold: float, save_probabilities: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Average two folds in float16 and restore upstream's labels on host and Metal.

    Upstream's predictor returns half logits and its spline resampling rounds the
    interpolated values back to float16, so near-equal logits tie and the first
    class wins. Small logits make such ties frequent.
    """
    torch = pytest.importorskip("torch")
    prediction = pytest.importorskip("nnunetv2.inference.predict_from_raw_data")
    export = pytest.importorskip("nnunetv2.inference.export_prediction")
    plans_handler = pytest.importorskip("nnunetv2.utilities.plans_handling.plans_handler")
    from nnunet_reference.oracle.fixtures import raw_inference_fixture

    from nnunet_mlx.prediction.export import restore_device_segmentation
    from nnunet_mlx.prediction.inference import (
        average_fold_device_logits,
        average_fold_logits,
        device_logits_to_host,
    )

    plans, dataset = raw_inference_fixture()
    configurations = cast(dict[str, dict[str, object]], plans["configurations"])
    probability_options = cast(
        dict[str, object], configurations["base"]["resampling_fn_probabilities_kwargs"],
    )
    probability_options["separate_z_anisotropy_threshold"] = threshold
    dataset["labels"] = {"background": 0, "a": 1, "b": 2}
    properties: dict[str, object] = {
        "spacing": spacing,
        "shape_before_cropping": (30, 34, 38),
        "bbox_used_for_cropping": [[2, 26], [3, 31], [4, 36]],
        "shape_after_cropping_and_before_resampling": (24, 28, 32),
    }
    # The fixture plans transpose by (2, 0, 1) and use 1 mm spacing.
    preprocessed_shape = tuple(
        round(size * spacing[axis])
        for size, axis in zip((24, 28, 32), (2, 0, 1), strict=True)
    )
    from nnunet_reference.oracle.network import real_image_input

    values = real_image_input(preprocessed_shape, 3)

    manager = plans_handler.PlansManager(plans)
    configuration = manager.get_configuration("3d_fullres")
    labels = manager.get_label_manager(dataset)
    predictor = prediction.nnUNetPredictor(
        device=torch.device("cpu"), perform_everything_on_device=False,
        use_mirroring=False, allow_tqdm=False,
    )
    class TorchScaled(torch.nn.Module):
        def forward(self, values: Tensor) -> Tensor:
            """Return the tile scaled by the fold's only parameter."""
            return values * self.scale

    network = TorchScaled()
    network.scale = torch.nn.Parameter(torch.ones(()))
    predictor.network = network
    predictor.list_of_parameters = [
        {"scale": torch.tensor(scale)} for scale in FOLD_SCALES
    ]
    predictor.configuration_manager = configuration
    predictor.label_manager = labels
    upstream_logits = predictor.predict_logits_from_preprocessed_data(torch.from_numpy(values))
    assert upstream_logits.dtype == torch.float16
    expected = export.convert_predicted_logits_to_segmentation_with_correct_shape(
        upstream_logits, manager, configuration, labels, dict(properties),
        return_probabilities=save_probabilities, num_threads_torch=1,
    )

    candidate_plans = PlansContract.from_payload(plans, configuration="3d_fullres")
    semantics = parse_dataset_label_semantics(dataset)
    models = tuple(_ScaledModel(scale) for scale in FOLD_SCALES)
    host = restore_prediction(
        average_fold_logits(
            models, values, patch_size=(8, 8, 8), num_outputs=3, accumulation="nnunet-fp16",
        ),
        properties, candidate_plans, semantics, return_probabilities=save_probabilities,
    )
    if save_probabilities:
        expected_segmentation, expected_probabilities = expected
        assert host.probabilities is not None
        np.testing.assert_allclose(host.probabilities, expected_probabilities, rtol=0, atol=1e-6)
    else:
        expected_segmentation = expected
        # Mirror the pipeline: fused restoration on Metal, host restoration if it declines.
        device_logits = average_fold_device_logits(
            models, values, patch_size=(8, 8, 8), num_outputs=3, accumulation="nnunet-fp16",
        )
        device = restore_device_segmentation(
            device_logits, properties, candidate_plans, semantics
        ) or restore_prediction(
            device_logits_to_host(device_logits), properties, candidate_plans, semantics,
            return_probabilities=False,
        )
        np.testing.assert_array_equal(device.segmentation, expected_segmentation)
        if max(spacing) / min(spacing) <= threshold:
            import mlx.core as mx

            from nnunet_mlx.prediction import export as prediction_export
            from nnunet_mlx.prediction.inference import ArrayPredictor

            monkeypatch.setattr(mx, "get_memory_limit", lambda: 1)
            monkeypatch.setattr(prediction_export, "_ENSEMBLE_SLAB_BYTES", 1)
            runner = ArrayPredictor(
                models, patch_size=(8, 8, 8), num_outputs=3, accumulation="nnunet-fp16",
            )
            mapped, _ = prediction_export.infer_prediction(
                runner, values, properties, candidate_plans, semantics, host_logits=False,
            )
            assert isinstance(mapped, prediction_export.RestoredPrediction)
            np.testing.assert_array_equal(mapped.segmentation, expected_segmentation)
    np.testing.assert_array_equal(host.segmentation, expected_segmentation)


@pytest.mark.metal
def test_mapped_ensemble_falls_back_to_host_restoration_for_separate_z(
    tiny_model_plans: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mapped ensemble must fall back to host restoration when separate-Z applies."""
    from nnunet_mlx.prediction import export
    from nnunet_mlx.prediction.inference import ArrayPredictor

    configurations = cast(dict[str, dict[str, object]], tiny_model_plans["configurations"])
    configurations["base"]["spacing"] = [1.0, 1.0, 1.0]
    configurations["base"]["resampling_fn_probabilities_kwargs"] = {
        "is_seg": False,
        "order": 1,
        "order_z": 0,
        "force_separate_z": None,
        "separate_z_anisotropy_threshold": 3.0,
    }
    plans = PlansContract.from_payload(tiny_model_plans, configuration="3d_fullres")
    semantics = parse_dataset_label_semantics({"labels": {"background": 0, "a": 1, "b": 2}})
    data = np.random.default_rng(19).normal(size=(3, 6, 7, 8)).astype(np.float32)
    properties: dict[str, object] = {
        "spacing": [4.0, 1.0, 1.0],
        "shape_before_cropping": [8, 9, 10],
        "shape_after_cropping_and_before_resampling": [8, 9, 10],
        "bbox_used_for_cropping": [[0, 8], [0, 9], [0, 10]],
    }
    runner = ArrayPredictor(
        (_ScaledModel(1.0), _ScaledModel(0.7)),
        patch_size=(4, 4, 4),
        num_outputs=3,
    )
    expected = export.restore_prediction(
        runner.predict_logits_from_preprocessed_data(data),
        properties,
        plans,
        semantics,
        return_probabilities=False,
    )

    def forbid_fused(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("restore_mapped_logits must not run for separate-Z cases")

    monkeypatch.setattr(export, "restore_mapped_logits", forbid_fused)
    actual, _ = export.predict_mapped_ensemble(
        runner, data, properties, plans, semantics,
    )
    assert isinstance(actual, export.RestoredPrediction)
    np.testing.assert_array_equal(actual.segmentation, expected.segmentation, strict=True)


@pytest.mark.host
def test_mapped_ensemble_rejects_regions_and_non_3d_inputs(
    tiny_model_plans: dict[str, object],
) -> None:
    """Reject region models, 2-D patches, and non-4-D inputs before mapping storage."""
    from nnunet_mlx.errors import ContractError
    from nnunet_mlx.prediction.export import predict_mapped_ensemble
    from nnunet_mlx.prediction.inference import ArrayPredictor

    plans = PlansContract.from_payload(tiny_model_plans, configuration="3d_fullres")
    class_semantics = parse_dataset_label_semantics({"labels": {"background": 0, "a": 1}})
    region_semantics = parse_dataset_label_semantics({
        "labels": {"background": 0, "whole": [1, 2], "core": 2},
        "regions_class_order": [1, 2],
    })
    properties: dict[str, object] = {
        "spacing": [1.0, 1.0, 1.0],
        "shape_before_cropping": [4, 4, 4],
        "shape_after_cropping_and_before_resampling": [4, 4, 4],
        "bbox_used_for_cropping": [[0, 4], [0, 4], [0, 4]],
    }
    region_runner = ArrayPredictor(
        (_ScaledModel(1.0),),
        patch_size=(4, 4, 4),
        num_outputs=2,
        regions_class_order=region_semantics.regions_class_order,
    )
    with pytest.raises(ContractError, match="class model"):
        predict_mapped_ensemble(
            region_runner,
            np.ones((2, 4, 4, 4), dtype=np.float32),
            properties,
            plans,
            region_semantics,
        )
    runner_2d = ArrayPredictor((_ScaledModel(1.0),), patch_size=(4, 4), num_outputs=2)
    with pytest.raises(ContractError, match="3-D volume data"):
        predict_mapped_ensemble(
            runner_2d,
            np.ones((2, 4, 4, 4), dtype=np.float32),
            properties,
            plans,
            class_semantics,
        )
    runner_3d = ArrayPredictor((_ScaledModel(1.0),), patch_size=(4, 4, 4), num_outputs=2)
    with pytest.raises(ContractError, match="3-D volume data"):
        predict_mapped_ensemble(
            runner_3d,
            np.ones((2, 4, 4), dtype=np.float32),
            properties,
            plans,
            class_semantics,
        )


@pytest.mark.metal
def test_streaming_restoration_falls_back_to_host_when_fused_range_exceeded(
    tiny_model_plans: dict[str, object],
) -> None:
    """Finite float32 logits above fused range fall back to host restoration, while NaNs raise."""
    from nnunet_mlx.errors import ContractError
    from nnunet_mlx.prediction.export import (
        RestoredPrediction,
        infer_prediction,
        predict_streaming_restored_segmentation,
        restore_inference,
    )
    from nnunet_mlx.prediction.inference import ArrayPredictor

    plans = PlansContract.from_payload(tiny_model_plans, configuration="3d_fullres")
    semantics = parse_dataset_label_semantics({"labels": {"background": 0, "a": 1}})
    data = np.ones((2, 4, 4, 4), dtype=np.float32)
    properties: dict[str, object] = {
        "spacing": [1.0, 1.0, 1.0],
        "shape_before_cropping": [5, 5, 5],
        "shape_after_cropping_and_before_resampling": [5, 5, 5],
        "bbox_used_for_cropping": [[0, 5], [0, 5], [0, 5]],
    }
    huge = float(np.finfo(np.float32).max) * 0.5
    overflow_runner = ArrayPredictor((_ScaledModel(huge),), patch_size=(4, 4, 4), num_outputs=2)
    assert (
        predict_streaming_restored_segmentation(
            overflow_runner, data, properties, plans, semantics,
        )
        is None
    )
    inference, _ = infer_prediction(
        overflow_runner, data, properties, plans, semantics, host_logits=False,
    )
    assert not isinstance(inference, RestoredPrediction)
    restored = restore_inference(
        inference, properties, plans, semantics, return_probabilities=False,
    )
    expected = restore_prediction(
        overflow_runner.predict_logits_from_preprocessed_data(data),
        properties,
        plans,
        semantics,
        return_probabilities=False,
    )
    np.testing.assert_array_equal(restored.segmentation, expected.segmentation, strict=True)

    nan_runner = ArrayPredictor((_ScaledModel(float("nan")),), patch_size=(4, 4, 4), num_outputs=2)
    with pytest.raises(ContractError, match="non-finite"):
        predict_streaming_restored_segmentation(nan_runner, data, properties, plans, semantics)


@pytest.mark.metal
def test_channel_zero_overflow_raises_despite_background_override(
    tiny_model_plans: dict[str, object],
) -> None:
    """Fold sum overflow in channel 0 must raise even when background_override replaces it."""
    from nnunet_mlx.errors import ContractError
    from nnunet_mlx.prediction.export import predict_mapped_ensemble
    from nnunet_mlx.prediction.inference import ArrayPredictor

    plans = PlansContract.from_payload(tiny_model_plans, configuration="3d_fullres")
    semantics = parse_dataset_label_semantics({"labels": {"background": 0, "a": 1, "b": 2}})
    data = np.zeros((3, 4, 4, 4), dtype=np.float32)
    data[0] = 2.0e38
    data[1] = 1.0
    properties: dict[str, object] = {
        "spacing": [1.0, 1.0, 1.0],
        "shape_before_cropping": [4, 4, 4],
        "shape_after_cropping_and_before_resampling": [4, 4, 4],
        "bbox_used_for_cropping": [[0, 4], [0, 4], [0, 4]],
    }
    runner = ArrayPredictor(
        (_ScaledModel(1.0), _ScaledModel(1.0)), patch_size=(4, 4, 4), num_outputs=3,
    )
    with pytest.raises(ContractError, match="fold averaging produced non-finite logits"):
        predict_mapped_ensemble(
            runner, data, properties, plans, semantics, background_override=-1e4,
        )


@pytest.mark.host
@pytest.mark.parametrize(
    ("reader", "ending", "dir_name"),
    [
        ("NibabelIO", ".nii.gz", "case.nii.gz"),
        ("NibabelIO", ".nii.gz", "case.npz"),
        ("NibabelIO", ".nii.gz", "case.pkl"),
        ("NibabelIO", ".nii.gz", "case.complete.json"),
        ("Tiff3DIO", ".tif", "case.json"),
    ],
)
def test_export_rejects_directory_at_output_even_with_overwrite(
    tmp_path: Path, reader: str, ending: str, dir_name: str,
) -> None:
    """An existing directory at any output or receipt path must fail even with overwrite=True."""
    from nnunet_mlx.errors import ContractError
    from nnunet_mlx.prediction.export import RestoredPrediction, export_prediction

    target_dir = tmp_path / dir_name
    target_dir.mkdir()
    properties: dict[str, object] = (
        {"spacing": (1.0, 1.0, 1.0)}
        if reader == "Tiff3DIO"
        else {"spacing": (1.0, 1.0, 1.0), "nibabel_stuff": {"original_affine": np.eye(4)}}
    )
    with pytest.raises(ContractError, match="cannot replace directories"):
        export_prediction(
            RestoredPrediction(
                np.zeros((2, 3, 4), dtype=np.uint16),
                np.ones((1, 2, 3, 4), dtype=np.float32),
            ),
            properties,
            tmp_path / "case",
            file_ending=ending,
            image_reader_writer=reader,
            overwrite=True,
        )
    assert target_dir.is_dir()


@pytest.mark.host
def test_staged_prediction_validation_rejects_missing_properties_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Staged export validation must require a non-empty .pkl properties sidecar."""
    import pickle

    from nnunet_mlx.errors import ContractError
    from nnunet_mlx.prediction.export import RestoredPrediction, export_prediction

    prediction = RestoredPrediction(
        np.zeros((2, 3, 4), dtype=np.uint16),
        np.ones((2, 2, 3, 4), dtype=np.float32),
    )
    properties: dict[str, object] = {
        "spacing": (1.0, 1.0, 1.0),
        "nibabel_stuff": {"original_affine": np.eye(4)},
    }
    def skip_dump(*_args: object, **_kwargs: object) -> None:
        return None

    monkeypatch.setattr(pickle, "dump", skip_dump)
    with pytest.raises(ContractError, match="staged properties sidecar is missing"):
        export_prediction(
            prediction,
            properties,
            tmp_path / "case",
            file_ending=".nii.gz",
            image_reader_writer="NibabelIO",
            overwrite=False,
        )


@pytest.mark.host
@pytest.mark.parametrize("fortran", (False, True))
@given(
    values=st.lists(
        st.floats(width=32, allow_nan=False, allow_infinity=False),
        min_size=4, max_size=40,
    ),
    block_bytes=st.integers(5, 103),
    workers=st.integers(2, 6),
)
def test_parallel_probability_archive_round_trips_numpy_bits(
    values: list[float], fortran: bool, block_bytes: int, workers: int,
) -> None:
    """Preserve finite binary32 bits through ZIP64, including a partial final block."""
    from nnunet_mlx.storage import probability_archive

    array = np.array([values, values[::-1]], dtype=np.float32, order="F" if fortran else "C")
    array[0, 0] = np.float32(-0.0)
    with TemporaryDirectory() as temp, pytest.MonkeyPatch.context() as patch:
        patch.setattr(probability_archive, "_MIN_PARALLEL_BYTES", 0)
        patch.setattr(probability_archive, "_BLOCK_BYTES", block_bytes)
        patch.setattr(probability_archive.os, "process_cpu_count", lambda: workers)
        path = Path(temp) / "probabilities.npz"
        probability_archive.write_probability_archive(path, array)
        with ZipFile(path) as archive:
            assert archive.namelist() == ["probabilities.npy"]
            assert archive.getinfo("probabilities.npy").extract_version == 45
            assert archive.getinfo("probabilities.npy").flag_bits & 8
            assert archive.testzip() is None
        with np.load(path, allow_pickle=False) as archive:
            actual = archive["probabilities"]
            assert actual.dtype == array.dtype
            assert actual.flags.f_contiguous == fortran
            np.testing.assert_array_equal(actual.view(np.uint32), array.view(np.uint32))


@pytest.mark.host
@pytest.mark.parametrize(
    ("forward", "logit_dtype"),
    [
        ((0, 1, 2), "float32"), ((0, 2, 1), "float16"), ((1, 0, 2), "float64"),
        ((1, 2, 0), "float16"), ((2, 0, 1), "float32"), ((2, 1, 0), "float64"),
    ],
)
@pytest.mark.parametrize("partial", [False, True])
def test_region_labels_restore_reader_axes_and_background(
    tiny_model_plans: dict[str, object],
    forward: tuple[int, int, int],
    logit_dtype: str,
    partial: bool,
) -> None:
    """Restore offset regions and full label volumes without changing reader order."""
    backward = tuple(forward.index(axis) for axis in range(3))
    tiny_model_plans["transpose_forward"] = list(forward)
    tiny_model_plans["transpose_backward"] = list(backward)
    plans = PlansContract.from_payload(tiny_model_plans, configuration="3d_fullres")
    semantics = parse_dataset_label_semantics({
        "labels": {"background": 0, "liver": [1, 2], "tumor": 2},
        "regions_class_order": [1, 2],
    })
    reader_shape = (7, 9, 13)
    reader_bounds = ((1, 6), (0, 9), (4, 11)) if partial else ((0, 7), (0, 9), (0, 13))
    reader_crop = tuple(slice(*pair) for pair in reader_bounds)
    coords = np.indices(reader_shape)
    labels = np.asarray(1 + (coords[0] + 3 * coords[1] + coords[2]) % 2, dtype=np.uint16)
    wanted = np.zeros(reader_shape, dtype=np.uint16)
    wanted[reader_crop] = labels[reader_crop]
    planned = labels[reader_crop].transpose(forward)

    # Use negative-stride logits so restoration cannot assume host input layout.
    data = np.empty((2, *planned.shape[:-1], 2 * planned.shape[-1]),
                    dtype=np.dtype(logit_dtype))
    logits = data[..., ::-2]
    logits[0] = 1
    logits[1] = np.where(planned == 2, 1, -1)
    restored = restore_prediction(
        logits,
        {
            "spacing": (1.0, 1.0, 1.0),
            "shape_after_cropping_and_before_resampling": planned.shape,
            "shape_before_cropping": [reader_shape[axis] for axis in forward],
            "bbox_used_for_cropping": [reader_bounds[axis] for axis in forward],
        },
        plans, semantics, return_probabilities=False,
    )
    np.testing.assert_array_equal(restored.segmentation, wanted, strict=True)
    assert restored.segmentation.flags.c_contiguous and restored.segmentation.flags.writeable
    assert restored.probabilities is None
