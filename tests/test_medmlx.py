"""MedMLX runs on converted model folders, end to end and against upstream recordings."""

from __future__ import annotations

import gc
import json
import pickle
import subprocess
import sys
from collections.abc import Callable, Sequence
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from math import prod
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from typing import Concatenate, cast
from weakref import ReferenceType, ref

import numpy as np
import numpy.typing as npt
import pytest
from medmlx_core.errors import AssetNotReadyError, InvalidInputError, ModelExecutionError
from medmlx_core.outputs import validate_outputs
from medmlx_core.testing import MaskFixture, assert_provider_outputs
from nnunet_reference.fixture_types import RunnerFixture, UpstreamRecording
from nnunet_reference.oracle.network import real_image_input
from nnunet_reference.runner_network import build_network

from nnunet_mlx import medmlx
from nnunet_mlx import runtime as nnunet_runtime
from nnunet_mlx.model.factory import build_model_from_plans
from nnunet_mlx.model.folder import load_model_bundle
from nnunet_mlx.named_models import autopet, brats, liver, mrsegmentator, pancreas, siam
from nnunet_mlx.named_models import folder as folder_runner
from nnunet_mlx.plans import PlansContract
from nnunet_mlx.prediction import export, pipeline
from nnunet_mlx.prediction.inference import ArrayPredictor
from nnunet_mlx.prediction.pipeline import ModelFolderPredictor
from nnunet_mlx.prediction.source import DEFAULT_INFERENCE_SOURCE_PROFILE
from nnunet_mlx.runtime import import_mlx
from nnunet_mlx.storage.checkpoint import (
    CheckpointIdentity,
    InferenceCheckpointState,
    save_inference_checkpoint,
)
from nnunet_mlx.storage.conversion import CONVERSION_FILENAME, CONVERSION_SCHEMA
from nnunet_mlx.storage.weights import (
    ConvertedState,
    HostArray,
    load_converted_state,
    map_key_and_layout,
)

nib = import_module("nibabel")
PLAIN = "dynamic_network_architectures.architectures.unet.PlainConvUNet"
INPUT_AFFINE = np.array(
    [[-1.0, 0.0, 0.0, 12.0], [0.0, -1.0, 0.0, 8.0], [0.0, 0.0, 1.0, -3.0], [0, 0, 0, 1]]
)


def _converted_folder(
    root: Path,
    plans: dict[str, object],
    dataset_json: dict[str, object],
    *,
    recording: RunnerFixture | None = None,
    trainer_name: str = "nnUNetTrainer",
    source_profile: str = DEFAULT_INFERENCE_SOURCE_PROFILE,
    configuration: str = "3d_fullres",
    input_channels: int = 1,
) -> Path:
    """Write a model folder with seeded MLX or regenerated upstream weights."""

    folder = root / "converted"
    folder.mkdir()
    (folder / "plans.json").write_text(json.dumps(plans), encoding="utf-8")
    (folder / "dataset.json").write_text(json.dumps(dataset_json), encoding="utf-8")
    topology = PlansContract.from_payload(plans, configuration=configuration).topology_payload()
    mx, _ = import_mlx()
    folds: list[dict[str, object]] = []
    for fold in (0, 1):
        mx.random.seed(910 + fold)
        model = build_model_from_plans(
            topology,
            configuration=configuration,
            input_channels=input_channels,
            output_channels=2,
        )
        if recording is not None:
            load_converted_state(model, _recorded_state(recording, fold))
        mx.eval(model.parameters())
        checkpoint = folder / f"fold_{fold}" / "checkpoint_final"
        save_inference_checkpoint(
            checkpoint,
            model=model,
            state=InferenceCheckpointState(
                identity=CheckpointIdentity(
                    trainer_name=trainer_name,
                    configuration=configuration,
                    fold=fold,
                ),
                current_epoch=None,
                spatial_dims=3,
                inference_allowed_mirroring_axes=(0, 1, 2),
                dropped_source_keys=(),
            ),
        )
        folds.append(
            {
                "fold": fold,
                "source_checkpoint": "checkpoint_final.pth",
                "checkpoint": "checkpoint_final",
                "mirroring_axes": [0, 1, 2],
            }
        )
    manifest = {
        "schema_version": CONVERSION_SCHEMA,
        "engine_version": version("nnunet-mlx"),
        "configuration": configuration,
        "source_profile": source_profile,
        "architecture": PLAIN,
        "spatial_dims": 3,
        "folds": folds,
    }
    (folder / CONVERSION_FILENAME).write_text(json.dumps(manifest), encoding="utf-8")
    return folder


def _recorded_state(runner: RunnerFixture, fold: int) -> ConvertedState:
    """Recreate the pinned upstream network and map its tensors to native layout."""
    pytest.importorskip("torch")
    pytest.importorskip("dynamic_network_architectures")
    weights: dict[str, HostArray] = {}
    dropped: list[str] = []
    network = build_network(runner, runner["weight_seeds"][fold])
    for name, parameter in network.state_dict().items():
        mapped = map_key_and_layout(name, cast(HostArray, parameter.numpy()))
        if mapped is None:
            assert name.startswith("decoder.encoder.") or "all_modules" in name.split(".")
            dropped.append(name)
            continue
        target, values = mapped
        assert target not in weights
        weights[target] = values
    assert weights
    return ConvertedState(weights, tuple(sorted(dropped)))


@pytest.fixture
def case(
    tmp_path: Path,
    tiny_model_plans: dict[str, object],
    tiny_model_dataset: dict[str, object],
) -> tuple[Path, Path]:
    """Create a seeded model folder and HCC-TACE input case for runner tests."""
    folder = _converted_folder(tmp_path, tiny_model_plans, tiny_model_dataset)
    data = real_image_input((10, 9, 7), 1)[0]
    source = tmp_path / "case_0000.nii.gz"
    image = nib.Nifti1Image(data, INPUT_AFFINE)
    image.set_qform(INPUT_AFFINE, code=1)
    image.set_sform(INPUT_AFFINE, code=2)
    image.header.set_xyzt_units("mm")
    nib.save(image, source)
    return folder, source


@pytest.mark.metal
@pytest.mark.parametrize(("name", "configuration", "channels"), [
    ("pancreas", "3d_fullres_bs4", ("ct",)),
    ("mrsegmentator", "3d_fullres_bs8", ("mri",)),
    ("autopet", "3d_fullres_resenc_bs80", ("ct", "pet")),
    ("brats", "3d_fullres", ("t1", "t1ce", "t2", "flair")),
])
def test_named_cohort_matches_individual_segmentation(
    name: str, configuration: str, channels: tuple[str, ...],
    tiny_model_plans: dict[str, object], tiny_model_dataset: dict[str, object], tmp_path: Path,
) -> None:
    """Exercise the named configurations with small seeded models on Metal."""
    from nnunet_mlx.prediction.source import MRSEGMENTATOR_SOURCE_PROFILE

    count = len(channels)
    configs = cast(dict[str, dict[str, object]], tiny_model_plans["configurations"])
    configs[configuration] = {"inherits_from": "base"}
    configs["base"]["normalization_schemes"] = ["NoNormalization"] * count
    configs["base"]["use_mask_for_norm"] = [False] * count
    tiny_model_plans["foreground_intensity_properties_per_channel"] = {
        str(i): {} for i in range(count)
    }
    tiny_model_dataset["channel_names"] = {str(i): key for i, key in enumerate(channels)}
    profile, trainer = DEFAULT_INFERENCE_SOURCE_PROFILE, "nnUNetTrainer"
    if name == "mrsegmentator":
        tiny_model_plans["dataset_name"] = "Dataset050_ukbb_inhouse_nako"
        profile, trainer = MRSEGMENTATOR_SOURCE_PROFILE, "nnUNetTrainerNoMirroring"
    folder = _converted_folder(
        tmp_path, tiny_model_plans, tiny_model_dataset, input_channels=count,
        configuration=configuration, source_profile=profile, trainer_name=trainer,
    )
    images = {key: tmp_path / f"{key}.nii.gz" for key in channels}
    for i, path in enumerate(images.values()):
        data = np.random.default_rng(i).normal(size=(10, 9, 7)).astype(np.float32)
        nib.save(nib.Nifti1Image(data, INPUT_AFFINE), path)
    single, batch = tmp_path / "individual", tmp_path / "batch"
    if name == "pancreas":
        reference = pancreas.run(image_path=images["ct"], weights_path=folder, output_dir=single)
        with pancreas.load_model(weights_path=folder) as ct:
            result = ct.run(image_path=images["ct"], output_dir=batch)
    elif name == "mrsegmentator":
        reference = mrsegmentator.run(
            image_path=images["mri"], weights_path=folder, fast=True, fold=1, output_dir=single,
        )
        with mrsegmentator.load_model(weights_path=folder, fast=True, fold=1) as mr:
            result = mr.run(image_path=images["mri"], output_dir=batch)
        assert result["details"]["folds"] == [1]
        assert result["details"]["precision"] == "source-fp32"
    else:
        if name == "brats":
            reference = brats.run(
                image_paths=images, weights_path=folder, fold=1, output_dir=single,
            )
            loaded = brats.load_model(weights_path=folder, fold=1)
        else:
            reference = autopet.run(
                image_paths=images, weights_path=folder, output_dir=single, step_fraction=1.0,
            )
            loaded = autopet.load_model(weights_path=folder, step_fraction=1.0)
        with loaded:
            with pytest.raises(InvalidInputError, match="missing"):
                loaded.run(image_paths={}, output_dir=batch)
            # Request order must never change the network's modality order.
            result = loaded.run(image_paths=dict(reversed(images.items())), output_dir=batch)
    expected = nib.load(reference["outputs"]["mask"])
    actual = nib.load(result["outputs"]["mask"])
    np.testing.assert_array_equal(np.asarray(actual.dataobj), np.asarray(expected.dataobj))
    np.testing.assert_array_equal(actual.affine, expected.affine)
    assert result["artifacts"] == reference["artifacts"]
    assert result["details"]["folds"] == reference["details"]["folds"]
    assert result["details"]["step_fraction"] == reference["details"]["step_fraction"]


@pytest.mark.host
def test_liver_rejects_incomplete_adapter_at_discovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from importlib import metadata
    from types import SimpleNamespace

    monkeypatch.setitem(sys.modules, "incomplete_adapter", SimpleNamespace(TENSORS={}))
    entry = metadata.EntryPoint(
        name="nnunet-liver", group="nnunet_mlx.case_adapters", value="incomplete_adapter",
    )

    def installed(*, group: str, name: str) -> metadata.EntryPoints:
        return metadata.EntryPoints([entry]).select(group=group, name=name)

    monkeypatch.setattr(metadata, "entry_points", installed)
    monkeypatch.delitem(sys.modules, liver.__name__)
    with pytest.raises(TypeError, match="predict_case"):
        import_module(liver.__name__)


@pytest.mark.host
def test_liver_memory_estimate_depends_on_tile_precision_and_image_extent() -> None:
    arguments: dict[str, object] = {"patch_size": 64, "precision": "fast-fp32",
                                    "weights_path": None, "use_mirroring": False}

    def predict(*, width: int = 512, device: str = "Apple M5 Max") -> int | None:
        return liver.estimate_peak_bytes(
            arguments=arguments, device={"device_name": device},
            images=[{"parameter": "image_path", "shape": [width, 512, 99],
                     "spacing_mm": [0.86, 0.86, 2.5]}],
        )

    first = predict()
    smaller = predict(width=256)
    assert first is not None and smaller is not None and first > smaller
    arguments["patch_size"] = 128
    larger = predict()
    assert larger is not None and larger > first
    arguments["precision"] = "fast-fp16"
    half = predict()
    assert half is not None and half < larger
    assert predict(device="another GPU") is None
    arguments["weights_path"] = "custom-model"
    assert predict() is None


@pytest.mark.metal
def test_liver_runner_writes_label_map_on_the_input_grid(
    tmp_path: Path,
    case: tuple[Path, Path],
) -> None:
    """Run the registered liver runner end to end and write labels on the input grid."""
    folder, source = case
    output = tmp_path / "out"
    result = liver.run(
        image_path=str(source), output_dir=str(output), weights_path=str(folder)
    )

    mask_path = (output / "mask.nii.gz").resolve()
    assert result["outputs"] == {"mask": mask_path.as_posix()}
    assert result["artifacts"]["mask"].get("grid_of") == "image_path"
    paths, artifacts = assert_provider_outputs(result, roles={"mask"}, masks={
        "mask": MaskFixture(source, {0: "background", 1: "tumor"}, "image_path"),
    })
    assert list(paths) == list(artifacts) == ["mask"]
    assert artifacts["mask"]["kind"] in {"binary_mask", "label_map"}
    assert sorted(path.name for path in output.iterdir()) == ["mask.complete.json", "mask.nii.gz"]
    mask = nib.load(mask_path)
    if "tensor_contract" in liver.MODEL:
        assert result["details"].get("tensor_adapter")
        assert artifacts["mask"].get("shape") == [10, 9, 7]
        assert artifacts["mask"].get("dtype") == "uint8"
        assert mask.get_qform(coded=True)[1] == 1
        assert mask.get_sform(coded=True)[1] == 2
        assert mask.header.get_xyzt_units()[0] == "mm"
    labels = np.asarray(mask.dataobj)
    assert labels.shape == (10, 9, 7)
    assert set(np.unique(labels).tolist()) <= {0, 1}
    assert np.allclose(mask.affine, INPUT_AFFINE, rtol=0, atol=1e-6)


@pytest.mark.metal
def test_serial_folder_releases_outputs_before_next_case(
    case: tuple[Path, Path], tmp_path: Path,
) -> None:
    """Release exported buffers promptly while predicting multiple cases with one model."""
    folder, source = case
    bundle = load_model_bundle(folder, configuration="3d_fullres", folds=(0, 1))
    runner = ModelFolderPredictor(bundle, compile_models=False)

    def check(case_count: int, probabilities: bool) -> None:
        previous: list[ReferenceType[object]] = []
        inferences = 0
        exported = 0

        def track_inference[**Args, Result](
            predict: Callable[Args, Result],
        ) -> Callable[Args, Result]:
            def run(*args: Args.args, **kwargs: Args.kwargs) -> Result:
                nonlocal inferences
                assert all(reference() is None for reference in previous), "prior output held"
                previous.clear()
                inferences += 1
                scores = predict(*args, **kwargs)
                previous.append(ref(scores))
                return scores

            return run

        def track_export[**Args](
            save: Callable[Concatenate[export.RestoredPrediction, Args], export.ExportedFiles],
        ) -> Callable[Concatenate[export.RestoredPrediction, Args], export.ExportedFiles]:
            def run(
                output: export.RestoredPrediction, /, *args: Args.args, **kwargs: Args.kwargs,
            ) -> export.ExportedFiles:
                nonlocal exported
                exported += 1
                previous.append(ref(output.segmentation))
                if output.probabilities is not None:
                    previous.append(ref(output.probabilities))
                return save(output, *args, **kwargs)

            return run

        with TemporaryDirectory(dir=tmp_path) as directory, pytest.MonkeyPatch.context() as patch:
            root = Path(directory)
            inputs = root / "inputs"
            inputs.mkdir()
            for index in range(case_count):
                copyfile(source, inputs / f"case{index}_0000.nii.gz")
            patch.setattr(
                ArrayPredictor, "predict_logits_from_preprocessed_data",
                track_inference(ArrayPredictor.predict_logits_from_preprocessed_data),
            )
            patch.setattr(
                ArrayPredictor, "predict_device_logits_from_preprocessed_data",
                track_inference(ArrayPredictor.predict_device_logits_from_preprocessed_data),
            )
            patch.setattr(pipeline, "export_prediction", track_export(pipeline.export_prediction))
            result = runner.predict_folder(
                inputs, root / "outputs", save_probabilities=probabilities, overwrite=False,
            )

        assert len(result.predictions) == inferences == exported == case_count
        assert all(reference() is None for reference in previous)

    for case_count, probabilities in ((2, False), (3, True), (4, False)):
        check(case_count, probabilities)


@pytest.mark.metal
def test_runner_mask_only_overwrite_removes_previous_probabilities(
    case: tuple[Path, Path], tmp_path: Path,
) -> None:
    """A new mask-only generation cannot retain probabilities of an older mask."""
    folder, source = case
    output = tmp_path / "out"
    medmlx.run(weights_path=str(folder), image_paths=[str(source)], output_dir=str(output),
               save_probabilities=True)
    assert (output / "probabilities.npz").is_file()
    medmlx.run(weights_path=str(folder), image_paths=[str(source)], output_dir=str(output),
               overwrite=True, save_probabilities=False)
    assert not (output / "probabilities.npz").exists()
    assert not (output / "probabilities.pkl").exists()


@pytest.mark.metal
def test_runner_does_not_clobber_destination_created_during_prediction(
    case: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Enforce overwrite=False when publishing, including a concurrent writer."""
    import os

    from medmlx_core.errors import ModelExecutionError

    folder, source = case
    output = tmp_path / "out"
    target = output / "mask.nii.gz"
    link = os.link

    def raced(staged: Path, destination: Path) -> None:
        if destination == target:
            target.write_bytes(b"concurrent writer")
        link(staged, destination)

    monkeypatch.setattr(os, "link", raced)
    with pytest.raises(ModelExecutionError):
        medmlx.run(weights_path=str(folder), image_paths=[str(source)], output_dir=str(output))
    assert target.read_bytes() == b"concurrent writer"


@pytest.mark.metal
def test_logits_preserve_concurrent_writer(
    case: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A logits file can appear after admission and before the write."""
    import os

    from nnunet_mlx.errors import ContractError

    folder, source = case
    bundle = load_model_bundle(folder, configuration="3d_fullres", folds=(0,))
    predictor = ModelFolderPredictor(bundle, compile_models=False)
    logits = tmp_path / "logits.raw"
    link = os.link

    def raced(staged: Path, destination: Path) -> None:
        if destination == logits:
            logits.write_bytes(b"other writer")
        link(staged, destination)

    monkeypatch.setattr(os, "link", raced)
    with pytest.raises(ContractError, match="cannot publish logits"):
        predictor.predict_case([source], tmp_path / "mask", logits_file=logits, overwrite=False)
    assert logits.read_bytes() == b"other writer"


@pytest.mark.metal
def test_direct_predictor_rejects_segmentation_input_alias(case: tuple[Path, Path]) -> None:
    """An explicit overwrite cannot replace the image with its own segmentation."""
    from nnunet_mlx.errors import ContractError

    folder, source = case
    before = source.read_bytes()
    predictor = ModelFolderPredictor(load_model_bundle(folder, configuration="3d_fullres"))
    with pytest.raises(ContractError):
        predictor.predict_case([source], source.with_name(source.name.removesuffix(".nii.gz")),
                               overwrite=True, save_probabilities=False)
    assert source.read_bytes() == before


@pytest.mark.metal
def test_host_restoration_policy_avoids_full_device_logits(
    case: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unsupported interpolation policy must select bounded host inference upfront."""
    from dataclasses import replace

    from nnunet_mlx.prediction.inference import LogitArray

    folder, source = case
    bundle = load_model_bundle(folder, configuration="3d_fullres")
    configuration = bundle.plans.configuration
    bundle = replace(bundle, plans=replace(bundle.plans, configuration=replace(
        configuration,
        probability_resampling=replace(configuration.probability_resampling, order=3),
        spacing=(2.0, 2.0, 2.0),
    )))
    predictor = ModelFolderPredictor(bundle)

    def full_device(*args: object, **kwargs: object) -> LogitArray:
        raise AssertionError("host-only restoration allocated a full device logit volume")

    monkeypatch.setattr(ArrayPredictor, "predict_device_logits_from_preprocessed_data", full_device)
    result = predictor.predict_case([source], tmp_path / "restored", save_probabilities=False,
                                    overwrite=False)
    assert nib.load(result.files.segmentation).shape == nib.load(source).shape


@pytest.mark.metal
def test_inline_folder_run_ignores_the_payload_budget_and_defaults_to_host_memory(
    case: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A case that fits in memory is never rejected for exceeding the budget."""
    import shutil

    from nnunet_mlx.errors import ContractError
    from nnunet_mlx.prediction import pipeline

    folder, source = case
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    shutil.copyfile(source, inputs / "a_0000.nii.gz")
    predictor = ModelFolderPredictor(
        load_model_bundle(folder, configuration="3d_fullres", folds=(0,))
    )
    budgets: list[int] = []
    default = pipeline.default_inflight_bytes
    monkeypatch.setattr(pipeline, "default_inflight_bytes",
                        lambda: budgets.append(default()) or budgets[-1])
    predictor.predict_folder(inputs, tmp_path / "default", overwrite=False)
    assert budgets == [default()]
    tiny = predictor.predict_folder(inputs, tmp_path / "tiny", overwrite=False,
                                    max_inflight_bytes=1)
    assert [item.identifier for item in tiny.predictions] == ["a"]
    with pytest.raises(ContractError, match="exceeds max-inflight-bytes"):
        predictor.predict_folder(inputs, tmp_path / "workers", overwrite=False,
                                 preprocessing_processes=1, max_inflight_bytes=4)


@pytest.mark.metal
@pytest.mark.parametrize("save_probabilities", [False, True])
@pytest.mark.parametrize("preprocessing_processes", [0, 2])
def test_folder_workers_allow_cases_that_fit_the_total_budget(
    case: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    save_probabilities: bool, preprocessing_processes: int,
) -> None:
    """Adding workers reduces concurrency for large payloads instead of rejecting the case."""
    import shutil

    from nnunet_mlx.prediction import io as prediction_io

    folder, source = case
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    for name in ("a", "b"):
        shutil.copyfile(source, inputs / f"{name}_0000.nii.gz")
    predictor = ModelFolderPredictor(
        load_model_bundle(folder, configuration="3d_fullres", folds=(0,))
    )
    serial = predictor.predict_folder(inputs, tmp_path / "serial", overwrite=False,
                                       save_probabilities=save_probabilities,
                                       max_inflight_bytes=6500)
    input_bytes = prod(serial.predictions[0].prediction.preprocessed_shape) * 4
    read_images = prediction_io.read_images
    reads: list[Path] = []

    def record_reads(
        reader: str, files: Sequence[str | Path],
    ) -> tuple[npt.NDArray[np.float32], dict[str, object]]:
        reads.extend(Path(file) for file in files)
        return read_images(reader, files)

    monkeypatch.setattr(prediction_io, "read_images", record_reads)
    parallel = predictor.predict_folder(
        inputs, tmp_path / "workers", overwrite=False, save_probabilities=save_probabilities,
        preprocessing_processes=preprocessing_processes, export_processes=1,
        max_inflight_bytes=input_bytes * 2,
    )
    if preprocessing_processes == 0:
        assert reads == sorted(inputs.iterdir())
    assert [item.identifier for item in parallel.predictions] == ["a", "b"]
    for expected, actual in zip(serial.predictions, parallel.predictions, strict=True):
        np.testing.assert_array_equal(nib.load(actual.prediction.files.segmentation).dataobj,
                                      nib.load(expected.prediction.files.segmentation).dataobj)


@pytest.mark.metal
def test_loaded_liver_model_matches_isolated_cases_and_bounds_model_memory(
    case: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reuse loaded weights while keeping per-case geometry, errors and memory bounded."""
    import mlx.core as mx

    from nnunet_mlx.model import folder as model_folder

    folder, source = case
    isolated = liver.run(
        image_path=str(source), output_dir=str(tmp_path / "isolated"), weights_path=str(folder))
    expected = nib.load(isolated["outputs"]["mask"])
    loads = 0
    original_load = model_folder.load_model_bundle

    def counted_load(
        model_folder: str | Path, *, configuration: str, folds: Sequence[int | str] | None = None,
        checkpoint_name: str = "checkpoint_final",
        source_profile: str = DEFAULT_INFERENCE_SOURCE_PROFILE, precision: str = "fast-fp32",
    ) -> model_folder.ModelBundle:
        nonlocal loads
        loads += 1
        return original_load(model_folder, configuration=configuration, folds=folds,
                             checkpoint_name=checkpoint_name, source_profile=source_profile,
                             precision=precision)

    monkeypatch.setattr(model_folder, "load_model_bundle", counted_load)
    prepared = liver.load_model(weights_path=str(folder))
    active: list[int] = []
    try:
        # The counter is process-wide. Collect cycles from earlier tests once,
        # before measuring the loaded model across consecutive cases.
        gc.collect()
        for index in range(24):
            result = prepared.run(
                image_path=str(source), output_dir=str(tmp_path / f"case{index}")
            )
            actual = nib.load(result["outputs"]["mask"])
            if "tensor_contract" in liver.MODEL:
                adapter = result["details"].get("tensor_adapter")
                assert adapter and adapter == isolated["details"].get("tensor_adapter")
            np.testing.assert_array_equal(np.asarray(actual.dataobj), np.asarray(expected.dataobj))
            np.testing.assert_array_equal(actual.affine, expected.affine)
            mx.synchronize()
            active.append(mx.get_active_memory())
        with pytest.raises(InvalidInputError):
            prepared.run(image_path=str(source), output_dir=str(tmp_path / "case0"))
        with pytest.raises(InvalidInputError):
            prepared.run(image_path=str(tmp_path / "missing.nii.gz"),
                         output_dir=str(tmp_path / "missing"))
        alias = tmp_path / "alias" / "mask.nii.gz"
        alias.parent.mkdir()
        source_before = source.read_bytes()
        alias.write_bytes(source_before)
        with pytest.raises(InvalidInputError):
            prepared.run(image_path=str(alias), output_dir=str(alias.parent), overwrite=True)
        assert alias.read_bytes() == source_before
        assert loads == 1
        # After warm-up the live MLX allocation must plateau rather than retain
        # one input/prediction tree per case. Free allocator cache is separate.
        assert max(active[4:]) <= min(active[4:]) + 64 * 1024
    finally:
        prepared.close()
    with pytest.raises(RuntimeError, match="closed"):
        prepared.run(image_path=str(source), output_dir=str(tmp_path / "closed"))


@pytest.mark.metal
def test_loaded_configuration_and_folder_stay_fixed_after_caller_changes(
    case: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A relative weights path and attached attributes cannot redirect loaded state."""
    folder, source = case
    monkeypatch.chdir(folder.parent)
    prepared = medmlx.load_model(weights_path=folder.name, folds=[0], use_mirroring=False)
    for name, value in (("configuration", "different"), ("step_fraction", 0.9)):
        setattr(prepared, name, value)
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.chdir(other)
    try:
        result = prepared.run(image_paths=[str(source)], output_dir=str(tmp_path / "fixed"))
        assert result["details"]["configuration"] == "3d_fullres"
        assert result["details"]["step_fraction"] == 0.5
        assert result["details"]["folds"] == [0]
        assert result["details"]["mirroring_axes"] == []
    finally:
        prepared.close()


@pytest.mark.metal
@pytest.mark.parametrize("changed", ["plans.json", "fold_0/checkpoint_final/weights.safetensors"])
def test_loaded_model_rejects_source_changes_and_reloading_picks_them_up(
    case: tuple[Path, Path], tmp_path: Path, changed: str,
) -> None:
    """An ordinary metadata/weight edit cannot silently reuse a stale loaded model."""
    from medmlx_core.errors import AssetNotReadyError

    folder, source = case
    prepared = medmlx.load_model(weights_path=str(folder))
    try:
        target = folder / changed
        target.touch()
        with pytest.raises(AssetNotReadyError, match="changed"):
            prepared.run(image_paths=[str(source)], output_dir=str(tmp_path / "stale"))
    finally:
        prepared.close()
    replacement = medmlx.load_model(weights_path=str(folder))
    try:
        result = replacement.run(image_paths=[str(source)], output_dir=str(tmp_path / "fresh"))
        assert Path(result["outputs"]["mask"]).is_file()
    finally:
        replacement.close()


@pytest.mark.metal
@pytest.mark.parametrize("reader", ["SimpleITKIO", "NibabelIO", "NibabelIOWithReorient"])
def test_in_memory_probabilities_match_file_reader_grid_crop_and_geometry(
    case: tuple[Path, Path], tmp_path: Path, reader: str,
) -> None:
    """Preserve the existing probability export contract without a temporary input file."""
    from nnunet_mlx.prediction.pipeline import ModelFolderPredictor
    from nnunet_mlx.storage.imageio import require_matching_geometry

    folder, source = case
    plans_path = folder / "plans.json"
    plans = json.loads(plans_path.read_text())
    plans["image_reader_writer"] = reader
    plans_path.write_text(json.dumps(plans))
    data = np.zeros((10, 9, 7), dtype=np.float32)
    data[1:-1, 2:-1, 1:-1] = real_image_input((8, 6, 5), 1)[0]
    affine = np.array([[0.9, -0.8, 0, 12], [1.2, 0.6, 0, 8], [0, 0, 2, -3], [0, 0, 0, 1]])
    image = nib.Nifti1Image(data, affine)
    nib.save(image, source)
    # Use the file's own NIfTI-1 header representation for the exact same
    # input grid; labels still restore to that image's full source geometry.
    image = nib.load(source)
    original = np.asarray(image.dataobj).copy()
    bundle = load_model_bundle(folder, configuration="3d_fullres", folds=(0, 1))
    predictor = ModelFolderPredictor(bundle, compile_models=False, accumulation="nnunet-fp16")
    baseline = predictor.predict_case([source], tmp_path / "baseline", save_probabilities=True,
                                      overwrite=False)
    actual = predictor.predict_nifti_probabilities(image)
    expected = nib.load(baseline.files.segmentation)
    np.testing.assert_array_equal(actual.segmentation.dataobj, expected.dataobj)
    assert actual.segmentation.affine is not None
    np.testing.assert_allclose(actual.segmentation.affine, expected.affine, rtol=0, atol=1e-5)
    assert baseline.files.probabilities is not None and baseline.files.properties is not None
    with np.load(baseline.files.probabilities) as arrays:
        np.testing.assert_array_equal(actual.probabilities, arrays["probabilities"])
    with baseline.files.properties.open("rb") as handle:
        properties = cast(dict[str, object], pickle.load(handle))
    require_matching_geometry(reader, actual.properties, properties)
    for field in ("shape_before_cropping", "bbox_used_for_cropping",
                  "shape_after_cropping_and_before_resampling", "labels", "regions_class_order"):
        assert actual.properties[field] == properties[field]
    assert actual.properties["inputs"] == []
    np.testing.assert_array_equal(np.asarray(image.dataobj), original)
    # Caller-owned result metadata must not mutate the reused model bundle.
    labels = cast(dict[str, object], actual.properties["labels"])
    labels["background"] = 999
    assert bundle.dataset_json["labels"] == properties["labels"]


@pytest.mark.metal
def test_loaded_multi_fold_prediction_rejects_refreshed_inactive_weights(
    tmp_path: Path,
    tiny_model_plans: dict[str, object],
    tiny_model_dataset: dict[str, object],
) -> None:
    """Reject an on-disk fold refresh without substituting unvalidated logits."""
    import os

    from nnunet_mlx.errors import ContractError

    folder = _converted_folder(tmp_path, tiny_model_plans, tiny_model_dataset)
    configuration = "3d_fullres"
    mx, _ = import_mlx()

    def write_head(source: Path, destination: Path, bias: tuple[float, float]) -> None:
        weights = mx.load(source, format="safetensors")
        weights["seg0.weight"] = mx.zeros_like(weights["seg0.weight"])
        weights["seg0.bias"] = mx.array(bias, dtype=mx.float32)
        mx.eval(weights)
        mx.save_safetensors(destination, weights)

    weights = folder / "fold_0" / "checkpoint_final" / "weights.safetensors"
    fold1 = folder / "fold_1" / "checkpoint_final" / "weights.safetensors"
    refreshed = tmp_path / "refreshed.safetensors"
    write_head(weights, weights, (0.0, 3.0))
    write_head(fold1, fold1, (1.0, 0.0))
    write_head(weights, refreshed, (4.0, 0.0))
    image = nib.Nifti1Image(np.ones((8, 8, 8), dtype=np.float32), np.eye(4))
    predictor = ModelFolderPredictor(load_model_bundle(folder, configuration=configuration))
    for _ in range(2):
        mask = np.asanyarray(predictor.predict_nifti(image).dataobj)
        # The fixed heads produce positive class-1 margin in every voxel.
        assert mask.shape == image.shape and np.all(mask == 1)

    # A timestamp-preserving local refresh of the inactive fold changes its bytes
    # without changing its path, inode, on-disk length or modification time.
    before = weights.stat()
    payload = refreshed.read_bytes()
    assert len(payload) == before.st_size
    with weights.open("r+b") as handle:
        handle.write(payload)
    os.utime(weights, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = weights.stat()
    assert (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns) == (
        before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns,
    )
    assert after.st_ctime_ns != before.st_ctime_ns

    with pytest.raises(ContractError, match=r"fold 0 checkpoint weights changed"):
        predictor.predict_nifti(image)
    reloaded = ModelFolderPredictor(load_model_bundle(folder, configuration=configuration))
    mask = np.asanyarray(reloaded.predict_nifti(image).dataobj)
    assert mask.shape == image.shape and np.all(mask == 0)


@pytest.mark.metal
def test_in_memory_probability_geometry_rejects_ambiguous_forms(
    case: tuple[Path, Path], tmp_path: Path,
) -> None:
    """Refuse to invent a reader geometry when coded forms disagree."""
    from nnunet_mlx.errors import ContractError
    from nnunet_mlx.prediction.pipeline import ModelFolderPredictor

    folder, source = case
    predictor = ModelFolderPredictor(load_model_bundle(folder, configuration="3d_fullres"),
                                     compile_models=False)
    image = nib.load(source)
    other = np.array(image.affine, copy=True)
    other[0, 3] += 20
    image.set_qform(other, code=1, update_affine=False)
    with pytest.raises(ContractError, match="consistent"):
        predictor.predict_nifti_probabilities(image)


@pytest.mark.metal
@pytest.mark.parametrize("accumulation", ["float32", "nnunet-fp16"])
def test_file_and_nifti_labels_stream_without_a_full_logit_volume(
    case: tuple[Path, Path], tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch, accumulation: str,
) -> None:
    """Keep cropped/transposed/padded labels equal to explicit host-logit export."""
    folder, source = case
    data = np.zeros((10, 9, 7), dtype=np.float32)
    data[1:-1, 1:-1, 1:-1] = real_image_input((8, 7, 5), 1)[0]
    image = nib.Nifti1Image(data, INPUT_AFFINE)
    nib.save(image, source)
    bundle = load_model_bundle(folder, configuration="3d_fullres", folds=(0,))
    predictor = ModelFolderPredictor(bundle, compile_models=False, accumulation=accumulation)
    baseline = predictor.predict_case(
        (source,), tmp_path / "baseline", save_probabilities=False, overwrite=False,
        logits_file=tmp_path / "logits.npy",
    )
    expected = np.asarray(nib.load(baseline.files.segmentation).dataobj)

    def forbid_full_logits(*args: object, **kwargs: object) -> object:
        raise AssertionError("eligible labels must not allocate full host/device logits")

    monkeypatch.setattr(
        ArrayPredictor, "predict_logits_from_preprocessed_data", forbid_full_logits,
    )
    monkeypatch.setattr(
        ArrayPredictor, "predict_device_logits_from_preprocessed_data", forbid_full_logits,
    )
    result = predictor.predict_case(
        (source,), tmp_path / "streamed", save_probabilities=False, overwrite=False,
    )
    written = nib.load(result.files.segmentation)
    in_memory = predictor.predict_nifti(image)
    np.testing.assert_array_equal(np.asarray(written.dataobj), expected)
    np.testing.assert_array_equal(np.asarray(in_memory.dataobj), expected)
    np.testing.assert_array_equal(np.asarray(image.dataobj), data)
    np.testing.assert_allclose(written.affine, INPUT_AFFINE, rtol=0, atol=1e-6)


@pytest.fixture
def siam_model(
    tmp_path: Path,
    tiny_model_plans: dict[str, object],
    tiny_model_dataset: dict[str, object],
) -> Path:
    """Create a tiny native model with SIAM's source profile."""
    from nnunet_mlx.prediction.source import SIAM_SOURCE_PROFILE

    tiny_model_plans["dataset_name"] = "Dataset1007_Partialization_MixLowDill"
    return _converted_folder(tmp_path, tiny_model_plans, tiny_model_dataset,
                             trainer_name="nnUNetTrainerNoDA",
                             source_profile=SIAM_SOURCE_PROFILE)


@pytest.mark.metal
def test_siam_runner_predicts_in_canonical_order_and_restores_the_input_grid(
    tmp_path: Path,
    siam_model: Path,
) -> None:
    """Predict a non-RAS input as SIAM does: on its RAS reorientation, mapped back exactly."""
    from nnunet_mlx.prediction.source import SIAM_SOURCE_PROFILE

    # Permuted and flipped axes (PIL), so the inverse reorientation is not the forward one.
    affine = np.array([[0.0, 0.0, -1.0, 4.0], [-1.0, 0.0, 0.0, 6.0],
                       [0.0, -1.0, 0.0, 2.0], [0, 0, 0, 1]])
    data = real_image_input((10, 9, 7), 1)[0]
    source = tmp_path / "case_0000.nii.gz"
    nib.save(nib.Nifti1Image(data, affine), source)
    canonical = nib.as_closest_canonical(nib.load(source))
    canonical_path = tmp_path / "canonical.nii.gz"
    nib.save(canonical, canonical_path)

    result = siam.run(image_path=str(source), output_dir=str(tmp_path / "siam"),
                               weights_path=str(siam_model), fold=1)
    expected = medmlx.run(weights_path=str(siam_model), image_paths=[str(canonical_path)],
                          output_dir=str(tmp_path / "canonical"), folds=[1],
                          source_profile=SIAM_SOURCE_PROFILE, use_mirroring=False)

    mask = nib.load(result["outputs"]["mask"])
    assert sorted(path.name for path in (tmp_path / "siam").iterdir()) == [
        "mask.complete.json", "mask.nii.gz",
    ]
    assert mask.shape == (10, 9, 7)
    assert np.allclose(mask.affine, affine, rtol=0, atol=1e-6)
    assert result["details"]["folds"] == [1] and result["details"]["mirroring_axes"] == []
    assert result["details"]["precision"] == "fast-fp32"
    restored = nib.as_closest_canonical(mask)
    assert np.array_equal(restored.dataobj, nib.load(expected["outputs"]["mask"]).dataobj)
    scaled = siam.run(
        image_path=source, weights_path=siam_model, fold=1,
        output_dir=tmp_path / "scaled", voxel_size=1.4,
    )
    with siam.load_model(weights_path=siam_model, fold=1) as loaded:
        with pytest.raises(InvalidInputError, match="voxel_size"):
            loaded.run(image_path=source, output_dir=tmp_path / "invalid", voxel_size=0)
        for index, (path, spacing, reference) in enumerate((
            (source, 1.4, nib.load(scaled["outputs"]["mask"])),
            (source, None, mask),
            (canonical_path, None, restored),
        )):
            case = loaded.run(
                image_path=path, output_dir=tmp_path / f"case{index}", voxel_size=spacing,
            )
            actual = nib.load(case["outputs"]["mask"])
            np.testing.assert_array_equal(actual.affine, reference.affine)
            np.testing.assert_array_equal(np.asarray(actual.dataobj), np.asarray(reference.dataobj))


@pytest.mark.metal
def test_siam_runner_forwards_precision_and_rejects_unknown_value(
    tmp_path: Path,
    siam_model: Path,
) -> None:
    """Forward opt-in precision through both RAS and reoriented SIAM paths and validate early."""
    from nnunet_mlx.prediction.source import SIAM_SOURCE_PROFILE

    data = real_image_input((10, 9, 7), 1)[0]
    ras_affine = np.array(
        [[1.0, 0.0, 0.0, -12.0], [0.0, 1.0, 0.0, -8.0], [0.0, 0.0, 1.0, -3.0], [0, 0, 0, 1]]
    )
    ras_source = tmp_path / "ras.nii.gz"
    nib.save(nib.Nifti1Image(data, ras_affine), ras_source)

    pil_affine = np.array([[0.0, 0.0, -1.0, 4.0], [-1.0, 0.0, 0.0, 6.0],
                           [0.0, -1.0, 0.0, 2.0], [0.0, 0.0, 0.0, 1.0]])
    pil_source = tmp_path / "pil.nii.gz"
    nib.save(nib.Nifti1Image(data, pil_affine), pil_source)
    canonical_path = tmp_path / "canonical.nii.gz"
    nib.save(nib.as_closest_canonical(nib.load(pil_source)), canonical_path)

    with pytest.raises(InvalidInputError, match="unsupported precision"):
        siam.run(
            image_path=str(ras_source), output_dir=str(tmp_path / "bad"),
            weights_path=str(tmp_path / "missing"), precision="bf16",
        )

    ras_result = siam.run(
        image_path=str(ras_source), output_dir=str(tmp_path / "ras_fp16"),
        weights_path=str(siam_model), fold=1, precision="fast-fp16",
    )
    ras_expected = medmlx.run(
        weights_path=str(siam_model), image_paths=[str(ras_source)],
        output_dir=str(tmp_path / "ras_expected"), folds=[1],
        source_profile=SIAM_SOURCE_PROFILE, precision="fast-fp16", use_mirroring=False,
    )
    assert ras_result["details"]["precision"] == "fast-fp16"
    assert np.array_equal(
        nib.load(ras_result["outputs"]["mask"]).dataobj,
        nib.load(ras_expected["outputs"]["mask"]).dataobj,
    )

    pil_result = siam.run(
        image_path=str(pil_source), output_dir=str(tmp_path / "pil_fp16"),
        weights_path=str(siam_model), fold=1, precision="fast-fp16",
    )
    pil_expected = medmlx.run(
        weights_path=str(siam_model), image_paths=[str(canonical_path)],
        output_dir=str(tmp_path / "pil_expected"), folds=[1],
        source_profile=SIAM_SOURCE_PROFILE, precision="fast-fp16", use_mirroring=False,
    )
    assert pil_result["details"]["precision"] == "fast-fp16"
    restored = nib.as_closest_canonical(nib.load(pil_result["outputs"]["mask"]))
    assert np.array_equal(restored.dataobj, nib.load(pil_expected["outputs"]["mask"]).dataobj)


@pytest.mark.metal
@pytest.mark.parametrize("overwrite", [False, True])
@pytest.mark.parametrize("existing", ["file", "symlink", "hardlink", "dangling-symlink"])
def test_siam_replaces_only_the_output_directory_entry(
    tmp_path: Path, siam_model: Path, overwrite: bool, existing: str,
) -> None:
    """Honor overwrite without following output links or modifying their referents."""
    source = tmp_path / "scan.nii.gz"
    data = real_image_input((10, 9, 7), 1)[0]
    nib.save(nib.Nifti1Image(data, INPUT_AFFINE), source)
    output = tmp_path / "out"
    output.mkdir()
    target = output / "mask.nii.gz"
    other = tmp_path / "other.nii.gz"
    previous = b"previous output"
    if existing == "file":
        target.write_bytes(previous)
    elif existing == "dangling-symlink":
        target.symlink_to(other)
    else:
        other.write_bytes(previous)
        if existing == "symlink":
            target.symlink_to(other)
        else:
            target.hardlink_to(other)

    if overwrite:
        result = siam.run(
            image_path=str(source), output_dir=str(output), weights_path=str(siam_model),
            fold=1, overwrite=True,
        )
        assert result["outputs"]["mask"] == str(target)
        assert not target.is_symlink()
        assert nib.load(target).shape == data.shape
    else:
        with pytest.raises(InvalidInputError, match="already exist"):
            siam.run(
                image_path=str(source), output_dir=str(output), weights_path=str(siam_model),
                fold=1,
            )
        if existing != "dangling-symlink":
            assert target.read_bytes() == previous
        assert target.is_symlink() == (existing in {"symlink", "dangling-symlink"})
    if existing in {"symlink", "hardlink"}:
        assert other.read_bytes() == previous
    else:
        assert not other.exists()
    expected_names = ["mask.complete.json", "mask.nii.gz"] if overwrite else ["mask.nii.gz"]
    assert sorted(path.name for path in output.iterdir()) == expected_names


@pytest.mark.metal
def test_cli_predict_computes_what_the_runner_computes(
    tmp_path: Path,
    case: tuple[Path, Path],
) -> None:
    """Give the same probabilities and labels from ``model predict`` and the runner."""
    from nnunet_mlx.cli import main

    folder, source = case
    result = medmlx.run(weights_path=str(folder), image_paths=[str(source)],
                        output_dir=str(tmp_path / "runner"), save_probabilities=True)
    prefix = tmp_path / "cli" / "case"
    arguments = ["model", "predict", "--model-folder", str(folder), "--input", str(source),
                 "--output-prefix", str(prefix), "--save-probabilities"]
    assert main(arguments) == 0
    with np.load(result["outputs"]["probabilities"]) as runner, np.load(f"{prefix}.npz") as cli:
        assert np.array_equal(cli["probabilities"], runner["probabilities"])
    labels = nib.load(f"{prefix}.nii.gz").dataobj
    assert np.array_equal(labels, nib.load(result["outputs"]["mask"]).dataobj)

@pytest.mark.oracle
@pytest.mark.metal
@pytest.mark.parametrize("name", ["default", "no_mirroring", "fold_1"])
def test_run_matches_recorded_upstream_segmentation(
    tmp_path: Path,
    upstream_runner_recording: UpstreamRecording,
    name: str,
) -> None:
    """Compare runner segmentation with the recorded upstream fixture."""
    metadata, arrays = upstream_runner_recording
    runner = metadata["runner"]
    folder = _converted_folder(
        tmp_path,
        runner["plans"],
        runner["dataset_json"],
        recording=runner,
    )
    source = tmp_path / "case_0000.nii.gz"
    nib.save(nib.Nifti1Image(arrays["image"], arrays["affine"]), source)
    options = next(item for item in runner["options"] if item["name"] == name)
    result = medmlx.run(
        weights_path=str(folder),
        image_paths=[str(source)],
        output_dir=str(tmp_path / "out"),
        folds=options["folds"],
        use_mirroring=bool(options["mirroring_axes"]),
        step_fraction=options["step_fraction"],
        save_probabilities=True,
    )
    outputs = result["outputs"]
    actual = nib.load(outputs["mask"])
    # Discrete labels and the exactly representable input affine have no tolerance.
    np.testing.assert_array_equal(np.asarray(actual.dataobj), arrays[f"segmentation_{name}"])
    np.testing.assert_array_equal(actual.affine, arrays[f"affine_{name}"])
    details = cast(dict[str, object], result["details"])
    assert details["precision"] == "fast-fp32"
    assert details["accumulation"] == "nnunet-fp16"
    assert details["folds"] == options["folds"]
    assert details["mirroring_axes"] == options["mirroring_axes"]


@pytest.mark.oracle
@pytest.mark.metal
@pytest.mark.parametrize("fold", [0, 1])
def test_network_matches_recorded_upstream_logits(
    upstream_runner_recording: UpstreamRecording,
    fold: int,
) -> None:
    """Compare native network logits with the recorded upstream fixture."""
    metadata, arrays = upstream_runner_recording
    runner = metadata["runner"]
    plans = PlansContract.from_payload(runner["plans"], configuration="3d_fullres")
    model = build_model_from_plans(
        plans.topology_payload(),
        configuration="3d_fullres",
        input_channels=1,
        output_channels=2,
    )
    load_converted_state(model, _recorded_state(runner, fold))
    model.eval()
    mx, _ = import_mlx()
    patch = arrays[f"network_input_{fold}"]
    actual = model(mx.array(np.moveaxis(patch, 0, -1)[None]))
    mx.eval(actual)
    # Retain the existing upstream forward-parity bound: GPU reductions differ from Torch CPU.
    # Metal execution of this host's recording must be requalified by the reviewer.
    np.testing.assert_allclose(
        np.moveaxis(np.asarray(actual)[0], -1, 0),
        arrays[f"network_logits_{fold}"],
        rtol=1e-4,
        atol=1e-4,
    )


@pytest.mark.metal
def test_folder_runner_and_cohort_handle_single_and_multichannel_inputs(
    tmp_path: Path,
    case: tuple[Path, Path],
) -> None:
    """Run the generic ``nnunet`` folder runner and cohort with auto-detected configuration."""
    model_folder, source = case
    single_out = tmp_path / "single"
    single = folder_runner.run(
        weights_path=str(model_folder),
        image_path=str(source),
        output_dir=str(single_out),
    )
    validate_outputs(single)
    assert single["artifacts"]["mask"].get("grid_of") == "image_path"
    assert cast(dict[str, object], single["details"])["configuration"] == "3d_fullres"

    list_out = tmp_path / "list"
    with folder_runner.load_model(weights_path=str(model_folder)) as loaded:
        listed = loaded.run(image_paths=[str(source)], output_dir=str(list_out))
    validate_outputs(listed)
    assert listed["artifacts"]["mask"].get("grid_of") == "image_paths.0"
    np.testing.assert_array_equal(
        np.asarray(nib.load(single["outputs"]["mask"]).dataobj),
        np.asarray(nib.load(listed["outputs"]["mask"]).dataobj),
    )

    with pytest.raises(InvalidInputError, match="exactly one of image_path and image_paths"):
        folder_runner.run(weights_path=str(model_folder), output_dir=str(tmp_path / "none"))
    with pytest.raises(InvalidInputError, match="exactly one of image_path and image_paths"):
        folder_runner.run(
            weights_path=str(model_folder),
            image_path=str(source),
            image_paths=[str(source)],
            output_dir=str(tmp_path / "both"),
        )


@pytest.mark.metal
@pytest.mark.parametrize(
    ("installed", "accepted"),
    [
        ("0.32.5", True),
        ("0.32.6", True),
        ("0.32.4", False),
        ("0.33.0", False),
        ("0.32.6rc1", False),
    ],
)
def test_mlx_version_range_enforced_in_readiness_and_runtime(
    monkeypatch: pytest.MonkeyPatch,
    installed: str,
    accepted: bool,
) -> None:
    """readiness() and import_mlx() accept >=0.32.5,<0.33 and reject out-of-range releases."""

    def fake_version(_name: str) -> str:
        return installed

    monkeypatch.setattr(medmlx, "version", fake_version)
    status = medmlx.readiness()
    assert status["ready"] is accepted
    assert nnunet_runtime.is_supported_mlx_version(installed) is accepted
    if accepted:
        assert status["reason"] is None
        assert status["setup_hint"] is None
    else:
        assert isinstance(status["reason"], str)
        assert ">=0.32.5,<0.33" in status["reason"]
        assert installed in status["reason"]
        assert isinstance(status["setup_hint"], str)
        assert "mlx>=0.32.5,<0.33" in status["setup_hint"]

    probe = (
        "import importlib.metadata as meta\n"
        f"meta.version = lambda _name: {installed!r}\n"
        "from nnunet_mlx.errors import ContractError\n"
        "from nnunet_mlx.runtime import import_mlx\n"
        f"if {accepted!r}:\n"
        "    mx, _ = import_mlx()\n"
        "    assert mx is not None\n"
        "else:\n"
        "    try:\n"
        "        import_mlx()\n"
        "    except ContractError as err:\n"
        "        assert '>=0.32.5,<0.33' in str(err), str(err)\n"
        "    else:\n"
        "        raise AssertionError('expected ContractError')\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", probe],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr


@pytest.mark.host
def test_readiness_reports_missing_mlx(monkeypatch: pytest.MonkeyPatch) -> None:
    """readiness() reports a missing mlx package without importing MLX."""

    def missing(_name: str) -> str:
        raise PackageNotFoundError("mlx")

    monkeypatch.setattr(medmlx, "version", missing)
    status = medmlx.readiness()
    assert status["ready"] is False
    assert isinstance(status["reason"], str)
    assert "none" in status["reason"]
    assert ">=0.32.5,<0.33" in status["reason"]


@pytest.mark.host
def test_runner_accepts_uppercase_nifti_suffixes(tmp_path: Path) -> None:
    """Uppercase .NII and .NII.GZ pass NIfTI input validation before loading weights."""
    missing_weights = tmp_path / "missing_weights"
    for suffix in (".NII", ".NII.GZ"):
        scan = tmp_path / f"CASE{suffix}"
        scan.write_bytes(b"placeholder")
        with pytest.raises(AssetNotReadyError, match="does not exist"):
            medmlx.run(
                weights_path=missing_weights,
                image_paths=[scan],
                output_dir=tmp_path / f"out_{suffix.strip('.')}",
            )
    bad = tmp_path / "CASE.TXT"
    bad.write_bytes(b"placeholder")
    with pytest.raises(InvalidInputError, match=r"must be a NIfTI image"):
        medmlx.run(
            weights_path=missing_weights,
            image_paths=[bad],
            output_dir=tmp_path / "out_bad",
        )


@pytest.mark.host
def test_siam_rejects_source_fp32_and_bad_nifti_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject source-fp32 upfront and report corrupt/singular NIfTI inputs as InvalidInputError."""

    def unexpected_weights(*_args: object, **_kwargs: object) -> Path:
        raise AssertionError("resolved weights before validating request/input")

    monkeypatch.setattr(siam, "model_folder", unexpected_weights)
    with pytest.raises(InvalidInputError, match="unsupported precision"):
        siam.load_model(precision="source-fp32")

    valid = tmp_path / "valid.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((4, 4, 4), dtype=np.float32), INPUT_AFFINE), valid)
    with pytest.raises(InvalidInputError, match="unsupported precision"):
        siam.run(image_path=valid, output_dir=tmp_path / "out_fp32", precision="source-fp32")

    corrupt = tmp_path / "corrupt.nii.gz"
    corrupt.write_bytes(b"not-a-nifti")
    with pytest.raises(InvalidInputError, match="Cannot read NIfTI"):
        siam.run(image_path=corrupt, output_dir=tmp_path / "out_corrupt")

    singular_affine = np.array(
        [[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    )
    singular = tmp_path / "singular.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((4, 4, 4), dtype=np.float32), singular_affine), singular)
    with pytest.raises(InvalidInputError, match="singular"):
        siam.run(image_path=singular, output_dir=tmp_path / "out_singular")


@pytest.mark.host
def test_medmlx_validates_checkpoint_name_file_ending_and_predictor_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validate checkpoint_name, validate NIfTI file_ending early, and map predictor errors."""
    from types import SimpleNamespace

    from nnunet_mlx.errors import ContractError

    nii = tmp_path / "case.nii.gz"
    nii.write_bytes(b"placeholder")

    def fail_weights() -> Path:
        raise AssertionError("resolved weights_path before validating checkpoint_name")

    for index, bad_ckpt in enumerate(("", "sub/ckpt", "sub\\ckpt", ".", "..")):
        with pytest.raises(InvalidInputError, match="checkpoint_name"):
            medmlx.segment_case(
                weights_path=fail_weights,
                image_paths=[nii],
                output_dir=tmp_path / f"seg_{index}",
                checkpoint_name=bad_ckpt,
            )
        with pytest.raises(InvalidInputError, match="checkpoint_name"):
            medmlx.load_model(weights_path=fail_weights, checkpoint_name=bad_ckpt)

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "plans.json").write_text("{}", encoding="utf-8")
    (model_dir / "dataset.json").write_text(
        json.dumps({"labels": {"background": 0, "lesion": 1}, "file_ending": ".mha"}),
        encoding="utf-8",
    )

    def fail_bundle(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("loaded bundle before validating dataset file_ending")

    monkeypatch.setattr("nnunet_mlx.model.folder.load_model_bundle", fail_bundle)
    with pytest.raises(AssetNotReadyError, match="NIfTI"):
        medmlx.load_model(weights_path=model_dir)

    (model_dir / "dataset.json").write_text(
        json.dumps({"labels": {"background": 0, "lesion": 1}, "file_ending": ".NII.GZ"}),
        encoding="utf-8",
    )
    def fake_folds(*_args: object, **_kwargs: object) -> tuple[int, ...]:
        return (0,)

    def fake_config(*_args: object, **_kwargs: object) -> str:
        return "3d_fullres"

    def fake_bundle(*_args: object, **_kwargs: object) -> object:
        return object()

    def fake_runtime_info() -> dict[str, object]:
        return {}

    def fake_import_mlx() -> tuple[SimpleNamespace, None]:
        return SimpleNamespace(reset_peak_memory=lambda: None), None

    monkeypatch.setattr("nnunet_mlx.model.folder.auto_detect_folds", fake_folds)
    monkeypatch.setattr("nnunet_mlx.model.folder.detect_configuration", fake_config)
    monkeypatch.setattr("nnunet_mlx.model.folder.load_model_bundle", fake_bundle)
    monkeypatch.setattr("nnunet_mlx.runtime.runtime_info", fake_runtime_info)
    monkeypatch.setattr("nnunet_mlx.runtime.import_mlx", fake_import_mlx)

    def broken_predictor(*_args: object, **_kwargs: object) -> object:
        raise ContractError("predictor exploded")

    monkeypatch.setattr("nnunet_mlx.prediction.pipeline.ModelFolderPredictor", broken_predictor)
    with pytest.raises(ModelExecutionError, match="predictor exploded"):
        medmlx.load_model(weights_path=model_dir)


@pytest.mark.metal
def test_loaded_model_scopes_source_signature_to_selected_folds(
    case: tuple[Path, Path], tmp_path: Path,
) -> None:
    """Edits to unselected folds do not invalidate a loaded single-fold NnUNetModel."""
    folder, source = case
    prepared = medmlx.load_model(weights_path=str(folder), folds=[0])
    try:
        unselected = folder / "fold_1" / "checkpoint_final" / "weights.safetensors"
        assert unselected.is_file()
        unselected.write_bytes(b"unselected-fold-edit")
        ok = prepared.run(image_paths=[str(source)], output_dir=str(tmp_path / "selected_ok"))
        assert Path(ok["outputs"]["mask"]).is_file()

        selected = folder / "fold_0" / "checkpoint_final" / "weights.safetensors"
        selected.touch()
        with pytest.raises(AssetNotReadyError, match="changed"):
            prepared.run(image_paths=[str(source)], output_dir=str(tmp_path / "selected_stale"))
    finally:
        prepared.close()


@pytest.mark.host
@pytest.mark.parametrize("step", [0.0, -1.0, 1.01, float("inf"), float("nan")])
def test_liver_preflight_rejects_invalid_steps(step: float) -> None:
    """A valid patch size must not hide invalid sliding-window settings."""
    with pytest.raises(InvalidInputError, match="step_fraction"):
        liver.validate_arguments(patch_size=128, precision="fast-fp32", step_fraction=step)


@pytest.mark.host
def test_folder_validate_arguments_rejects_invalid_checkpoint_name() -> None:
    """Reject empty or invalid checkpoint_name in folder and shared preflight validation."""
    folder_runner.validate_arguments(image_path="scan.nii.gz", image_paths=None)
    folder_runner.validate_arguments(
        image_path="scan.nii.gz", image_paths=None, checkpoint_name="checkpoint_best"
    )
    medmlx.validate_arguments(checkpoint_name="checkpoint_best")
    for bad_ckpt in ("", "sub/ckpt", "sub\\ckpt", ".", "..", "bad\x00ckpt", None):
        with pytest.raises(InvalidInputError, match="checkpoint_name"):
            folder_runner.validate_arguments(
                image_path="scan.nii.gz", image_paths=None, checkpoint_name=bad_ckpt
            )
        with pytest.raises(InvalidInputError, match="checkpoint_name"):
            medmlx.validate_arguments(checkpoint_name=bad_ckpt)
