"""Native training through raw preparation, checkpoint resume and prediction."""

from __future__ import annotations

import json
import math
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from nibabel.nifti1 import Nifti1Image
from nnunet_reference.arrays import host_array

from nnunet_mlx.cli import main
from nnunet_mlx.contracts import parse_mapping, parse_number, parse_sequence
from nnunet_mlx.errors import ContractError
from nnunet_mlx.plans import read_json_object
from nnunet_mlx.runtime import import_mlx
from nnunet_mlx.training.data import PreparedDataset

if TYPE_CHECKING:
    from mlx.core import array

    from nnunet_mlx.model.topology import PlainConvUNetSpec


@pytest.mark.metal
def test_scheduled_training_resumes_and_keeps_best_validation_checkpoint(tmp_path: Path) -> None:
    from nnunet_mlx.training.runner import TrainingOverrides, train_model

    raw = tmp_path / "dataset"
    _write_dataset(raw)
    prepared, resumed = (tmp_path / name for name in ("prepared", "resumed"))
    assert main(["prepare-training", str(raw), str(prepared), "--patch-size", "16x16x16"]) == 0
    settings: TrainingOverrides = {
        "steps_per_epoch": 8,
        "validate_every": 1,
        "cosine_lr": True,
        "focus_label": 1,
        "spatial_augment": True,
        "recompute_stages": 1,
    }

    def interrupt(_: object) -> None:
        with pytest.raises(ContractError, match="a training process is already using"):
            train_model(prepared, resumed, resume=True)
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        train_model(prepared, resumed, epochs=3, options=settings, progress=interrupt)
    mx, _ = import_mlx()
    fold = resumed / "fold_0"
    # Recover selection if the best alias was lost after the epoch was saved.
    (fold / "checkpoint_best").unlink()
    for completed in (8, 24):
        if completed == 24:
            train_model(prepared, resumed, resume=True)
        state = mx.load(fold / "training.safetensors", format="safetensors")
        # One warmup update, followed by 23 cosine updates on the original horizon.
        phase = (completed - 2) / 23
        expected_rate = 5e-5 + 0.5 * (1e-3 - 5e-5) * (1 + math.cos(math.pi * phase))
        np.testing.assert_array_equal(host_array(state["optimizer.step"]), completed)
        np.testing.assert_allclose(
            host_array(state["optimizer.learning_rate"]), expected_rate, rtol=1e-5
        )

    score_payload: object = json.loads((resumed / "metrics.json").read_text(encoding="utf-8"))
    history = [
        parse_mapping(record, name="epoch metrics")
        for record in parse_sequence(score_payload, name="history")
    ]
    best = max(history, key=lambda record: parse_number(record["validation_dice"], name="Dice"))
    selected = read_json_object(fold / "checkpoint_best/state.json")
    assert selected["current_epoch"] == best["epoch"]
    assert selected["inference_allowed_mirroring_axes"] == []

    # Completed runs can restore inference aliases from their committed history alone.
    (prepared / "cases").rename(tmp_path / "offline-cases")
    (fold / "checkpoint_best").unlink()
    (fold / "checkpoint_final").unlink()
    (resumed / "metrics.json").unlink()
    final = train_model(prepared, resumed, resume=True, epochs=3)
    assert read_json_object(final / "state.json")["current_epoch"] == 3
    assert read_json_object(fold / "checkpoint_best/state.json") == selected
    assert json.loads((resumed / "metrics.json").read_text(encoding="utf-8")) == score_payload


@pytest.mark.metal
def test_invalid_focus_can_retry_the_same_training_destination(tmp_path: Path) -> None:
    from nnunet_mlx import prepare_training_data, train_model

    raw = tmp_path / "dataset"
    _write_dataset(raw)
    dataset_path = raw / "dataset.json"
    dataset = read_json_object(dataset_path)
    dataset["labels"] = {"background": 0, "ellipsoid": 1, "lesion": 2}
    dataset_path.write_text(json.dumps(dataset), encoding="utf-8")
    prepared = prepare_training_data(raw, tmp_path / "prepared", patch_size=(16, 16, 16))
    output = tmp_path / "model"
    with pytest.raises(ContractError, match="focus label is absent"):
        train_model(prepared, output, epochs=1, options={"steps_per_epoch": 1, "focus_label": 2})
    final = train_model(
        prepared, output, epochs=1, options={"steps_per_epoch": 1, "focus_label": 1},
    )
    assert read_json_object(final / "state.json")["current_epoch"] == 1


@pytest.mark.metal
def test_native_training_resume_and_nifti_prediction(tmp_path: Path) -> None:
    raw = tmp_path / "dataset"
    _write_dataset(raw)
    prepared = tmp_path / "prepared"
    run = tmp_path / "resumed"
    direct = tmp_path / "direct"
    assert main(["prepare-training", str(raw), str(prepared), "--patch-size", "16x16x16"]) == 0
    args = ["--steps-per-epoch", "8", "--no-augment", "--precision", "bfloat16", "--recompute"]
    assert main(["train", str(prepared), str(run), "--epochs", "1", *args]) == 0
    saved = parse_mapping(read_json_object(run / "training.json")["settings"], name="settings")
    assert saved["balanced_ce"] is True
    assert main(["train", str(prepared), str(run), "--resume", "--epochs", "2"]) == 0
    assert main(["train", str(prepared), str(direct), "--epochs", "2", *args]) == 0

    mx, _ = import_mlx()
    relative = "fold_0/checkpoint_final/weights.safetensors"
    first = mx.load(run / "fold_0/checkpoint_epoch_1/weights.safetensors", format="safetensors")
    resumed = mx.load(run / relative, format="safetensors")
    uninterrupted = mx.load(direct / relative, format="safetensors")
    # Weights must change, and restoring the optimizer and
    # epoch-local sample stream must agree with an uninterrupted run.
    assert any(
        not np.array_equal(host_array(first[key]), host_array(v)) for key, v in resumed.items()
    )
    for key, weights in resumed.items():
        assert weights.dtype == mx.float32
        np.testing.assert_allclose(
            host_array(weights),
            host_array(uninterrupted[key]),
            rtol=3e-3,
            atol=5e-6,
        )

    records: object = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    final = parse_mapping(parse_sequence(records, name="metrics")[-1], name="final metrics")
    assert final["epoch"] == 2
    assert parse_number(final.get("validation_dice"), name="Dice") > 0.8

    (case,) = PreparedDataset.load(prepared).split.val
    prediction = tmp_path / "prediction"
    assert (
        main(
            [
                "model",
                "predict",
                "--model-folder",
                str(run),
                "--disable-mirroring",
                "--input",
                str(raw / "imagesTr" / f"{case}_0000.nii.gz"),
                "--output-prefix",
                str(prediction),
            ]
        )
        == 0
    )
    actual = Nifti1Image.from_filename(str(prediction.with_suffix(".nii.gz")))
    expected = Nifti1Image.from_filename(str(raw / "labelsTr" / f"{case}.nii.gz"))
    assert actual.affine is not None and expected.affine is not None
    np.testing.assert_allclose(actual.affine, expected.affine)
    mask = np.asarray(actual.dataobj, dtype=np.uint8) == 1
    truth = np.asarray(expected.dataobj, dtype=np.uint8) == 1
    assert mask.shape == truth.shape
    assert 2 * np.count_nonzero(mask & truth) / (mask.sum() + truth.sum()) > 0.8


@pytest.mark.metal
@pytest.mark.parametrize(
    ("role", "invalid"), [("train", -3), ("train", 2), ("val", -3), ("val", 2)],
)
def test_resume_rejects_invalid_prepared_labels_and_preserves_last_good_epoch(
    tmp_path: Path, role: str, invalid: int,
) -> None:
    from nnunet_mlx import prepare_training_data, train_model

    raw, model = tmp_path / "raw", tmp_path / "model"
    _write_dataset(raw)
    data = prepare_training_data(raw, tmp_path / "prepared", patch_size=(16, 16, 16))
    final = train_model(data, model, epochs=1, options={
        "steps_per_epoch": 8, "seed": 731, "focus_label": 1, "validate_every": 1,
        "precision": "bfloat16", "spatial_augment": True, "recompute_stages": 1,
    })
    fold = final.parent
    snapshot = fold / "checkpoint_epoch_1"
    watched = (fold / "training.safetensors", model / "metrics.json",
               snapshot / "state.json", snapshot / "weights.safetensors")
    before = {path: path.read_bytes() for path in watched}

    cases = data.split.train if role == "train" else data.split.val
    originals: dict[Path, bytes] = {}
    for case in cases:
        labels = data.folder / "cases" / case / "labels.npy"
        originals[labels] = labels.read_bytes()
        targets = np.load(labels, allow_pickle=False).astype(np.int16)
        location = tuple(size // 2 for size in targets.shape)
        if role == "train":
            # Use background in the overlap of every possible crop. Changing a foreground
            # voxel would also invalidate its coordinate cache, masking the label check.
            overlap = tuple(
                (max(0, size - width), min(size, width))
                for size, width in zip(
                    targets.shape, data.plans.configuration.patch_size, strict=True,
                )
            )
            assert all(start < stop for start, stop in overlap)
            location = tuple(start for start, _ in overlap)
            assert targets[location] == 0
        targets[location] = invalid
        np.save(labels, targets, allow_pickle=False)

    with pytest.raises(ContractError, match=r"prepared labels .* absent from dataset\.json"):
        train_model(data, model, resume=True, epochs=2)
    assert not (fold / "checkpoint_epoch_2").exists()
    assert (fold / "checkpoint_best").resolve() == final.resolve() == snapshot
    assert {path: path.read_bytes() for path in watched} == before
    for labels, original in originals.items():
        labels.write_bytes(original)
    assert read_json_object(
        train_model(data, model, resume=True, epochs=2) / "state.json"
    )["current_epoch"] == 2


@pytest.mark.metal
def test_native_training_allows_declared_ignore_label_in_prepared_cache(tmp_path: Path) -> None:
    from nnunet_mlx import prepare_training_data, train_model

    raw = tmp_path / "raw"
    _write_dataset(raw)
    dataset_file = raw / "dataset.json"
    dataset = read_json_object(dataset_file)
    dataset["labels"] = {"background": 0, "ellipsoid": 1, "ignore": 2}
    dataset_file.write_text(json.dumps(dataset), encoding="utf-8")
    nibabel = import_module("nibabel")
    for label_file in (raw / "labelsTr").glob("*.nii.gz"):
        image = Nifti1Image.from_filename(str(label_file))
        target = np.asarray(image.dataobj, dtype=np.uint8).copy()
        target[9, 10, 10] = 2
        nibabel.save(Nifti1Image(target, image.affine), label_file)
    data = prepare_training_data(raw, tmp_path / "prepared", patch_size=(16, 16, 16))
    for case in (*data.split.train, *data.split.val):
        _, labels = data.arrays(case)
        assert {int(label) for label in np.unique(labels)} == {0, 1, 2}
    final = train_model(data, tmp_path / "run", epochs=1, options={"steps_per_epoch": 2})
    assert read_json_object(final / "state.json")["current_epoch"] == 1


@pytest.mark.host
@pytest.mark.parametrize("malformed", ["text", "archive", "truncated_archive", "empty_spatial"])
def test_prepared_arrays_reject_malformed_numpy_cache(tmp_path: Path, malformed: str) -> None:
    from nnunet_mlx import prepare_training_data

    raw = tmp_path / "raw"
    _write_dataset(raw)
    data = prepare_training_data(raw, tmp_path / "prepared", patch_size=(16, 16, 16))
    case = data.split.train[0]
    folder = data.folder / "cases" / case
    image, labels = data.arrays(case)
    image_path = folder / "image.npy"
    if malformed == "text":
        image_path.write_bytes(b"not a NumPy file")
    elif malformed == "archive":
        with image_path.open("wb") as output:
            np.savez(output, arrays=np.zeros(1, dtype=np.float32), allow_pickle=False)
    elif malformed == "truncated_archive":
        image_path.write_bytes(b"PK\x03\x04truncated zip")
    else:
        np.save(image_path, np.empty((0, *image.shape[1:]), dtype=np.float32))
        np.save(folder / "labels.npy", np.empty((0, *labels.shape[1:]), dtype=np.uint8))
    with pytest.raises(ContractError, match=f"prepared .*{case}"):
        data.arrays(case)


@pytest.mark.metal
@pytest.mark.parametrize(("label", "slope"), [("other structure", 0.2), ("lesion", 0.5)])
def test_warm_start_checks_source_labels_and_topology(
    tmp_path: Path, label: str, slope: float,
) -> None:
    from nnunet_mlx import TrainingOverrides, prepare_training_data, train_model

    raw, original = tmp_path / "raw", tmp_path / "original"
    _write_dataset(raw)
    prepared = prepare_training_data(str(raw), str(tmp_path / "prepared"), patch_size=(16, 16, 16))
    options: TrainingOverrides = {"steps_per_epoch": 1, "cosine_lr": True}
    checkpoint = train_model(prepared, original, epochs=1, options=options)
    mx, _ = import_mlx()
    source_weights = checkpoint / "weights.safetensors"
    weights = mx.load(source_weights, format="safetensors")
    half = tmp_path / "half.safetensors"
    mx.save_safetensors(half, {key: array.astype(mx.float16) for key, array in weights.items()})
    half.replace(source_weights)

    warm = tmp_path / "warm"
    train_model(prepared, warm, epochs=1, options=options, initialize_from=checkpoint)
    train_model(str(prepared.folder), str(warm), epochs=2, resume=True)
    arrays = mx.load(warm / "fold_0/training.safetensors", format="safetensors")
    assert arrays["optimizer.step"].item() == 2
    assert arrays["optimizer.learning_rate"].item() == pytest.approx(5e-5)

    dataset_path = original / "dataset.json"
    dataset = read_json_object(dataset_path)
    changed = dataset | {"labels": {"background": 0, label: 1}}
    dataset_path.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(ContractError, match="labels do not match"):
        train_model(prepared, tmp_path / "bad-labels", epochs=1, initialize_from=checkpoint)
    dataset_path.write_text(json.dumps(dataset), encoding="utf-8")

    plans_path = original / "plans.json"
    plans = read_json_object(plans_path)
    configs = parse_mapping(plans["configurations"], name="configurations")
    config = parse_mapping(configs["3d_fullres"], name="configuration")
    arch = parse_mapping(config["architecture"], name="architecture")
    kwargs = parse_mapping(arch["arch_kwargs"], name="architecture keyword arguments")
    kwargs["nonlin_kwargs"] = {"negative_slope": slope}
    arch["arch_kwargs"] = kwargs
    config["architecture"] = arch
    configs["3d_fullres"] = config
    plans["configurations"] = configs
    plans_path.write_text(json.dumps(plans), encoding="utf-8")
    source_weights.write_bytes(b"invalid checkpoint weights")
    with pytest.raises(ContractError, match="topology does not match"):
        train_model(prepared, tmp_path / "bad-topology", epochs=1, initialize_from=checkpoint)


@pytest.mark.metal
@pytest.mark.parametrize("balanced", (False, True))
@settings(max_examples=12, deadline=None, derandomize=True)
@given(foreground=st.tuples(*(st.integers(1, 15) for _ in range(4))))
def test_dice_respects_patch_grouping_and_ce_class_weights(
    foreground: tuple[int, int, int, int], balanced: bool,
) -> None:
    """Match the binary soft-Dice and class-weighted CE formulas for uneven groups."""
    from nnunet_mlx.data.labels import parse_dataset_label_semantics
    from nnunet_mlx.training.step import segmentation_loss

    mx, _ = import_mlx()
    semantics = parse_dataset_label_semantics({"labels": {"background": 0, "target": 1}})
    p0, p1, p2, p3 = (value / 16 for value in foreground)
    probabilities = np.array((p0, p1, p2, p3), dtype=np.float32).reshape(2, 1, 2)
    logits = mx.log(mx.array(np.stack((1 - probabilities, probabilities), axis=-1)))
    labels = mx.array([[[0, 1]], [[1, 1]]])
    weight = 1 / math.sqrt(3) if balanced else 1
    ce = -(math.log(1 - p0) + weight * math.log(p1 * p2 * p3)) / (1 + 3 * weight)
    pooled = 1 - 2 * (p1 + p2 + p3) / (p0 + p1 + p2 + p3 + 3)
    per_patch = 1 - p1 / (p0 + p1 + 1) - (p2 + p3) / (p2 + p3 + 2)
    for batch_dice, expected in ((True, pooled), (False, per_patch)):
        loss = segmentation_loss(semantics, batch_dice=batch_dice, balanced_ce=balanced)
        assert loss(logits, labels).item() == pytest.approx(ce + expected)


@pytest.mark.metal
@pytest.mark.parametrize("balanced_ce", [False, True])
@pytest.mark.parametrize("batch_dice", [False, True])
def test_class_loss_is_invariant_to_common_logit_offsets(
    balanced_ce: bool, batch_dice: bool,
) -> None:
    from mlx.core import grad

    from nnunet_mlx.data.labels import parse_dataset_label_semantics
    from nnunet_mlx.training.step import segmentation_loss

    mx, _ = import_mlx()
    semantics = parse_dataset_label_semantics({
        "labels": {"background": 0, "organ": 1, "lesion": 2, "ignore": 3},
    })
    targets = mx.array([[0, 1, 1, 2, -1], [0, 0, 1, -1, -1]], dtype=mx.int32)
    offsets = mx.array([[[2**26]], [[-(2**26)]]], dtype=mx.float32)
    logits = mx.zeros((2, 5, 3), dtype=mx.float32)
    loss = segmentation_loss(semantics, batch_dice=batch_dice, balanced_ce=balanced_ce)

    def objective(scores: array) -> array:
        return loss(scores, targets)

    shifted_logits = logits + offsets
    centered_loss, shifted_loss = objective(logits), objective(shifted_logits)
    derivative = grad(objective)
    centered_gradients, shifted_gradients = derivative(logits), derivative(shifted_logits)
    mx.eval(centered_loss, centered_gradients, shifted_loss, shifted_gradients)
    np.testing.assert_allclose(host_array(shifted_loss), host_array(centered_loss), atol=1e-7)
    np.testing.assert_allclose(
        host_array(shifted_gradients).astype(np.float32),
        host_array(centered_gradients).astype(np.float32),
        atol=1e-7,
    )


@pytest.mark.metal
@pytest.mark.parametrize("regions", [False, True])
def test_segmentation_loss_masks_ignored_voxels(regions: bool) -> None:
    from mlx.core import grad

    from nnunet_mlx.data.labels import parse_dataset_label_semantics
    from nnunet_mlx.training.step import segmentation_loss

    mx, _ = import_mlx()
    metadata: dict[str, object] = {
        "labels": {"background": 0, "outer": [1, 2] if regions else 1, "core": 2, "ignore": 3},
    }
    if regions:
        metadata["regions_class_order"] = [1, 2]
    semantics = parse_dataset_label_semantics(metadata)
    loss = segmentation_loss(semantics)
    targets = mx.array([0, 1, 1, 2, -1], dtype=mx.int32)
    logits = mx.zeros((5, semantics.output_channels), dtype=mx.float32)

    def objective(scores: array) -> array:
        return loss(scores, targets)

    value = objective(logits)
    gradients = grad(objective)(logits)
    mx.eval(value, gradients)
    if regions:
        expected = math.log(2) + 1 - (3 / 5 + 1 / 3) / 2
    else:
        expected = math.log(3) + 1 - ((4 / 3) / (4 / 3 + 2) + (2 / 3) / (4 / 3 + 1)) / 2
    np.testing.assert_allclose(host_array(value), expected, rtol=1e-6)
    derivative = host_array(gradients)
    assert np.isfinite(derivative).all()
    assert np.any(derivative[:-1])
    np.testing.assert_array_equal(derivative[-1], np.zeros(semantics.output_channels))


def _write_dataset(folder: Path) -> None:
    (folder / "imagesTr").mkdir(parents=True)
    (folder / "labelsTr").mkdir()
    (folder / "dataset.json").write_text(
        json.dumps(
            {
                "channel_names": {"0": "MRI"},
                "labels": {"background": 0, "ellipsoid": 1},
                "file_ending": ".nii.gz",
            }
        ),
        encoding="utf-8",
    )
    shape = (18, 20, 20)
    x, y, z = np.indices(shape)
    affine = np.diag([2.0, 1.0, 1.0, 1.0])
    rng = np.random.default_rng(8)
    nibabel = import_module("nibabel")
    for index in range(4):
        label = (
            ((x - 8 - index % 2) / 3.5) ** 2 + ((y - 9) / 5) ** 2 + ((z - 9) / 4) ** 2 < 1
        ).astype(np.uint8)
        signal = (0.2 + rng.normal(0.0, 0.025, shape) + 1.5 * label).astype(np.float32)
        nibabel.save(Nifti1Image(signal, affine), folder / "imagesTr" / f"case{index}_0000.nii.gz")
        nibabel.save(Nifti1Image(label, affine), folder / "labelsTr" / f"case{index}.nii.gz")


@pytest.mark.metal
def test_hosted_folder_train_stop_resume_warm_start_and_predict(tmp_path: Path) -> None:
    """Train, stop after epoch 1, resume to epoch 2, warm-start, and segment via ``nnunet``."""
    from medmlx_core.errors import InvalidInputError

    from nnunet_mlx.named_models import folder as nnunet_folder

    raw = tmp_path / "raw"
    _write_dataset(raw)
    model_dir = tmp_path / "run" / "model"
    work_dir = tmp_path / "run" / "work"
    split: dict[str, object] = {
        "mode": "explicit",
        "training_case_ids": ["case0", "case1", "case2"],
        "validation_case_ids": ["case3"],
    }

    def noop(**_fields: object) -> None:
        pass

    with pytest.raises(InvalidInputError, match="device='mlx'"):
        nnunet_folder.train(
            dataset_dir=raw,
            model_dir=model_dir,
            work_dir=work_dir,
            device="cpu",
            split=split,
            epochs=1,
            progress=noop,
            stop_requested=lambda: False,
        )

    reports: list[dict[str, object]] = []
    should_stop = False

    def record_progress(**fields: object) -> None:
        nonlocal should_stop
        reports.append(dict(fields))
        if fields.get("epoch") == 1:
            should_stop = True

    stopped = nnunet_folder.train(
        dataset_dir=raw,
        model_dir=model_dir,
        work_dir=work_dir,
        device="mlx",
        split=split,
        epochs=2,
        progress=record_progress,
        stop_requested=lambda: should_stop,
        configuration="2d",
        steps_per_epoch=1,
        validate_every=1,
    )
    assert stopped["status"] == "stopped"
    assert stopped["folds"] == [0]
    assert stopped["epochs_completed"] == {"0": 1}
    assert any(row.get("stage") == "training" and row.get("epoch") == 1 for row in reports)
    # Exported checkpoints must be real directories, not symlinks into work_dir.
    final_dir = model_dir / "fold_0" / "checkpoint_final"
    assert final_dir.is_dir() and not final_dir.is_symlink()

    # Resume must reject changed training settings or configuration instead of ignoring them.
    from medmlx_core.errors import ModelExecutionError

    with pytest.raises(
        ModelExecutionError, match="resume cannot change training settings: learning_rate"
    ):
        nnunet_folder.train(
            dataset_dir=raw,
            model_dir=model_dir,
            work_dir=work_dir,
            device="mlx",
            split=split,
            epochs=2,
            progress=noop,
            stop_requested=lambda: False,
            resume=True,
            configuration="2d",
            learning_rate=5e-4,
            steps_per_epoch=1,
            validate_every=1,
        )
    with pytest.raises(ModelExecutionError, match="resume cannot change configuration"):
        nnunet_folder.train(
            dataset_dir=raw,
            model_dir=model_dir,
            work_dir=work_dir,
            device="mlx",
            split=split,
            epochs=2,
            progress=noop,
            stop_requested=lambda: False,
            resume=True,
            configuration="3d_fullres",
            steps_per_epoch=1,
            validate_every=1,
        )

    # Resume finishes epoch 2 without re-preparing the dataset, even with corrupt metrics.json.
    (work_dir / "run_fold_0" / "metrics.json").write_text("{corrupt", encoding="utf-8")
    resumed_reports: list[dict[str, object]] = []

    def record_resumed(**fields: object) -> None:
        resumed_reports.append(dict(fields))

    completed = nnunet_folder.train(
        dataset_dir=raw,
        model_dir=model_dir,
        work_dir=work_dir,
        device="mlx",
        split=split,
        epochs=2,
        progress=record_resumed,
        stop_requested=lambda: False,
        resume=True,
        configuration="2d",
        steps_per_epoch=1,
        validate_every=1,
    )
    assert completed["status"] == "completed"
    assert completed["epochs_completed"] == {"0": 2}
    assert any(row.get("stage") == "preparing" for row in resumed_reports)
    assert not any(row.get("stage") == "preprocessing" for row in resumed_reports)

    # Inference works directly on the exported MLX model_dir.
    prediction = nnunet_folder.run(
        weights_path=model_dir,
        image_path=raw / "imagesTr" / "case3_0000.nii.gz",
        output_dir=tmp_path / "pred",
        use_mirroring=False,
    )
    assert Path(prediction["outputs"]["mask"]).is_file()
    assert cast(dict[str, object], prediction["details"])["configuration"] == "2d"

    # Warm start accepts the trained model_dir directly.
    warm = nnunet_folder.train(
        dataset_dir=raw,
        model_dir=tmp_path / "warm" / "model",
        work_dir=tmp_path / "warm" / "work",
        device="mlx",
        split=split,
        epochs=1,
        progress=noop,
        stop_requested=lambda: False,
        initial_model_path=model_dir,
        configuration="2d",
        steps_per_epoch=1,
        validate_every=1,
    )
    assert warm["status"] == "completed"
    assert warm["epochs_completed"] == {"0": 1}


@pytest.mark.metal
def test_hosted_multifold_ct_training_isolates_fold_stats_and_runs_ensemble(
    tmp_path: Path,
) -> None:
    """Multi-fold CT training keeps per-fold intensity fits leak-free and runnable."""
    from nnunet_mlx.model.folder import load_model_bundle
    from nnunet_mlx.named_models import folder as nnunet_folder
    from nnunet_mlx.prediction.pipeline import ModelFolderPredictor

    raw = tmp_path / "raw"
    (raw / "imagesTr").mkdir(parents=True)
    (raw / "labelsTr").mkdir()
    (raw / "dataset.json").write_text(
        json.dumps(
            {
                "channel_names": {"0": "CT"},
                "labels": {"background": 0, "lesion": 1},
                "file_ending": ".nii.gz",
            }
        ),
        encoding="utf-8",
    )
    (raw / "splits_final.json").write_text(
        json.dumps([
            {"train": ["case0", "case1"], "val": ["case2", "case3"]},
            {"train": ["case2", "case3"], "val": ["case0", "case1"]},
        ]),
        encoding="utf-8",
    )
    shape = (16, 16, 16)
    affine = np.eye(4)
    nibabel = import_module("nibabel")
    for case, intensity in (("case0", 100.0), ("case1", 200.0), ("case2", 600.0), ("case3", 800.0)):
        image = np.full(shape, -1000.0, dtype=np.float32)
        target = np.zeros(shape, dtype=np.uint8)
        image[4:10] = intensity
        target[4:10] = 1
        nibabel.save(Nifti1Image(image, affine), raw / "imagesTr" / f"{case}_0000.nii.gz")
        nibabel.save(Nifti1Image(target, affine), raw / "labelsTr" / f"{case}.nii.gz")

    model_dir = tmp_path / "model"
    work_dir = tmp_path / "work"

    def noop(**_fields: object) -> None:
        pass

    result = nnunet_folder.train(
        dataset_dir=raw,
        model_dir=model_dir,
        work_dir=work_dir,
        device="mlx",
        split={"folds": [0, 1]},
        epochs=1,
        progress=noop,
        stop_requested=lambda: False,
        configuration="3d_fullres",
        steps_per_epoch=1,
        validate_every=1,
    )
    assert result["status"] == "completed"
    assert result["folds"] == [0, 1]

    expected_fold0 = {
        "0": {"mean": 150.0, "std": 50.0, "percentile_00_5": 100.0, "percentile_99_5": 200.0}
    }
    expected_fold1 = {
        "0": {"mean": 700.0, "std": 100.0, "percentile_00_5": 600.0, "percentile_99_5": 800.0}
    }
    assert read_json_object(work_dir / "prepared_fold_0/plans.json")[
        "foreground_intensity_properties_per_channel"
    ] == expected_fold0
    assert read_json_object(work_dir / "prepared_fold_1/plans.json")[
        "foreground_intensity_properties_per_channel"
    ] == expected_fold1
    assert read_json_object(model_dir / "fold_0/plans.json")[
        "foreground_intensity_properties_per_channel"
    ] == expected_fold0
    assert read_json_object(model_dir / "fold_1/plans.json")[
        "foreground_intensity_properties_per_channel"
    ] == expected_fold1

    bundle = load_model_bundle(model_dir)
    assert len(bundle.fold_plans) == 2
    assert bundle.fold_plans[0].intensity_properties == expected_fold0
    assert bundle.fold_plans[1].intensity_properties == expected_fold1

    test_img = raw / "imagesTr" / "case0_0000.nii.gz"
    ensemble = nnunet_folder.run(
        weights_path=model_dir,
        image_path=test_img,
        output_dir=tmp_path / "pred-ensemble",
        use_mirroring=False,
    )
    assert Path(ensemble["outputs"]["mask"]).is_file()
    fold1_only = nnunet_folder.run(
        weights_path=model_dir,
        image_path=test_img,
        output_dir=tmp_path / "pred-fold1",
        folds=[1],
        use_mirroring=False,
    )
    assert Path(fold1_only["outputs"]["mask"]).is_file()

    nifti_pred = ModelFolderPredictor(bundle).predict_nifti(
        Nifti1Image.from_filename(str(test_img))
    )
    assert nifti_pred.shape == shape
    folder_out = tmp_path / "pred-folder"
    folder_res = ModelFolderPredictor(bundle).predict_folder(raw / "imagesTr", folder_out)
    assert len(folder_res.predictions) == 4


@pytest.mark.metal
def test_resume_bounds_enforce_completed_epoch_limits(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """Reject invalid epoch targets and changed settings across resume bounds."""
    import shutil

    from nnunet_mlx import prepare_training_data, train_model

    root = tmp_path_factory.mktemp("resume-bounds")
    raw = root / "raw"
    _write_dataset(raw)
    prepared = prepare_training_data(raw, root / "prepared", patch_size=(16, 16, 16))
    baseline = root / "baseline"
    train_model(prepared, baseline, epochs=2, options={"steps_per_epoch": 1, "validate_every": 2})

    def check_bounds(target: int, stop_immediately: bool, change_lr: bool) -> None:
        run = root / f"case-{target}-{int(stop_immediately)}-{int(change_lr)}"
        if run.exists():
            shutil.rmtree(run)
        shutil.copytree(baseline, run, symlinks=True)

        if change_lr:
            with pytest.raises(ContractError, match="cannot change training settings"):
                train_model(
                    prepared, run, epochs=target, resume=True, options={"learning_rate": 5e-4},
                )
            return
        if target < 1:
            with pytest.raises(ContractError, match="must be positive"):
                train_model(prepared, run, epochs=target, resume=True)
            return
        if target < 2:
            with pytest.raises(ContractError, match="already completed 2 epochs"):
                train_model(prepared, run, epochs=target, resume=True)
            return

        final = train_model(
            prepared,
            run,
            epochs=target,
            resume=True,
            stop_requested=(lambda: True) if stop_immediately else None,
        )
        expected_epochs = 2 if (target == 2 or stop_immediately) else target
        assert read_json_object(final / "state.json")["current_epoch"] == expected_epochs
        metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
        assert len(metrics) == expected_epochs

    for target, stop_immediately, change_lr in (
        (0, False, False),
        (1, False, False),
        (2, False, False),
        (2, True, False),
        (3, False, False),
        (3, True, False),
        (3, False, True),
    ):
        check_bounds(target, stop_immediately, change_lr)


@pytest.mark.metal
@pytest.mark.parametrize("compile_step", [False, True])
def test_bfloat16_recompute_preserves_fp32_master_weights_and_matches_eager(
    tiny_two_class_spec: PlainConvUNetSpec, compile_step: bool,
) -> None:
    """BFloat16 checkpointing must restore FP32 master weights before optimizer updates."""
    from mlx.optimizers import AdamW
    from mlx.utils import tree_flatten

    from nnunet_mlx.data.labels import parse_dataset_label_semantics
    from nnunet_mlx.model.network import PlainConvUNet, configure_training_forward
    from nnunet_mlx.training.step import TrainingStep

    mx, _ = import_mlx()
    semantics = parse_dataset_label_semantics({"labels": {"background": 0, "target": 1}})
    rng = np.random.default_rng(19)
    images = rng.normal(size=(1, 8, 8, 8, 1)).astype(np.float32)
    labels = rng.integers(0, 2, size=(1, 8, 8, 8), dtype=np.int32)

    runs: dict[bool, tuple[list[float], dict[str, npt.NDArray[np.float32]]]] = {}
    mx.random.seed(11)
    baseline_model = PlainConvUNet(tiny_two_class_spec)
    initial_params = {
        key: np.asarray(host_array(value), dtype=np.float32).copy()
        for key, value in tree_flatten(baseline_model.trainable_parameters())
    }
    for recompute in (False, True):
        mx.random.seed(11)
        model = PlainConvUNet(tiny_two_class_spec)
        configure_training_forward(model, recompute=recompute)
        model.train()
        optimizer = AdamW(learning_rate=1e-5, weight_decay=1e-4, bias_correction=True)
        optimizer.init(model.trainable_parameters())
        step = TrainingStep(
            model, optimizer, semantics, precision="bfloat16", compile_step=compile_step,
        )
        losses: list[float] = []
        for _ in range(4):
            losses.append(step((images, labels)))
            assert all(
                value.dtype == mx.float32
                for _, value in tree_flatten(model.trainable_parameters())
            )
        runs[recompute] = (
            losses,
            {
                key: np.asarray(host_array(value), dtype=np.float32).copy()
                for key, value in tree_flatten(model.trainable_parameters())
            },
        )

    eager_losses, eager_params = runs[False]
    recomputed_losses, recomputed_params = runs[True]
    np.testing.assert_allclose(recomputed_losses, eager_losses, rtol=1e-6, atol=1e-7)
    for key, expected in eager_params.items():
        np.testing.assert_allclose(recomputed_params[key], expected, rtol=1e-6, atol=1e-7)
    # Confirm small FP32 master updates accumulated instead of being wiped by bf16 truncation.
    assert any(
        not np.array_equal(recomputed_params[key], initial_params[key]) for key in initial_params
    )


@pytest.mark.metal
@pytest.mark.parametrize(
    "mismatch", ["previous_stage", "transpose_forward", "normalization_schemes"]
)
def test_initialize_weights_rejects_incompatible_source_plans(
    tmp_path: Path, mismatch: str,
) -> None:
    """Reject cascade, transposed-axis, or differently normalized initialization checkpoints."""
    import shutil

    from nnunet_mlx import prepare_training_data, train_model

    raw, original, source = tmp_path / "raw", tmp_path / "original", tmp_path / "source"
    _write_dataset(raw)
    prepared = prepare_training_data(raw, tmp_path / "prepared", patch_size=(16, 16, 16))
    train_model(prepared, original, epochs=1, options={"steps_per_epoch": 1})
    shutil.copytree(original, source, symlinks=True)

    plans_path = source / "plans.json"
    plans = read_json_object(plans_path)
    configs = parse_mapping(plans["configurations"], name="configurations")
    config = parse_mapping(configs["3d_fullres"], name="configuration")
    if mismatch == "previous_stage":
        config["previous_stage"] = "3d_lowres"
        expected_error = "single-stage"
    elif mismatch == "transpose_forward":
        plans["transpose_forward"] = [2, 1, 0]
        plans["transpose_backward"] = [2, 1, 0]
        expected_error = "axis order"
    else:
        config["normalization_schemes"] = ["CTNormalization"]
        plans["foreground_intensity_properties_per_channel"] = {
            "0": {"mean": 0.0, "std": 1.0, "percentile_00_5": -1.0, "percentile_99_5": 1.0}
        }
        expected_error = "normalization schemes"
    configs["3d_fullres"] = config
    plans["configurations"] = configs
    plans_path.write_text(json.dumps(plans), encoding="utf-8")

    with pytest.raises(ContractError, match=expected_error):
        train_model(prepared, tmp_path / "warm", epochs=1, initialize_from=source)


@pytest.mark.metal
def test_cli_initialize_from_accepts_uppercase_safetensors_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """Allow checkpoint files on --initialize-from and detect .SAFETENSORS case-insensitively."""
    raw = tmp_path / "raw"
    _write_dataset(raw)
    prepared = tmp_path / "prepared"
    assert main(["prepare-training", str(raw), str(prepared), "--patch-size", "16x16x16"]) == 0
    model_dir = tmp_path / "source"
    (model_dir / "fold_0").mkdir(parents=True)
    shutil_target = model_dir / "fold_0" / "checkpoint_final.SAFETENSORS"
    shutil_target.write_bytes(b"not radnn")
    (model_dir / "dataset.json").write_bytes((raw / "dataset.json").read_bytes())
    (model_dir / "plans.json").write_bytes((prepared / "plans.json").read_bytes())

    assert (
        main(
            [
                "train",
                str(prepared),
                str(tmp_path / "warm"),
                "--epochs",
                "1",
                "--steps-per-epoch",
                "1",
                "--initialize-from",
                str(shutil_target),
            ]
        )
        == 1
    )
    stderr = capsys.readouterr().err
    assert "RadNN" in stderr
    assert "is a file" not in stderr


@pytest.mark.metal
@pytest.mark.parametrize("selected_scores", [
    ((0.90, 0.70), (0.99, 0.65), (0.30, 0.80)),
    ((0.90, None), (0.80, None)),
])
def test_hosted_folder_reports_per_label_best_and_skips_missing_best_epoch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    selected_scores: tuple[tuple[float | None, float | None], ...],
) -> None:
    """Report tuple per-output metrics, select best_label, and skip best_epoch when None."""
    from statistics import fmean

    from nnunet_mlx.named_models import folder as nnunet_folder
    from nnunet_mlx.training import validation
    from nnunet_mlx.training.validation import ValidationScore

    raw = tmp_path / "raw"
    _write_dataset(raw)
    dataset_file = raw / "dataset.json"
    dataset = read_json_object(dataset_file)
    dataset["labels"] = {"background": 0, "organ": 1, "lesion": 2}
    dataset_file.write_text(json.dumps(dataset), encoding="utf-8")

    trace = iter(selected_scores)

    def fixed_validation(_model: object, _data: object) -> ValidationScore:
        row = next(trace)
        measured = [value for value in row if value is not None]
        return ValidationScore(fmean(measured) if measured else None, row)

    monkeypatch.setattr(validation, "validate_cases", fixed_validation)

    reports: list[dict[str, object]] = []

    def record(**fields: object) -> None:
        reports.append(dict(fields))

    stale_best = tmp_path / "model" / "fold_0" / "checkpoint_best"
    stale_best.mkdir(parents=True)
    (stale_best / "earlier-run").touch()
    result = nnunet_folder.train(
        dataset_dir=raw,
        model_dir=tmp_path / "model",
        work_dir=tmp_path / "work",
        device="mlx",
        split={
            "mode": "explicit",
            "training_case_ids": ["case0", "case1", "case2"],
            "validation_case_ids": ["case3"],
        },
        epochs=len(selected_scores),
        progress=record,
        stop_requested=lambda: False,
        configuration="2d",
        steps_per_epoch=1,
        validate_every=1,
        best_label=2,
    )
    training_reports = [row for row in reports if row.get("stage") == "training"]
    details = parse_mapping(result["details"], name="details")
    folds = parse_mapping(details["folds"], name="folds")
    fold_summary = parse_mapping(folds["0"], name="fold 0")
    assert not (stale_best / "earlier-run").exists()

    if selected_scores[-1][1] is None:
        assert all("best" not in row for row in training_reports)
        assert "best_metrics" not in result
        assert "best_epoch" not in fold_summary
        assert "best_label_2_dice" not in fold_summary
        assert training_reports[0]["label_metrics"] == {"organ": {"dice": 0.9}}
    else:
        assert training_reports[0]["label_metrics"] == {
            "organ": {"dice": 0.9},
            "lesion": {"dice": 0.7},
        }
        assert training_reports[1]["best"] == {
            "name": "label_2_dice",
            "value": 0.7,
            "epoch": 1,
            "fold": 0,
        }
        assert training_reports[2]["best"] == {
            "name": "label_2_dice",
            "value": 0.8,
            "epoch": 3,
            "fold": 0,
        }
        assert result["best_metrics"] == {"label_2_dice": 0.8, "epoch": 3}
        assert fold_summary["best_epoch"] == 3
        assert fold_summary["best_label_2_dice"] == 0.8
        assert result["final_label_metrics"] == {
            "organ": {"dice": 0.3},
            "lesion": {"dice": 0.8},
        }


@pytest.mark.metal
def test_hosted_folder_resume_keeps_recorded_label_and_earlier_best(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Report the committed best when resume omits best_label and metrics.json is damaged."""
    from nnunet_mlx.named_models import folder as nnunet_folder
    from nnunet_mlx.training import validation
    from nnunet_mlx.training.validation import ValidationScore

    raw = tmp_path / "raw"
    _write_dataset(raw)
    dataset_file = raw / "dataset.json"
    dataset = read_json_object(dataset_file)
    dataset["labels"] = {"background": 0, "organ": 1, "lesion": 2}
    dataset_file.write_text(json.dumps(dataset), encoding="utf-8")
    trace = iter(((0.1, 0.7), (0.9, 0.6)))

    def next_score(_model: object, _data: object) -> ValidationScore:
        return ValidationScore(0.5, next(trace))

    monkeypatch.setattr(validation, "validate_cases", next_score)
    reports: list[dict[str, object]] = []

    def record(**fields: object) -> None:
        reports.append(dict(fields))

    def run(epochs: int, *, resume: bool, best_label: int | None) -> dict[str, object]:
        return nnunet_folder.train(
            dataset_dir=raw, model_dir=tmp_path / "model", work_dir=tmp_path / "work",
            device="mlx",
            split={
                "mode": "explicit",
                "training_case_ids": ["case0", "case1", "case2"],
                "validation_case_ids": ["case3"],
            },
            epochs=epochs, progress=record, stop_requested=lambda: False, resume=resume,
            configuration="2d", steps_per_epoch=1, validate_every=1, best_label=best_label,
        )

    run(1, resume=False, best_label=2)
    (tmp_path / "work" / "run_fold_0" / "metrics.json").write_text("{damaged", encoding="utf-8")
    reports.clear()
    result = run(2, resume=True, best_label=None)
    (resumed,) = (row for row in reports if row.get("stage") == "training")
    assert resumed["best"] == {"name": "label_2_dice", "value": 0.7, "epoch": 1, "fold": 0}
    assert result["best_metrics"] == {"label_2_dice": 0.7, "epoch": 1}


@pytest.mark.metal
def test_hosted_folder_resume_rejects_split_mismatch_and_restores_export_backup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Protect splits_final.json on split mismatch and restore checkpoints if replace fails."""
    from medmlx_core.errors import InvalidInputError

    from nnunet_mlx.named_models import folder as nnunet_folder

    raw = tmp_path / "raw"
    _write_dataset(raw)
    model_dir = tmp_path / "model"
    work_dir = tmp_path / "work"
    split: dict[str, object] = {
        "mode": "explicit",
        "training_case_ids": ["case0", "case1", "case2"],
        "validation_case_ids": ["case3"],
    }

    def noop(**_fields: object) -> None:
        pass

    stopped = nnunet_folder.train(
        dataset_dir=raw,
        model_dir=model_dir,
        work_dir=work_dir,
        device="mlx",
        split=split,
        epochs=1,
        progress=noop,
        stop_requested=lambda: False,
        configuration="2d",
        steps_per_epoch=1,
        validate_every=1,
    )
    assert stopped["epochs_completed"] == {"0": 1}

    splits_file = work_dir / "splits_final.json"
    original_splits = splits_file.read_text(encoding="utf-8")
    for resume, message in ((True, "explicit split"), (False, "already holds a prepared fold")):
        with pytest.raises(InvalidInputError, match=message):
            nnunet_folder.train(
                dataset_dir=raw,
                model_dir=model_dir,
                work_dir=work_dir,
                device="mlx",
                split={
                    "mode": "explicit",
                    "training_case_ids": ["case0", "case1"],
                    "validation_case_ids": ["case2", "case3"],
                },
                epochs=2,
                progress=noop,
                stop_requested=lambda: False,
                resume=resume,
                configuration="2d",
                steps_per_epoch=1,
                validate_every=1,
            )
    assert splits_file.read_text(encoding="utf-8") == original_splits

    exported_final = model_dir / "fold_0" / "checkpoint_final"
    before_state = (exported_final / "state.json").read_bytes()
    before_weights = (exported_final / "weights.safetensors").read_bytes()
    real_replace = Path.replace

    def fail_on_checkpoint_replace(self: Path, target: Path) -> Path:
        if target == exported_final and self.name == "checkpoint_final":
            raise OSError("simulated replace failure")
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", fail_on_checkpoint_replace)
    with pytest.raises(OSError, match="simulated replace failure"):
        nnunet_folder.train(
            dataset_dir=raw,
            model_dir=model_dir,
            work_dir=work_dir,
            device="mlx",
            split=split,
            epochs=2,
            progress=noop,
            stop_requested=lambda: False,
            resume=True,
            configuration="2d",
            steps_per_epoch=1,
            validate_every=1,
        )
    assert (exported_final / "state.json").read_bytes() == before_state
    assert (exported_final / "weights.safetensors").read_bytes() == before_weights
