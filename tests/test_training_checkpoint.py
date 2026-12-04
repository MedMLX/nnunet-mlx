"""Native training resume refuses damaged artifacts without publishing them."""

from __future__ import annotations

import json
import shutil
from collections.abc import Mapping
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest
from nibabel.nifti1 import Nifti1Image
from nnunet_reference.arrays import host_array

from nnunet_mlx.cli import main
from nnunet_mlx.contracts import parse_mapping, parse_sequence
from nnunet_mlx.plans import read_json_object
from nnunet_mlx.runtime import import_mlx

_EPOCH = 2


@pytest.fixture(scope="module")
def completed_training(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """Train two epochs on mock anatomy so valid older and current archives exist."""
    from nnunet_mlx import prepare_training_data, train_model

    root = tmp_path_factory.mktemp("native-training-checkpoint")
    raw = root / "raw"
    (raw / "imagesTr").mkdir(parents=True)
    (raw / "labelsTr").mkdir()
    (raw / "dataset.json").write_text(json.dumps({
        "channel_names": {"0": "MRI"},
        "labels": {"background": 0, "box": 1},
        "file_ending": ".nii.gz",
    }), encoding="utf-8")
    nibabel = import_module("nibabel")
    affine = np.eye(4)
    for case in ("case0", "case1"):
        target = np.zeros((16, 16, 16), dtype=np.uint8)
        target[4:12, 4:12, 4:12] = 1
        values = target.astype(np.float32) + np.float32(0.25)
        nibabel.save(Nifti1Image(values, affine), raw / "imagesTr" / f"{case}_0000.nii.gz")
        nibabel.save(Nifti1Image(target, affine), raw / "labelsTr" / f"{case}.nii.gz")
    prepared = root / "prepared"
    data = prepare_training_data(raw, prepared, patch_size=(16, 16, 16))
    run = root / "complete"
    train_model(data, run, epochs=_EPOCH, options={"steps_per_epoch": 2, "validate_every": 1})
    return prepared, run


def _cloned_training(completed: tuple[Path, Path], tmp_path: Path) -> tuple[Path, Path]:
    """Copy the model into an independently writable test destination."""
    prepared, before = completed
    run = tmp_path / "model"
    shutil.copytree(before, run, symlinks=True)
    return prepared, run


def _refused_resume(prepared: Path, run: Path, capsys: pytest.CaptureFixture[str]) -> str:
    """Return the structured CLI error and require it not to announce success."""
    assert main(["train", str(prepared), str(run), "--resume"]) == 1
    output = capsys.readouterr()
    assert output.out == ""
    payload = parse_mapping(json.loads(output.err), name="resume error")
    message = parse_mapping(payload["error"], name="error")["message"]
    assert isinstance(message, str)
    return message


@pytest.mark.metal
@pytest.mark.parametrize(
    "corruption",
    ["missing_weights", "weights_directory", "stale_epoch", "trainer", "config", "fold"],
)
def test_resume_refuses_damaged_inference_epoch_without_retargeting_aliases(
    completed_training: tuple[Path, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    corruption: str,
) -> None:
    prepared, run = _cloned_training(completed_training, tmp_path)
    fold = run / "fold_0"
    latest = fold / f"checkpoint_epoch_{_EPOCH}"
    old = fold / "checkpoint_epoch_1"
    state = latest / "state.json"
    weights = latest / "weights.safetensors"
    if corruption == "missing_weights":
        weights.unlink()
    elif corruption == "weights_directory":
        weights.unlink()
        weights.mkdir()
    elif corruption == "stale_epoch":
        shutil.copyfile(old / state.name, state)
        shutil.copyfile(old / weights.name, weights)
    else:
        payload = read_json_object(state)
        identity = parse_mapping(payload["identity"], name="identity")
        if corruption == "trainer":
            identity["trainer_name"] = "nnUNetTrainer"
            payload["source_nnunet_version"] = "v2.8.1"
        elif corruption == "config":
            identity["configuration"] = "2d"
        else:
            identity["fold"] = 1
        payload["identity"] = identity
        state.write_text(json.dumps(payload), encoding="utf-8")
    artifacts = [fold / "training.safetensors", state, run / "metrics.json"]
    if weights.is_file():
        artifacts.append(weights)
    before = {path: path.read_bytes() for path in artifacts}
    alias_paths = [fold / "checkpoint_best", fold / "checkpoint_final"]
    aliases = {path: path.readlink() for path in alias_paths}

    assert latest.name in _refused_resume(prepared, run, capsys)
    assert {path: path.read_bytes() for path in artifacts} == before
    assert {path: path.readlink() for path in alias_paths} == aliases
    assert weights.is_file() == (weights in artifacts)


@pytest.mark.metal
@pytest.mark.parametrize("damage", ["empty", "header", "truncated_payload"])
def test_resume_refuses_torn_authoritative_checkpoint_with_structured_error(
    completed_training: tuple[Path, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    damage: str,
) -> None:
    prepared, run = _cloned_training(completed_training, tmp_path)
    fold = run / "fold_0"
    checkpoint = fold / "training.safetensors"
    good_archive = checkpoint.read_bytes()
    variants = {"empty": b"", "header": good_archive[:9], "truncated_payload": good_archive[:-1]}
    short = variants[damage]
    checkpoint.write_bytes(short)
    metrics = (run / "metrics.json").read_bytes()
    final = (fold / "checkpoint_final").readlink()
    assert "cannot read training checkpoint" in _refused_resume(prepared, run, capsys)
    assert checkpoint.read_bytes() == short
    assert (run / "metrics.json").read_bytes() == metrics
    assert (fold / "checkpoint_final").readlink() == final


@pytest.mark.metal
def test_resume_rebuilds_absent_latest_snapshot_without_retraining(
    completed_training: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    prepared, run = _cloned_training(completed_training, tmp_path)
    fold = run / "fold_0"
    latest = fold / f"checkpoint_epoch_{_EPOCH}"
    checkpoint = fold / "training.safetensors"
    before = checkpoint.read_bytes()
    expected = read_json_object(latest / "state.json")
    mx, _ = import_mlx()
    expected_weights = mx.load(latest / "weights.safetensors", format="safetensors")
    for alias in ("checkpoint_best", "checkpoint_final"):
        (fold / alias).unlink()
    (run / "metrics.json").unlink()
    shutil.rmtree(latest)
    metadata_only = tmp_path / "metadata-only"
    metadata_only.mkdir()
    for filename in ("plans.json", "dataset.json", "prepared.json"):
        shutil.copyfile(prepared / filename, metadata_only / filename)

    assert main(["train", str(metadata_only), str(run), "--resume"]) == 0
    assert checkpoint.read_bytes() == before
    restored = fold / "checkpoint_final"
    assert read_json_object(restored / "state.json") == expected
    restored_weights = mx.load(restored / "weights.safetensors", format="safetensors")
    assert expected_weights.keys() == restored_weights.keys()
    for name, value in expected_weights.items():
        assert host_array(value).tobytes() == host_array(restored_weights[name]).tobytes()



class _PauseTraining(Exception):
    """Stop the generated run at a publicly resumable boundary."""


@pytest.fixture(scope="module")
def partial_training(
    completed_training: tuple[Path, Path], tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, Path]:
    from nnunet_mlx import train_model

    prepared, _ = completed_training
    run = tmp_path_factory.mktemp("native-partial-checkpoint") / "model"

    def pause(_: Mapping[str, object]) -> None:
        raise _PauseTraining

    with pytest.raises(_PauseTraining):
        train_model(
            prepared, run, epochs=_EPOCH, options={"steps_per_epoch": 2, "validate_every": 1},
            progress=pause,
        )
    return prepared, run


def _archive(run: Path) -> Path:
    return run / "fold_0" / "training.safetensors"


def _rewrite_archive(run: Path, *, drop_id: bool = False, step: int | None = None) -> None:
    """Construct a synthetic legacy file or a controlled invalid checkpoint."""
    path = _archive(run)
    mx, _ = import_mlx()
    arrays, metadata = mx.load(path, format="safetensors", return_metadata=True)
    if drop_id:
        metadata.pop("run_id", None)
    if step is not None:
        arrays["optimizer.step"] = mx.array(step, dtype=arrays["optimizer.step"].dtype)
    staged = path.with_name("modified-training.safetensors")
    mx.save_safetensors(staged, arrays, metadata=metadata)
    staged.replace(path)


def _compare_resumed_tensors(expected: Path, resumed: Path) -> None:
    mx, _ = import_mlx()
    expected_arrays, expected_meta = mx.load(
        _archive(expected), format="safetensors", return_metadata=True,
    )
    resumed_arrays, resumed_meta = mx.load(
        _archive(resumed), format="safetensors", return_metadata=True,
    )
    assert expected_arrays.keys() == resumed_arrays.keys()
    for name, value in expected_arrays.items():
        restored = resumed_arrays[name]
        assert value.shape == restored.shape and value.dtype == restored.dtype
        assert host_array(value).tobytes() == host_array(restored).tobytes()
    a, b = (
        [{key: val for key, val in parse_mapping(row, name="metrics").items()
          if key != "training_seconds"} for row in parse_sequence(
              json.loads(meta["history"]), name="epoch records",
          )]
        for meta in (expected_meta, resumed_meta)
    )
    assert a == b


@pytest.mark.metal
def test_new_run_binding_survives_zero_and_partial_epoch_resumes(
    completed_training: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from nnunet_mlx import train_model
    from nnunet_mlx.training.step import TrainingStep

    prepared, expected = completed_training
    run = tmp_path / "model"
    with monkeypatch.context() as injected:
        def pause_first_step(*_args: object) -> float:
            raise _PauseTraining

        injected.setattr(TrainingStep, "__call__", pause_first_step)
        with pytest.raises(_PauseTraining):
            train_model(
                prepared, run, epochs=_EPOCH, options={"steps_per_epoch": 2, "validate_every": 1},
            )

    metadata = read_json_object(run / "training.json")
    run_id = metadata["run_id"]
    assert isinstance(run_id, str) and run_id
    assert run_id != read_json_object(expected / "training.json")["run_id"]
    mx, _ = import_mlx()
    arrays, header = mx.load(_archive(run), format="safetensors", return_metadata=True)
    assert header["run_id"] == run_id and json.loads(header["history"]) == []
    assert arrays["optimizer.step"].item() == 0

    def pause_after_epoch(_: Mapping[str, object]) -> None:
        raise _PauseTraining

    with pytest.raises(_PauseTraining):
        train_model(prepared, run, resume=True, progress=pause_after_epoch)
    arrays, header = mx.load(_archive(run), format="safetensors", return_metadata=True)
    assert header["run_id"] == run_id and arrays["optimizer.step"].item() == 2
    train_model(prepared, run, resume=True)
    assert read_json_object(run / "training.json")["run_id"] == run_id
    _, header = mx.load(_archive(run), format="safetensors", return_metadata=True)
    assert header["run_id"] == run_id
    _compare_resumed_tensors(expected, run)


@pytest.mark.metal
def test_resume_rejects_checkpoint_from_a_different_run_with_matching_shapes(
    completed_training: tuple[Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    from nnunet_mlx import train_model

    prepared, run = _cloned_training(completed_training, tmp_path)
    donor = tmp_path / "donor"
    train_model(
        prepared, donor, epochs=_EPOCH, options={
            "steps_per_epoch": 2, "validate_every": 1, "seed": 17,
        },
    )
    shutil.copyfile(_archive(donor), _archive(run))
    before = {path: path.read_bytes() for path in (
        _archive(run), run / "metrics.json", run / "training.json",
    )}
    assert "run ID does not match" in _refused_resume(prepared, run, capsys)
    assert {path: path.read_bytes() for path in before} == before


@pytest.mark.metal
@pytest.mark.parametrize("absent", ["archive", "manifest"])
def test_resume_rejects_one_sided_run_id(
    partial_training: tuple[Path, Path], tmp_path: Path,
    capsys: pytest.CaptureFixture[str], absent: str,
) -> None:
    prepared, run = _cloned_training(partial_training, tmp_path)
    manifest = run / "training.json"
    if absent == "manifest":
        settings = read_json_object(manifest)
        settings.pop("run_id", None)
        manifest.write_text(json.dumps(settings), encoding="utf-8")
    else:
        _rewrite_archive(run, drop_id=True)
    before = _archive(run).read_bytes()
    assert "run ID does not match" in _refused_resume(prepared, run, capsys)
    assert _archive(run).read_bytes() == before
    assert not (run / "fold_0/checkpoint_final").exists()


@pytest.mark.metal
def test_legacy_unbound_resume_stays_unbound(
    completed_training: tuple[Path, Path],
    partial_training: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    prepared, run = _cloned_training(partial_training, tmp_path)
    manifest = run / "training.json"
    settings = read_json_object(manifest)
    settings.pop("run_id", None)
    manifest.write_text(json.dumps(settings), encoding="utf-8")
    _rewrite_archive(run, drop_id=True)

    assert main(["train", str(prepared), str(run), "--resume"]) == 0
    mx, _ = import_mlx()
    arrays, metadata = mx.load(_archive(run), format="safetensors", return_metadata=True)
    assert arrays["optimizer.step"].item() == 4
    assert "run_id" not in metadata and "run_id" not in read_json_object(manifest)
    _compare_resumed_tensors(completed_training[1], run)


@pytest.mark.metal
@pytest.mark.parametrize("completed", [False, True])
def test_resume_rejects_a_step_count_inconsistent_with_the_committed_epoch(
    completed_training: tuple[Path, Path],
    partial_training: tuple[Path, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    completed: bool,
) -> None:
    prepared, run = _cloned_training(
        completed_training if completed else partial_training, tmp_path,
    )
    checkpoint = _archive(run)
    metrics = run / "metrics.json"
    final = run / "fold_0/checkpoint_final"
    alias = final.readlink() if final.is_symlink() else None
    # Keep shape, dtype and metadata intact but cross the persisted update count.
    _rewrite_archive(run, step=2 if completed else 3)
    before = {path: path.read_bytes() for path in (checkpoint, metrics)}
    assert "optimizer step" in _refused_resume(prepared, run, capsys)
    assert {path: path.read_bytes() for path in before} == before
    assert (final.readlink() if final.is_symlink() else None) == alias
