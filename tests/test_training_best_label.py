"""Native checkpoint selection by validation mean or a declared class."""

from __future__ import annotations

import json
import shutil
from collections.abc import Mapping, Sequence
from importlib import import_module
from pathlib import Path
from statistics import fmean
from typing import TYPE_CHECKING

import numpy as np
import pytest
from nibabel.nifti1 import Nifti1Image

from nnunet_mlx import prepare_training_data, train_model
from nnunet_mlx.cli import main
from nnunet_mlx.contracts import parse_mapping, parse_sequence
from nnunet_mlx.plans import read_json_object
from nnunet_mlx.runtime import import_mlx
from nnunet_mlx.training import validation
from nnunet_mlx.training.validation import ValidationScore

if TYPE_CHECKING:
    from nnunet_mlx.model.network import Network
    from nnunet_mlx.training.data import PreparedDataset

_TRACE = (
    (0.20, None),
    (0.10, 0.70),
    (0.96, None),
    (0.90, 0.62),
    (0.99, 0.70),
)


class _StopAfterEpoch(Exception):
    """Interrupt after the public progress callback sees a committed epoch."""


@pytest.fixture(scope="module")
def label_selection_data(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    root = tmp_path_factory.mktemp("native-best-label")
    raw = root / "raw"
    (raw / "imagesTr").mkdir(parents=True)
    (raw / "labelsTr").mkdir()
    (raw / "dataset.json").write_text(json.dumps({
        "channel_names": {"0": "MRI"},
        "labels": {"background": 0, "organ": 1, "lesion": 2, "ignore": 3},
        "file_ending": ".nii.gz",
    }), encoding="utf-8")
    nibabel = import_module("nibabel")
    affine = np.eye(4)
    for case in ("case0", "case1"):
        labels = np.zeros((16, 16, 16), dtype=np.uint8)
        labels[2:9, 3:10, 4:11] = 1
        labels[10:13, 9:12, 8:11] = 2
        labels[0] = 3
        image = labels.astype(np.float32) + np.float32(0.25)
        nibabel.save(Nifti1Image(image, affine), raw / "imagesTr" / f"{case}_0000.nii.gz")
        nibabel.save(Nifti1Image(labels, affine), raw / "labelsTr" / f"{case}.nii.gz")
    prepared = root / "prepared"
    prepare_training_data(raw, prepared, patch_size=(16, 16, 16))
    return raw, prepared


def _validation_outputs(
    monkeypatch: pytest.MonkeyPatch, trace: Sequence[tuple[float | None, float | None]],
) -> None:
    """Control only the validation boundary; all training and publication stay real."""
    scores = iter(trace)

    def evaluate(_: Network, __: PreparedDataset) -> ValidationScore:
        row = next(scores)
        observed = [score for score in row if score is not None]
        return ValidationScore(fmean(observed) if observed else None, row)

    monkeypatch.setattr(validation, "validate_cases", evaluate)


def _selected_epoch(run: Path, alias: str) -> object:
    return read_json_object(run / "fold_0" / alias / "state.json")["current_epoch"]


def _best_epochs(run: Path) -> list[object]:
    payload: object = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    rows = [parse_mapping(row, name="epoch metrics") for row in
            parse_sequence(payload, name="epoch history")]
    return [row["epoch"] for row in rows if row.get("best")]


@pytest.mark.metal
@pytest.mark.parametrize(("choice", "best_epochs"), [(None, [1, 2, 3]), (2, [2])])
def test_cli_best_label_selects_class_without_changing_mean_default(
    label_selection_data: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    choice: int | None, best_epochs: list[int],
) -> None:
    _, prepared = label_selection_data
    run = tmp_path / "model"
    _validation_outputs(monkeypatch, _TRACE)
    args = ["train", str(prepared), str(run), "--epochs", "5", "--steps-per-epoch", "1",
            "--validate-every", "1", "--focus-label", "1"]
    if choice is not None:
        args += ["--best-label", str(choice)]
    assert main(args) == 0
    assert _best_epochs(run) == best_epochs
    assert _selected_epoch(run, "checkpoint_best") == best_epochs[-1]
    assert _selected_epoch(run, "checkpoint_final") == 5
    settings = parse_mapping(read_json_object(run / "training.json")["settings"], name="settings")
    assert settings["focus_label"] == 1
    if choice is None:
        assert "best_label" not in settings
    else:
        assert settings["best_label"] == choice


@pytest.mark.metal
def test_resume_keeps_class_selection_and_refuses_a_missing_saved_best_score(
    label_selection_data: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _, prepared = label_selection_data
    run = tmp_path / "model"
    _validation_outputs(monkeypatch, _TRACE)

    def stop(row: Mapping[str, object]) -> None:
        if row["epoch"] == 3:
            raise _StopAfterEpoch

    with pytest.raises(_StopAfterEpoch):
        train_model(
            prepared, run, epochs=5,
            options={"steps_per_epoch": 1, "validate_every": 1, "best_label": 2}, progress=stop,
        )
    assert _best_epochs(run) == [2]
    fold = run / "fold_0"
    checkpoint = fold / "training.safetensors"
    previous = checkpoint.read_bytes()
    resume = ["train", str(prepared), str(run), "--resume"]
    assert main([*resume, "--best-label", "1"]) == 1
    assert "resume cannot change training settings: best_label" in capsys.readouterr().err
    assert checkpoint.read_bytes() == previous

    # Keep the aggregate mean present but remove the saved winning class score.
    # Resume must not fall back to the former when recovering the selected best.
    mx, _ = import_mlx()
    arrays, metadata = mx.load(checkpoint, format="safetensors", return_metadata=True)
    stored = [
        parse_mapping(row, name="saved epoch") for row in
        parse_sequence(json.loads(metadata["history"]), name="saved history")
    ]
    stored[1]["validation_per_output"] = [0.10, None]
    metadata["history"] = json.dumps(stored)
    altered = fold / "altered.safetensors"
    mx.save_safetensors(altered, arrays, metadata=metadata)
    altered.replace(checkpoint)
    (fold / "checkpoint_best").unlink()
    assert main(resume) == 1
    assert "best validation Dice for label 2 must be numeric" in capsys.readouterr().err
    assert not (fold / "checkpoint_best").exists()
    assert not (fold / "checkpoint_final").exists()

    checkpoint.write_bytes(previous)
    assert main(resume) == 0
    assert _best_epochs(run) == [2]
    assert _selected_epoch(run, "checkpoint_best") == 2
    assert _selected_epoch(run, "checkpoint_final") == 5


@pytest.mark.metal
@pytest.mark.parametrize("score", [None, 0.0])
def test_only_missing_class_dice_skips_best_checkpoint(
    label_selection_data: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    score: float | None,
) -> None:
    _, prepared = label_selection_data
    run = tmp_path / "model"
    _validation_outputs(monkeypatch, [(0.60, None), (0.70, score)])
    assert main([
        "train", str(prepared), str(run), "--epochs", "2", "--steps-per-epoch", "1",
        "--validate-every", "1", "--best-label", "2",
    ]) == 0
    assert _selected_epoch(run, "checkpoint_final") == 2
    if score is None:
        assert _best_epochs(run) == []
        assert not (run / "fold_0" / "checkpoint_best").exists()
    else:
        assert _best_epochs(run) == [2]
        assert _selected_epoch(run, "checkpoint_best") == 2


@pytest.mark.metal
@pytest.mark.parametrize(
    ("condition", "message"),
    [("ignore", "foreground label"), ("regions", "mutually exclusive"), ("no_split", "validation")],
)
def test_best_label_requires_exclusive_foreground_and_validation_cases(
    label_selection_data: tuple[Path, Path], tmp_path: Path, condition: str, message: str,
) -> None:
    raw, prepared = label_selection_data
    selected = 2
    if condition == "ignore":
        selected = 3
    elif condition == "no_split":
        prepared = tmp_path / "without-validation"
        prepare_training_data(raw, prepared, fold="all", patch_size=(16, 16, 16))
    elif condition == "regions":
        copy = tmp_path / "regions"
        shutil.copytree(prepared, copy)
        prepared = copy
        dataset_path = prepared / "dataset.json"
        dataset = read_json_object(dataset_path)
        dataset["labels"] = {"background": 0, "organ": [1, 2], "lesion": 2, "ignore": 3}
        dataset["regions_class_order"] = [1, 2]
        dataset_path.write_text(json.dumps(dataset), encoding="utf-8")
    run = tmp_path / "model"
    from nnunet_mlx.errors import ContractError

    with pytest.raises(ContractError, match=message):
        train_model(prepared, run, epochs=1, options={"steps_per_epoch": 1, "best_label": selected})
    assert not run.exists()
