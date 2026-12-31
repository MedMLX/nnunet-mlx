"""Probability-ensemble CLI parity with the pinned upstream folder workflow."""

from __future__ import annotations

import json
import pickle
import shutil
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest

from nnunet_mlx.cli import main


def _write_inputs(root: Path, *, regions: bool = False) -> None:
    """Write synthetic class or region probability inputs for CLI ensembling."""
    labels: dict[str, object] = (
        {"background": 0, "whole": [1, 2], "core": 2}
        if regions else {"background": 0, "lesion": 1}
    )
    dataset: dict[str, object] = {"labels": labels, "file_ending": ".nii.gz"}
    if regions:
        dataset["regions_class_order"] = [1, 2]
    (root / "dataset.json").write_text(json.dumps(dataset))
    (root / "plans.json").write_text(json.dumps({"image_reader_writer": "SimpleITKIO"}))
    for index, folder in enumerate((root / "run-a", root / "run-b")):
        folder.mkdir()
        for case in ("case_z", "case_a"):
            foreground = np.full((2, 3, 4), 0.75, dtype=np.float32)
            if case == "case_z":
                foreground.fill(0.25 if index == 0 else 0.75)
                foreground[0, 0, 0] = 0.5 if index == 0 else 1.0
            np.savez_compressed(
                folder / f"{case}.npz", probabilities=np.stack((1 - foreground, foreground)),
            )
            properties: dict[str, object] = {
                "case_identifier": case, "spacing": (3.0, 2.0, 1.0), "labels": labels,
                "sitk_stuff": {
                    "spacing": (1.0, 2.0, 3.0), "origin": (4.0, 5.0, 6.0),
                    "direction": (-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0),
                },
            }
            if regions:
                properties["regions_class_order"] = [1, 2]
            with (folder / f"{case}.pkl").open("wb") as handle:
                pickle.dump(properties, handle)


def _arguments(root: Path, output: Path | None = None) -> list[str]:
    """Build CLI arguments for the synthetic ensemble folders."""
    return [
        "model", "ensemble", "--input-folder", str(root / "run-a"),
        "--input-folder", str(root / "run-b"),
        "--output-folder", str(root / "merged" if output is None else output),
        "--plans-json", str(root / "plans.json"),
        "--dataset-json", str(root / "dataset.json"), "--json",
    ]


@pytest.mark.oracle
@pytest.mark.parametrize("regions", [False, True])
def test_ensemble_cli_matches_pinned_upstream_folder_workflow(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], regions: bool,
) -> None:
    """Compare the ensemble CLI folder workflow with pinned upstream behavior."""
    _write_inputs(tmp_path, regions=regions)
    upstream = import_module("nnunetv2.ensembling.ensemble")
    reference = tmp_path / "reference"
    upstream.ensemble_folders(
        [str(tmp_path / "run-a"), str(tmp_path / "run-b")], str(reference),
        save_merged_probabilities=True, num_processes=1,
        dataset_json_file_or_dict=str(tmp_path / "dataset.json"),
        plans_json_file_or_dict=str(tmp_path / "plans.json"),
    )
    capsys.readouterr()
    assert main([*_arguments(tmp_path), "--save-probabilities"]) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    sitk = import_module("SimpleITK")
    for item in json.loads(captured.out)["files"]:
        path = Path(item["segmentation"])
        expected = sitk.ReadImage(str(reference / path.name))
        actual = sitk.ReadImage(str(path))
        np.testing.assert_array_equal(
            sitk.GetArrayFromImage(actual), sitk.GetArrayFromImage(expected),
        )
        assert (actual.GetSpacing(), actual.GetOrigin(), actual.GetDirection()) == (
            expected.GetSpacing(), expected.GetOrigin(), expected.GetDirection(),
        )
        probability_path = Path(item["probabilities"])
        with (np.load(probability_path) as candidate,
              np.load(reference / probability_path.name) as oracle):
            np.testing.assert_array_equal(candidate["probabilities"], oracle["probabilities"])


@pytest.mark.host
def test_ensemble_c118_softmax_probabilities_tolerates_float32_sum_drift(tmp_path: Path) -> None:
    """Class probability ensembling must accept C=118 float32 softmax sums."""
    from nnunet_mlx.data.labels import parse_dataset_label_semantics
    from nnunet_mlx.errors import ContractError
    from nnunet_mlx.prediction.ensembling import average_probability_files, ensemble_folders
    from nnunet_mlx.prediction.inference import logits_to_probabilities

    channels = 118
    labels: dict[str, object] = {"background": 0, **{f"c{i}": i for i in range(1, channels)}}
    semantics = parse_dataset_label_semantics({"labels": labels})
    rng = np.random.default_rng(118)
    for folder_name in ("run-a", "run-b"):
        folder = tmp_path / folder_name
        folder.mkdir()
        logits = rng.normal(scale=2.0, size=(channels, 2, 3, 4)).astype(np.float32)
        probabilities = logits_to_probabilities(logits, has_regions=False)
        np.savez_compressed(folder / "case_0.npz", probabilities=probabilities)
        with (folder / "case_0.pkl").open("wb") as handle:
            pickle.dump(
                {
                    "case_identifier": "case_0",
                    "spacing": (1.0, 1.0, 1.0),
                    "labels": labels,
                    "nibabel_stuff": {"original_affine": np.eye(4)},
                },
                handle,
            )

    files = (tmp_path / "run-a" / "case_0.npz", tmp_path / "run-b" / "case_0.npz")
    mean = average_probability_files(files, semantics=semantics)
    assert mean.shape == (channels, 2, 3, 4)
    exported = ensemble_folders(
        (tmp_path / "run-a", tmp_path / "run-b"),
        tmp_path / "merged",
        file_ending=".nii.gz",
        image_reader_writer="NibabelIO",
        semantics=semantics,
    )
    assert len(exported) == 1
    assert exported[0].segmentation.is_file()

    bad_path = tmp_path / "bad.npz"
    bad = np.full((channels, 2, 2, 2), 0.95 / channels, dtype=np.float32)
    np.savez_compressed(bad_path, probabilities=bad)
    with pytest.raises(ContractError, match="class probabilities must sum to one"):
        average_probability_files((bad_path,), semantics=semantics)


@pytest.mark.host
def test_ensemble_folders_matches_uppercase_npz_and_protects_receipt_and_inputs(
    tmp_path: Path, case_sensitive_volume: Path,
) -> None:
    """Discover .NPZ files case-insensitively and check receipts and aliases upfront."""
    from nnunet_mlx.data.labels import parse_dataset_label_semantics
    from nnunet_mlx.errors import ContractError
    from nnunet_mlx.prediction.ensembling import ensemble_folders

    labels: dict[str, object] = {"background": 0, "lesion": 1}
    semantics = parse_dataset_label_semantics({"labels": labels})
    folders = (tmp_path / "run-a", tmp_path / "run-b")
    for folder in folders:
        folder.mkdir()
        for case in ("case_a", "case_b"):
            probs = np.full((2, 2, 3, 4), 0.5, dtype=np.float32)
            with (folder / f"{case}.NPZ").open("wb") as handle:
                np.savez_compressed(handle, probabilities=probs)
            with (folder / f"{case}.pkl").open("wb") as handle:
                pickle.dump(
                    {
                        "case_identifier": case,
                        "spacing": (1.0, 1.0, 1.0),
                        "labels": labels,
                        "nibabel_stuff": {"original_affine": np.eye(4)},
                    },
                    handle,
                )

    (folders[0] / "._case_a.NPZ").write_bytes(b"AppleDouble")
    receipt_only = tmp_path / "receipt-conflict"
    receipt_only.mkdir()
    (receipt_only / "case_b.complete.json").write_text("{}")
    with pytest.raises(ContractError, match="already exist"):
        ensemble_folders(
            folders,
            receipt_only,
            file_ending=".nii.gz",
            image_reader_writer="NibabelIO",
            semantics=semantics,
            overwrite=False,
        )
    assert not (receipt_only / "case_a.nii.gz").exists()

    alias_out = tmp_path / "alias-conflict"
    alias_out.mkdir()
    (alias_out / "case_b.nii.gz").hardlink_to(folders[0] / "case_b.NPZ")
    with pytest.raises(ContractError, match="must differ from every input"):
        ensemble_folders(
            folders,
            alias_out,
            file_ending=".nii.gz",
            image_reader_writer="NibabelIO",
            semantics=semantics,
            overwrite=True,
        )
    assert not (alias_out / "case_a.nii.gz").exists()

    both_endings = case_sensitive_volume / "probabilities"
    shutil.copytree(folders[0], both_endings)
    shutil.copyfile(both_endings / "case_a.NPZ", both_endings / "case_a.npz")
    with pytest.raises(ContractError, match="would write the same file"):
        ensemble_folders(
            (both_endings,),
            tmp_path / "collision",
            file_ending=".nii.gz",
            image_reader_writer="NibabelIO",
            semantics=semantics,
            overwrite=True,
        )

    merged = tmp_path / "merged"
    results = ensemble_folders(
        folders,
        merged,
        file_ending=".nii.gz",
        image_reader_writer="NibabelIO",
        semantics=semantics,
    )
    assert [item.segmentation.name for item in results] == ["case_a.nii.gz", "case_b.nii.gz"]
