"""Converted trained nnU-Net folders must compute what the upstream network computes."""

from __future__ import annotations

import copy
import io
import json
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from nnunet_reference.arrays import host_array
from nnunet_reference.oracle.fixtures import raw_inference_fixture
from nnunet_reference.oracle.network import real_image_input

if TYPE_CHECKING:
    from torch.nn import Module as TorchModule

pytestmark = pytest.mark.oracle


def _write_trained_folder(
    folder: Path, plans: dict[str, object], dataset_json: dict[str, object], *,
    trainer: str, mirroring_axes: tuple[int, ...] | None,
) -> TorchModule:
    """Write a two-fold upstream trained model folder with a small PlainConvUNet."""
    torch = pytest.importorskip("torch")
    networks = pytest.importorskip("dynamic_network_architectures.architectures.unet")
    folder.mkdir()
    (folder / "plans.json").write_text(json.dumps(plans), encoding="utf-8")
    (folder / "dataset.json").write_text(json.dumps(dataset_json), encoding="utf-8")
    torch.manual_seed(409)
    model = networks.PlainConvUNet(
        input_channels=1, n_stages=2, features_per_stage=(4, 8),
        conv_op=torch.nn.Conv3d, kernel_sizes=((3, 3, 3),) * 2,
        strides=((1, 1, 1), (2, 2, 2)), n_conv_per_stage=(2, 2),
        num_classes=2, n_conv_per_stage_decoder=(2,), conv_bias=True,
        norm_op=torch.nn.InstanceNorm3d, norm_op_kwargs={"eps": 1e-5, "affine": True},
        nonlin=torch.nn.LeakyReLU, nonlin_kwargs={"negative_slope": 0.01},
    ).eval()
    for fold in (0, 1):
        (folder / f"fold_{fold}").mkdir()
        torch.save({
            "network_weights": model.state_dict(),
            "current_epoch": 250,
            "init_args": {"configuration": "3d_fullres"},
            "trainer_name": trainer,
            "inference_allowed_mirroring_axes": mirroring_axes,
            # Upstream logs hold NumPy scalars, which the restricted loader must admit.
            "logging": {"ema_fg_dice": [np.float64(0.5)]},
        }, folder / f"fold_{fold}" / "checkpoint_final.pth")
    return model


def _tiny_plans(plans: dict[str, object]) -> dict[str, object]:
    """Point the fixture plans at the two-stage network the helper trains."""
    configurations = cast(dict[str, object], plans["configurations"])
    base = cast(dict[str, object], configurations["base"])
    architecture = cast(dict[str, object], base["architecture"])
    cast(dict[str, object], architecture["arch_kwargs"])["n_stages"] = 2
    return plans


@pytest.mark.metal
def test_converted_folder_matches_upstream_network(
    tmp_path: Path,
    tiny_model_plans: dict[str, object],
    tiny_model_dataset: dict[str, object],
) -> None:
    """Weights, trainer variant and disabled mirroring survive conversion."""
    torch = pytest.importorskip("torch")

    from nnunet_mlx.model.folder import load_model_bundle
    from nnunet_mlx.runtime import import_mlx
    from nnunet_mlx.storage.upstream import convert_trained_model

    source = tmp_path / "nnUNetTrainer_250epochs__nnUNetPlans__3d_fullres"
    model = _write_trained_folder(
        source, _tiny_plans(tiny_model_plans), tiny_model_dataset,
        trainer="nnUNetTrainer_250epochs", mirroring_axes=None,
    )
    result = convert_trained_model(source, tmp_path / "mlx")
    assert result.folds == (0, 1)
    bundle = load_model_bundle(tmp_path / "mlx", configuration="3d_fullres", folds=[1])
    assert bundle.mirroring_axes == ()
    values = real_image_input((8, 8, 8), 1)[None]
    with torch.inference_mode():
        expected = model(torch.from_numpy(values)).numpy()
    mx, _ = import_mlx()
    actual = bundle.models[0](mx.array(np.moveaxis(values, 1, -1)))
    mx.eval(actual)
    np.testing.assert_allclose(
        np.moveaxis(host_array(actual), -1, 1), expected, rtol=1e-5, atol=1e-5
    )


def test_trainer_with_its_own_network_is_rejected(
    tmp_path: Path,
    tiny_model_plans: dict[str, object],
    tiny_model_dataset: dict[str, object],
) -> None:
    """A trainer that replaces the planned network cannot be converted from the plans."""
    from nnunet_mlx.errors import ContractError
    from nnunet_mlx.storage.upstream import convert_trained_model

    source = tmp_path / "trained"
    _write_trained_folder(
        source, _tiny_plans(tiny_model_plans), tiny_model_dataset,
        trainer="nnUNetTrainerBN", mirroring_axes=(0, 1, 2),
    )
    with pytest.raises(ContractError, match="nnUNetTrainerBN"):
        convert_trained_model(source, tmp_path / "mlx")
    assert not (tmp_path / "mlx").exists()


@pytest.mark.parametrize(
    ("class_name", "patch_size"),
    [("PlainConvUNet", [64, 64]), ("ResidualEncoderUNet", [32, 64, 64])],
)
def test_legacy_plans_match_upstream_reconstruction(
    class_name: str, patch_size: list[int]
) -> None:
    """Pre-2.4 plans get exactly the architecture nnU-Net rebuilds when it loads them."""
    handler = pytest.importorskip("nnunetv2.utilities.plans_handling.plans_handler")

    from nnunet_mlx.model.source_plans import upgrade_legacy_plans

    dims = len(patch_size)
    legacy: dict[str, object] = {
        "patch_size": patch_size,
        "UNet_class_name": class_name,
        "UNet_base_num_features": 32,
        "unet_max_num_features": 320,
        "n_conv_per_stage_encoder": [2, 2, 2, 2],
        "n_conv_per_stage_decoder": [2, 2, 2],
        "num_pool_per_axis": [3] * dims,
        "conv_kernel_sizes": [[3] * dims] * 4,
        "pool_op_kernel_sizes": [[1] * dims, *[[2] * dims] * 3],
    }
    expected = handler.ConfigurationManager(copy.deepcopy(legacy)).configuration
    upgraded = upgrade_legacy_plans({"configurations": {"legacy": legacy}})
    configurations = cast(dict[str, object], upgraded["configurations"])
    assert configurations["legacy"] == expected


@pytest.mark.metal
@pytest.mark.parametrize(
    ("missing", "fold", "spacing", "label"),
    [
        ("weights.safetensors", 0, (2, 2, 2), "updated"),
        ("state.json", 1, (3, 4, 5), "changed"),
        ("plans.json", 0, (2, 4, 6), "liver"),
        ("dataset.json", 1, (2, 5, 4), "tumor"),
    ],
)
def test_cache_tracks_metadata_and_repairs_missing_payloads(
    tmp_path: Path,
    missing: str,
    fold: int,
    spacing: tuple[int, int, int],
    label: str,
) -> None:
    """Admit a cache generation only while its metadata and every fold payload agree."""
    from nnunet_mlx.plans import read_json_object
    from nnunet_mlx.storage.upstream import cached_conversion

    source = tmp_path / "Dataset999" / "trained"
    source.parent.mkdir()
    plans, dataset = copy.deepcopy(raw_inference_fixture())
    _write_trained_folder(
        source, _tiny_plans(plans), dataset, trainer="nnUNetTrainer", mirroring_axes=None,
    )
    cache = tmp_path / "cache"
    converted = cached_conversion(source, folds=None, cache=cache)
    sentinel = converted / "reuse"
    sentinel.touch()
    assert cached_conversion(source, folds=None, cache=cache) == converted
    assert sentinel.exists()
    for name in ("plans.json", "dataset.json"):
        payload = read_json_object(source / name)
        if name == "plans.json":
            configurations = cast(dict[str, dict[str, object]], payload["configurations"])
            configurations["base"]["spacing"] = list(spacing)
        else:
            payload["labels"] = {"background": 0, f"updated_{label}": 1}
        (source / name).write_text(json.dumps(payload))
        cached_conversion(source, folds=None, cache=cache)
        assert read_json_object(converted / name) == payload
        assert not sentinel.exists()
    relative = Path(f"fold_{fold}", "checkpoint_final", missing) if missing in (
        "weights.safetensors", "state.json",
    ) else Path(missing)
    payload_file = converted / relative
    payload_file.unlink()
    cached_conversion(source, folds=None, cache=cache)
    assert payload_file.is_file()


@pytest.mark.metal
def test_cache_survives_upgrade_and_remount_but_not_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reuse v0.12.0 records and remounted sources; rebuild for a same-size replacement."""
    import os
    import shutil

    from nnunet_mlx.model.residency import CheckpointFileStamp, checkpoint_file_stamp
    from nnunet_mlx.storage import upstream

    source = tmp_path / "Dataset999" / "trained"
    source.parent.mkdir()
    plans, dataset = copy.deepcopy(raw_inference_fixture())
    _write_trained_folder(
        source, _tiny_plans(plans), dataset, trainer="nnUNetTrainer", mirroring_axes=None,
    )
    cache = tmp_path / "cache"
    converted = upstream.cached_conversion(source, folds=None, cache=cache)
    sentinel = converted / "reuse"
    sentinel.touch()

    def remounted_stamp(path: Path) -> CheckpointFileStamp:
        stamp = checkpoint_file_stamp(path)
        return stamp._replace(device=stamp.device + 1)

    monkeypatch.setattr(upstream, "checkpoint_file_stamp", remounted_stamp)
    upstream.cached_conversion(source, folds=None, cache=cache)
    assert sentinel.exists()
    monkeypatch.undo()

    manifest_file = converted / "conversion.json"
    recorded = manifest_file.read_text()
    manifest = json.loads(recorded)
    for entry in manifest["folds"]:
        del entry["source_inode"], entry["source_ctime_ns"]
    manifest_file.write_text(json.dumps(manifest))
    upstream.cached_conversion(source, folds=None, cache=cache)
    assert sentinel.exists()

    manifest_file.write_text(recorded)
    checkpoint = source / "fold_0" / "checkpoint_final.pth"
    before = checkpoint.stat()
    replacement = checkpoint.with_name("replacement")
    shutil.copy2(checkpoint, replacement)
    os.replace(replacement, checkpoint)
    os.utime(checkpoint, ns=(before.st_atime_ns, before.st_mtime_ns))
    upstream.cached_conversion(source, folds=None, cache=cache)
    assert not sentinel.exists()


@pytest.mark.metal
def test_predict_cli_selects_sole_fold_all(
    tmp_path: Path, tiny_model_plans: dict[str, object], tiny_model_dataset: dict[str, object],
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """Discover fold_all through conversion and model loading without an explicit -f."""
    import shutil
    from importlib import import_module

    from nnunet_mlx.cli import main

    source = tmp_path / "trained"
    _write_trained_folder(source, _tiny_plans(tiny_model_plans), tiny_model_dataset,
                          trainer="nnUNetTrainer", mirroring_axes=None)
    (source / "fold_0").rename(source / "fold_all")
    shutil.rmtree(source / "fold_1")
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    nib = import_module("nibabel")
    nib.save(nib.Nifti1Image(np.ones((8, 8, 8), dtype=np.float32), np.eye(4)),
             inputs / "case_0000.nii.gz")
    monkeypatch.setenv("NNUNET_MLX_CACHE", str(tmp_path / "cache"))
    assert main(["predict", "-m", str(source), "-i", str(inputs), "-o", str(tmp_path / "out"),
                 "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["predictions"][0]["prediction"]["folds"] == ["all"]


def test_legacy_pth_rejects_crafted_void_and_build_dtypes(tmp_path: Path) -> None:
    """Reject V8/void scalars and crafted BUILD mutations inside .pth checkpoints."""
    torch = pytest.importorskip("torch")

    from nnunet_mlx.errors import ContractError
    from nnunet_mlx.storage.upstream import load_upstream_checkpoint

    # Valid checkpoint with multiple plain scalar dtypes loads cleanly.
    ok_path = tmp_path / "ok.pth"
    torch.save({
        "network_weights": {"w": torch.ones(1)},
        "init_args": {"configuration": "3d_fullres"},
        "trainer_name": "nnUNetTrainer",
        "logging": {"a": np.float16(1.0), "b": np.int64(3), "c": np.float64(0.5)},
    }, ok_path)
    assert load_upstream_checkpoint(ok_path).trainer_name == "nnUNetTrainer"

    # Replace data.pkl in a Torch zip archive with a crafted dtype("V8") payload.
    buf = io.BytesIO()
    torch.save({"d": np.dtype("V8")}, buf)
    bad_v8 = tmp_path / "bad_v8.pth"
    bad_v8.write_bytes(buf.getvalue())
    with pytest.raises(ContractError, match="cannot read upstream checkpoint"):
        load_upstream_checkpoint(bad_v8)

    # Craft a Torch zip checkpoint whose data.pkl applies a BUILD mutation to np.dtype("i8").
    base_buf = io.BytesIO()
    torch.save({"d": np.dtype("i8")}, base_buf)
    crafted = tmp_path / "crafted_build.pth"
    with (
        zipfile.ZipFile(io.BytesIO(base_buf.getvalue()), "r") as zin,
        zipfile.ZipFile(crafted, "w") as zout,
    ):
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename.endswith("data.pkl"):
                # Append a second BUILD with flags=1 on memoized dtype (memo index 1).
                assert data.endswith(b"s.")
                suffix = (
                    b"q\x01(K\x03X\x01\x00\x00\x00<q\x02NNNJ\xff\xff\xff\xff"
                    b"J\xff\xff\xff\xffK\x01tq\x03bs."
                )
                data = data[:-2] + suffix
            zout.writestr(info, data)
    with pytest.raises(ContractError, match="cannot read upstream checkpoint"):
        load_upstream_checkpoint(crafted)


@pytest.mark.metal
def test_convert_and_predict_cli_options(
    tmp_path: Path,
    tiny_model_plans: dict[str, object],
    tiny_model_dataset: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Exercise convert CLI and predict -d/-c, -f, -device, -step_size, and fold_all precedence."""
    from importlib import import_module

    from nnunet_mlx.cli import main

    results_root = tmp_path / "results"
    dataset_dir = results_root / "Dataset003_Liver"
    source = dataset_dir / "nnUNetTrainer__nnUNetPlans__3d_fullres"
    dataset_dir.mkdir(parents=True)
    _write_trained_folder(
        source,
        _tiny_plans(tiny_model_plans),
        tiny_model_dataset,
        trainer="nnUNetTrainer",
        mirroring_axes=None,
    )
    # Add fold_all alongside fold_0/fold_1 to verify default prediction never mixes fold_all.
    import shutil

    shutil.copytree(source / "fold_0", source / "fold_all")

    converted_dest = tmp_path / "converted_out"
    assert main(["convert", str(source), str(converted_dest), "--fold", "0", "--json"]) == 0
    convert_payload = json.loads(capsys.readouterr().out)
    assert convert_payload["folds"] == [0]
    assert convert_payload["configuration"] == "3d_fullres"
    assert convert_payload["trainer"] == "nnUNetTrainer"

    inputs = tmp_path / "inputs"
    inputs.mkdir()
    nib = import_module("nibabel")
    nib.save(
        nib.Nifti1Image(np.ones((8, 8, 8), dtype=np.float32), np.eye(4)),
        inputs / "case_0000.nii.gz",
    )
    monkeypatch.setenv("NNUNET_MLX_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("nnUNet_results", str(results_root))

    # Auto-detect with both numeric folds and fold_all selects only numeric folds [0, 1].
    assert main([
        "predict", "-m", str(source), "-i", str(inputs),
        "-o", str(tmp_path / "out_no_mix"), "--json",
    ]) == 0
    assert json.loads(capsys.readouterr().out)["predictions"][0]["prediction"]["folds"] == [0, 1]

    # Repeated -f and space-separated -f both parse all requested folds.
    assert main([
        "predict", "-m", str(source), "-i", str(inputs),
        "-o", str(tmp_path / "out_rep"), "-f", "0", "-f", "1", "-device", "metal", "--json",
    ]) == 0
    assert json.loads(capsys.readouterr().out)["predictions"][0]["prediction"]["folds"] == [0, 1]

    assert main([
        "predict", "-m", str(source), "-i", str(inputs),
        "-o", str(tmp_path / "out_seq"), "-f", "0", "1", "--json",
    ]) == 0
    assert json.loads(capsys.readouterr().out)["predictions"][0]["prediction"]["folds"] == [0, 1]

    # -d / -c lookup through $nnUNet_results.
    assert main([
        "predict", "-d", "3", "-c", "3d_fullres", "-i", str(inputs),
        "-o", str(tmp_path / "out_dc"), "-f", "0", "-device", "mps", "--json",
    ]) == 0
    assert json.loads(capsys.readouterr().out)["predictions"][0]["prediction"]["folds"] == [0]

    # Reject non-MLX devices, invalid step sizes and fold lists whose order is lost.
    for bad_args in (
        ["-device", "cpu"],
        ["-f", "0", "1", "-f", "2"],
        ["-step_size", "0"],
        ["-step_size", "nan"],
    ):
        assert main([
            "predict", "-m", str(source), "-i", str(inputs),
            "-o", str(tmp_path / "out_bad"), *bad_args,
        ]) == 1
        captured = capsys.readouterr()
        assert captured.out == ""
        assert json.loads(captured.err)["error"]["message"]
