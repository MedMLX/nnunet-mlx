"""RadNN v1 SafeTensors conversion without pickle or external model assets."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Protocol, cast

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from medmlx_core.errors import AssetNotReadyError
from nnunet_reference.arrays import host_array
from nnunet_reference.oracle.network import build_torch_plain_conv_unet

from nnunet_mlx.errors import ContractError
from nnunet_mlx.model.topology import PlainConvUNetSpec
from nnunet_mlx.named_models import (
    aortaseg2024,
    atlas2023_liver,
    hepaticvessel,
    isles2022,
    kits2023,
    topcow2024,
    veela,
)
from nnunet_mlx.storage import upstream

_STATE = "__nnunet_checkpoint_state__"
_CHECKPOINT = "checkpoint_final.safetensors"
type Weight = npt.NDArray[np.float32] | npt.NDArray[np.float16]


class _SaveSafeFile(Protocol):
    def __call__(
        self,
        tensors: Mapping[str, Weight | npt.NDArray[np.uint8]],
        path: Path,
        *,
        metadata: dict[str, str],
    ) -> None: ...


def _write_checkpoint(
    path: Path,
    tensors: Mapping[str, Weight],
    *,
    aliases: Mapping[str, str] | None = None,
    version: str = "1",
    fold: int | str = 0,
    metadata: Mapping[str, object] | None = None,
) -> None:
    """Create the documented fields directly, without depending on RadNN."""
    references = {key: key for key in tensors}
    references.update(aliases or {})
    state = {
        "network_weights": {
            "$type": "OrderedDict",
            "items": [[key, {"$type": "tensor", "name": ref}] for key, ref in references.items()],
            # A state dict can carry version attributes. They are never needed here.
            "attributes": {"_metadata": {"ignored": True}},
        },
        "trainer_name": "nnUNetTrainer",
        "init_args": {"configuration": "3d_fullres", "fold": fold, **(metadata or {})},
        "current_epoch": 9,
        "inference_allowed_mirroring_axes": {"$type": "tuple", "items": [0, 2]},
        # Non-inference state is not dereferenced, even if its tensor was stripped.
        "optimizer_state": {"$type": "tensor", "name": "unused"},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file = cast(_SaveSafeFile, import_module("safetensors.numpy").save_file)
    save_file(
        {**tensors, _STATE: np.frombuffer(json.dumps(state).encode("utf-8"), dtype=np.uint8)},
        path,
        metadata={"format": json.dumps("nnunetv2-checkpoint"), "format_version": version},
    )


@pytest.mark.metal
@pytest.mark.oracle
@pytest.mark.parametrize(("model_id", "dataset", "channel", "labels"), [
    ("nnunet-hepaticvessel", "Dataset008_HepaticVessel", "CT", {"Tumour": 2, "Vessel": 1}),
    ("nnunet-veela", "Dataset164_VEELA2025", "CT",
     {"liver": 1, "hepatic vessels": 2, "portal vessels": 3}),
    ("nnunet-atlas2023-liver", "Dataset097_atlas_bourgogne", "T1w", {"liver": 1, "tumour": 2}),
])
def test_named_hub_model_selects_fold_all_and_preserves_labels(
    tmp_path: Path, tiny_spec: PlainConvUNetSpec, tiny_model_plans: dict[str, object],
    model_id: str, dataset: str, channel: str, labels: dict[str, int],
) -> None:
    """Exercise local and cohort inference with a competing numbered fold present."""
    pytest.importorskip("torch")
    pytest.importorskip("dynamic_network_architectures")
    nib = import_module("nibabel")
    runner = {m.MODEL["id"]: m for m in (hepaticvessel, veela, atlas2023_liver)}[model_id]
    tiny_model_plans["dataset_name"] = dataset
    description = {
        "name": dataset, "channel_names": {"0": channel}, "file_ending": ".nii.gz",
        "labels": {"background": 0, **labels},
    }
    (tmp_path / "plans.json").write_text(json.dumps(tiny_model_plans))
    (tmp_path / "dataset.json").write_text(json.dumps(description))
    model = build_torch_plain_conv_unet(replace(tiny_spec, num_classes=len(labels) + 1), seed=87)
    weights = {
        key: cast(Weight, tensor.detach().cpu().numpy())
        for key, tensor in model.state_dict().items()
        if "all_modules" not in key and not key.startswith("decoder.encoder.")
    }
    _write_checkpoint(tmp_path / "fold_0" / _CHECKPOINT, {})
    _write_checkpoint(
        tmp_path / "fold_all" / _CHECKPOINT, weights, fold="all",
        metadata={"plans": tiny_model_plans, "dataset_json": description},
    )
    volume = tmp_path / "image.nii.gz"
    data = np.random.default_rng(18).normal(size=(9, 7, 8)).astype(np.float32)
    affine = np.diag([-1.0, -1.0, 1.5, 1.0])
    nib.save(nib.Nifti1Image(data, affine), volume)
    single = runner.run(image_path=volume, weights_path=tmp_path, output_dir=tmp_path / "single")
    with runner.load_model(weights_path=tmp_path) as loaded:
        batch = loaded.run(image_path=volume, output_dir=tmp_path / "batch")
    for result in (single, batch):
        assert result["details"]["folds"] == ["all"]
        assert result["details"]["mirroring_axes"] == [0, 2]
        assert result["artifacts"]["mask"]["grid_of"] == "image_path"
        assert result["details"].get("training_labels") == description["labels"]
        assert result["artifacts"]["mask"].get("labels") == result["details"]["labels"]
        names = {str(row["value"]): row["name"] for row in result["details"]["labels"]}
        assert names.pop("0") == "background"
        assert names == runner.MODEL.get("labels")
    mask = nib.load(single["outputs"]["mask"])
    np.testing.assert_array_equal(mask.affine, affine)
    np.testing.assert_array_equal(mask.dataobj, nib.load(batch["outputs"]["mask"]).dataobj)
    description["labels"] = {"background": 0, "wrong": 1}
    (tmp_path / "dataset.json").write_text(json.dumps(description))
    with pytest.raises(AssetNotReadyError, match="do not match the checkpoint"):
        runner.load_model(weights_path=tmp_path)


@pytest.mark.metal
@pytest.mark.oracle
def test_hub_special_contracts_unmirrored_region_ignore_and_multichannel(
    tmp_path: Path, tiny_spec: PlainConvUNetSpec, tiny_model_plans: dict[str, object],
) -> None:
    """Exercise unmirrored, region-based, ignore-label and multi-channel HubModel runners."""
    pytest.importorskip("torch")
    pytest.importorskip("dynamic_network_architectures")
    nib = import_module("nibabel")
    rng = np.random.default_rng(29)
    affine = np.diag([-1.0, -1.0, 1.5, 1.0])
    vol_a = tmp_path / "a.nii.gz"
    vol_b = tmp_path / "b.nii.gz"
    nib.save(nib.Nifti1Image(rng.normal(size=(9, 7, 8)).astype(np.float32), affine), vol_a)
    nib.save(nib.Nifti1Image(rng.normal(size=(9, 7, 8)).astype(np.float32), affine), vol_b)

    def make_folder(
        root: Path, dataset: str, channels: dict[str, str],
        labels: dict[str, int | list[int]], out_ch: int, *,
        regions_order: list[int] | None = None,
    ) -> None:
        root.mkdir()
        plans = json.loads(json.dumps(tiny_model_plans))
        plans["dataset_name"] = dataset
        cfg = plans["configurations"]["3d_fullres"]
        cfg["normalization_schemes"] = ["ZScoreNormalization"] * len(channels)
        cfg["use_mask_for_norm"] = [False] * len(channels)
        plans["foreground_intensity_properties_per_channel"] = {
            str(i): {} for i in range(len(channels))
        }
        desc: dict[str, object] = {
            "name": dataset, "channel_names": channels, "file_ending": ".nii.gz", "labels": labels,
        }
        if regions_order is not None:
            desc["regions_class_order"] = regions_order
        (root / "plans.json").write_text(json.dumps(plans))
        (root / "dataset.json").write_text(json.dumps(desc))
        model = build_torch_plain_conv_unet(
            replace(tiny_spec, input_channels=len(channels), num_classes=out_ch), seed=91,
        )
        weights = {
            key: cast(Weight, tensor.detach().cpu().numpy())
            for key, tensor in model.state_dict().items()
            if "all_modules" not in key and not key.startswith("decoder.encoder.")
        }
        _write_checkpoint(
            root / "fold_all" / _CHECKPOINT, weights, fold="all",
            metadata={"plans": plans, "dataset_json": desc},
        )

    # Unmirrored 23-class CTA model (AortaSeg24).
    aorta_dir = tmp_path / "aorta"
    aorta_labels: dict[str, int | list[int]] = {
        "background": 0, "Zone_0": 1, "Innominate": 2, "Zone_1": 3, "Left_Common_Carotid": 4,
        "Zone_2": 5, "Left_Subclavian_Artery": 6, "Zone_3": 7, "Zone_4": 8, "Zone_5": 9,
        "Zone_6": 10, "Celiac_Artery": 11, "Zone_7": 12, "SMA": 13, "Zone_8": 14,
        "Right_Renal_Artery": 15, "Left_Renal_Artery": 16, "Zone_9": 17,
        "Zone_10_R_(Right_Common_Iliac_Artery)": 18, "Zone_10_L_(Left_Common_Iliac_Artery)": 19,
        "Right_Internal_Iliac_Artery_Dice_Score": 20, "Left_Internal_Iliac_Artery_Dice_Score": 21,
        "Zone_11_R_(Right_External_Iliac_Artery)": 22,
        "Zone_11_L_(Left_External_Iliac_Artery)": 23,
    }
    make_folder(aorta_dir, "Dataset021_CTAAorta", {"0": "CTA"}, aorta_labels, 24)
    aorta_res = aortaseg2024.run(
        image_path=vol_a, weights_path=aorta_dir, output_dir=tmp_path / "aorta_out",
    )
    assert aorta_res["details"]["mirroring_axes"] == []

    # Region-based model (KiTS23) with regions_class_order validation.
    kits_dir = tmp_path / "kits"
    kits_labels: dict[str, int | list[int]] = {
        "background": 0, "kidney": [1, 2, 3], "masses": [2, 3], "tumor": 2,
    }
    make_folder(
        kits_dir, "Dataset220_KiTS2023", {"0": "CT"}, kits_labels, 3, regions_order=[1, 3, 2],
    )
    kits_res = kits2023.run(
        image_path=vol_a, weights_path=kits_dir, output_dir=tmp_path / "kits_out",
        use_mirroring=False,
    )
    assert kits_res["details"]["decoding"] == "sigmoid-region-threshold"
    with kits2023.load_model(weights_path=kits_dir, use_mirroring=False) as loaded:
        warm = loaded.run(image_path=vol_a, output_dir=tmp_path / "kits_warm")
    for result in (kits_res, warm):
        assert result["details"].get("training_labels") == kits_labels
        assert result["details"].get("regions_class_order") == [1, 3, 2]
        assert result["artifacts"]["mask"].get("labels") == [
            {"value": 0, "name": "background"},
            {"value": 1, "name": "kidney"},
            {"value": 2, "name": "kidney tumor"},
            {"value": 3, "name": "kidney cyst"},
        ]
    np.testing.assert_array_equal(
        nib.load(kits_res["outputs"]["mask"]).dataobj, nib.load(warm["outputs"]["mask"]).dataobj,
    )

    # Ignore-label model (TopCoW24): 14 outputs (background + 13 vessels; ignore=14 excluded).
    topcow_dir = tmp_path / "topcow"
    topcow_labels: dict[str, int | list[int]] = {
        "background": 0, "BA": 1, "R-PCA": 2, "L-PCA": 3, "R-ICA": 4, "R-MCA": 5, "L-ICA": 6,
        "L-MCA": 7, "R-Pcom": 8, "L-Pcom": 9, "Acom": 10, "R-ACA": 11, "L-ACA": 12, "3rd-A2": 13,
        "ignore": 14,
    }
    make_folder(topcow_dir, "Dataset244_TopCoW24", {"0": "MRA/CTA"}, topcow_labels, 14)
    topcow_res = topcow2024.run(
        image_path=vol_a, weights_path=topcow_dir, output_dir=tmp_path / "topcow_out",
        use_mirroring=False,
    )
    assert [row["value"] for row in topcow_res["details"]["labels"]] == list(range(14))
    assert topcow_res["details"].get("training_labels", {}).get("ignore") == 14

    # Multi-channel model (ISLES 2022) single + cohort parity.
    isles_dir = tmp_path / "isles"
    make_folder(
        isles_dir, "Dataset059_ISLES2022", {"0": "ADC", "1": "DWI"},
        {"background": 0, "lesion": 1}, 2,
    )
    isles_single = isles2022.run(
        image_paths={"adc": vol_a, "dwi": vol_b}, weights_path=isles_dir,
        output_dir=tmp_path / "isles_single", use_mirroring=False,
    )
    with isles2022.load_model(weights_path=isles_dir, use_mirroring=False) as loaded:
        isles_batch = loaded.run(
            image_paths={"adc": vol_a, "dwi": vol_b}, output_dir=tmp_path / "isles_batch",
        )
    for result in (isles_single, isles_batch):
        assert result["artifacts"]["mask"].get("grid_of") == "image_paths.adc"
        assert result["artifacts"]["mask"].get("labels") == [
            {"value": 0, "name": "background"}, {"value": 1, "name": "ischemic stroke lesion"},
        ]
        assert result["details"].get("training_labels") == {"background": 0, "lesion": 1}
    np.testing.assert_array_equal(
        nib.load(isles_single["outputs"]["mask"]).dataobj,
        nib.load(isles_batch["outputs"]["mask"]).dataobj,
    )


@pytest.mark.host
@pytest.mark.parametrize("swap", ["dataset", "checkpoint", "order", "loaded"])
def test_kits_rejects_reordered_training_regions_before_prediction(
    tmp_path: Path, swap: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Matching names and membership sets alone cannot establish output identities."""
    name = "Dataset220_KiTS2023"
    plans = {"dataset_name": name}
    dataset = {
        "name": name, "channel_names": {"0": "CT"}, "file_ending": ".nii.gz",
        "labels": {"background": 0, "kidney": [1, 2, 3], "masses": [2, 3], "tumor": 2},
        "regions_class_order": [1, 2, 3] if swap == "order" else [1, 3, 2],
    }
    reordered = {
        **dataset, "labels": {"background": 0, "masses": [2, 3], "kidney": [1, 2, 3], "tumor": 2},
    }
    (tmp_path / "plans.json").write_text(json.dumps(plans))
    (tmp_path / "dataset.json").write_text(json.dumps(reordered if swap == "dataset" else dataset))
    _write_checkpoint(
        tmp_path / "fold_all" / _CHECKPOINT, {}, fold="all",
        metadata={"plans": plans, "dataset_json": reordered if swap == "checkpoint" else dataset},
    )
    with pytest.raises(AssetNotReadyError, match=r"nnunet-kits2023.*region order"):
        if swap == "loaded":
            monkeypatch.setattr(
                "nnunet_mlx.runtime.runtime_info", lambda: SimpleNamespace(backend="test"),
            )
            monkeypatch.setattr("nnunet_mlx.runtime.import_mlx", lambda: (
                SimpleNamespace(reset_peak_memory=lambda: None, clear_cache=lambda: None), None,
            ))
            def swapped(*args: object, **kwargs: object) -> SimpleNamespace:
                return SimpleNamespace(dataset_json=reordered)

            monkeypatch.setattr("nnunet_mlx.model.folder.load_model_bundle", swapped)
            image = tmp_path / "image.nii.gz"
            nib = import_module("nibabel")
            nib.save(nib.Nifti1Image(np.zeros((4, 4, 4)), np.eye(4)), image)
            kits2023.run(image_path=image, weights_path=tmp_path, output_dir=tmp_path / "out")
        else:
            kits2023.load_model(weights_path=tmp_path)


def _no_legacy_reader(_source: Path) -> object:
    raise AssertionError("SafeTensors attempted to use the legacy checkpoint loader")


@pytest.mark.host
def test_radnn_resolves_aliases_without_loading_training_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(upstream, "_read_legacy_checkpoint", _no_legacy_reader)
    exact = np.array([0.5, -2.0, 1.0], dtype=np.float16)
    path = tmp_path / _CHECKPOINT
    _write_checkpoint(path, {"weights": exact}, aliases={"alias": "weights"})
    state = upstream.load_upstream_checkpoint(path)
    assert state.source_fold == 0
    assert state.trainer_name == "nnUNetTrainer" and state.configuration == "3d_fullres"
    assert state.mirroring_axes == (0, 2) and state.current_epoch == 9
    np.testing.assert_array_equal(state.network_weights["weights"], exact)
    assert state.network_weights["weights"] is state.network_weights["alias"]


@pytest.mark.host
@pytest.mark.parametrize(
    ("version", "aliases", "message"),
    [
        ("2", {}, "RadNN v1"),
        ("1", {"alias": "missing"}, "cannot read RadNN SafeTensors"),
        ("1", {"alias": _STATE}, "not weights"),
    ],
)
def test_radnn_incompatible_archive_does_not_retry_pth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: str,
    aliases: dict[str, str], message: str,
) -> None:
    monkeypatch.setattr(upstream, "_read_legacy_checkpoint", _no_legacy_reader)
    path = tmp_path / _CHECKPOINT
    path.with_suffix(".pth").write_bytes(b"irrelevant legacy sibling")
    _write_checkpoint(
        path, {"weights": np.ones((1,), dtype=np.float32)}, aliases=aliases, version=version
    )
    with pytest.raises(ContractError, match=message):
        upstream.load_upstream_checkpoint(path)


@pytest.mark.host
@pytest.mark.parametrize(
    ("metadata", "state", "message"),
    [
        ({}, b"{}", "RadNN v1"),
        ({"format": '"nnunetv2-checkpoint"', "format_version": "1"}, b"{", "cannot read RadNN"),
        (
            {"format": '"nnunetv2-checkpoint"', "format_version": "1"},
            b'{"network_weights":{},"network_weights":{}}',
            "duplicate fields",
        ),
    ],
)
def test_radnn_rejects_missing_format_or_malformed_state(
    tmp_path: Path, metadata: dict[str, str], state: bytes, message: str,
) -> None:
    save_file = cast(_SaveSafeFile, import_module("safetensors.numpy").save_file)
    path = tmp_path / _CHECKPOINT
    save_file({_STATE: np.frombuffer(state, dtype=np.uint8)}, path, metadata=metadata)
    with pytest.raises(ContractError, match=message):
        upstream.load_upstream_checkpoint(path)


@pytest.mark.host
def test_radnn_rejects_conflicting_encoder_alias(tmp_path: Path) -> None:
    path = tmp_path / _CHECKPOINT
    key = "encoder.stages.0.0.convs.0.conv.weight"
    _write_checkpoint(
        path,
        {key: np.zeros(1, dtype=np.float32), "bad_weight": np.ones(1, dtype=np.float32)},
        aliases={f"decoder.{key}": "bad_weight"},
    )
    with pytest.raises(ContractError, match="conflicting RadNN encoder alias"):
        upstream.load_upstream_checkpoint(path)


@pytest.mark.host
def test_radnn_keeps_unambiguous_legacy_layer_alias(tmp_path: Path) -> None:
    path = tmp_path / _CHECKPOINT
    layer = "encoder.stages.0.0.convs.0"
    key, alias = f"{layer}.conv.weight", f"{layer}.all_modules.0.weight"
    _write_checkpoint(path, {key: np.zeros(1, dtype=np.float32)}, aliases={alias: key})
    checkpoint = upstream.load_upstream_checkpoint(path)
    assert checkpoint.network_weights[alias] is checkpoint.network_weights[key]


@pytest.mark.oracle
def test_explicit_pth_keeps_restricted_torch_loader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    path = tmp_path / "checkpoint_final.pth"
    torch.save({
        "network_weights": {"parameter": torch.ones(1)},
        "init_args": {"configuration": "3d_fullres"},
        "trainer_name": "nnUNetTrainer",
    }, path)
    load = torch.load

    def checked(source: Path, *, map_location: str, weights_only: bool) -> object:
        assert source == path and map_location == "cpu" and weights_only is True
        return load(source, map_location=map_location, weights_only=weights_only)

    monkeypatch.setattr(torch, "load", checked)
    state = upstream.load_upstream_checkpoint(path)
    assert state.configuration == "3d_fullres" and state.source_fold is None


@pytest.mark.metal
@pytest.mark.oracle
def test_radnn_checkpoint_converts_native_logits_and_masks(
    tmp_path: Path,
    tiny_two_class_spec: PlainConvUNetSpec,
    tiny_model_plans: dict[str, object],
    tiny_model_dataset: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("dynamic_network_architectures")
    from nnunet_mlx.model.folder import load_model_bundle
    from nnunet_mlx.runtime import import_mlx

    monkeypatch.setattr(upstream, "_read_legacy_checkpoint", _no_legacy_reader)
    model = build_torch_plain_conv_unet(tiny_two_class_spec, seed=771)
    # Keep the canonical entries; the real RadNN native encoder no longer
    # repeats the deprecated upstream aliases in its state dict.
    weights: dict[str, Weight] = {
        key: cast(Weight, tensor.detach().cpu().numpy())
        for key, tensor in model.state_dict().items()
        if "all_modules" not in key and not key.startswith("decoder.encoder.")
    }
    plans = tiny_model_plans
    configurations = cast(dict[str, object], plans["configurations"])
    base = cast(dict[str, object], configurations["base"])
    architecture = cast(dict[str, object], base["architecture"])
    cast(dict[str, object], architecture["arch_kwargs"])["n_stages"] = 2
    source = tmp_path / "radnn"
    archive = source / "fold_0" / _CHECKPOINT
    _write_checkpoint(archive, weights)
    (source / "plans.json").write_text(json.dumps(plans), encoding="utf-8")
    (source / "dataset.json").write_text(json.dumps(tiny_model_dataset), encoding="utf-8")
    destination = tmp_path / "mlx"
    assert upstream.convert_trained_model(
        source, destination, checkpoint_name=_CHECKPOINT
    ).folds == (0,)
    bundle = load_model_bundle(destination, configuration="3d_fullres", folds=(0,))
    assert bundle.mirroring_axes == (0, 2)
    mx, _ = import_mlx()
    values = np.random.default_rng(11).standard_normal((1, 1, 8, 8, 8), dtype=np.float32)
    with torch.inference_mode():
        expected = cast(npt.NDArray[np.float32], model(torch.from_numpy(values)).numpy())
    actual = np.moveaxis(host_array(bundle.models[0](mx.array(np.moveaxis(values, 1, -1)))), -1, 1)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(actual.argmax(axis=1), expected.argmax(axis=1))

    _write_checkpoint(archive, weights, fold=1)
    wrong_destination = tmp_path / "wrong"
    with pytest.raises(ContractError, match="records fold 1, not fold 0"):
        upstream.convert_trained_model(source, wrong_destination, checkpoint_name=_CHECKPOINT)
    assert not wrong_destination.exists()

    _write_checkpoint(archive, weights)
    tiny_model_dataset["channel_names"] = {"0": "CT", "1": "CT"}
    (source / "dataset.json").write_text(json.dumps(tiny_model_dataset), encoding="utf-8")
    with pytest.raises(ContractError, match="weights do not match the network"):
        upstream.convert_trained_model(source, wrong_destination, checkpoint_name=_CHECKPOINT)
    assert not wrong_destination.exists()


@pytest.mark.metal
@pytest.mark.oracle
def test_load_model_bundle_reads_radnn_safetensors_in_place(
    tmp_path: Path,
    tiny_two_class_spec: PlainConvUNetSpec,
    tiny_model_plans: dict[str, object],
    tiny_model_dataset: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("dynamic_network_architectures")
    from nnunet_mlx.model.folder import auto_detect_folds, load_model_bundle
    from nnunet_mlx.runtime import import_mlx

    monkeypatch.setattr(upstream, "_read_legacy_checkpoint", _no_legacy_reader)
    plans = tiny_model_plans
    configurations = cast(dict[str, object], plans["configurations"])
    base = cast(dict[str, object], configurations["base"])
    architecture = cast(dict[str, object], base["architecture"])
    cast(dict[str, object], architecture["arch_kwargs"])["n_stages"] = 2

    torch_models = [build_torch_plain_conv_unet(tiny_two_class_spec, seed=771 + i) for i in (0, 1)]
    source = tmp_path / "radnn"
    source.mkdir()
    (source / "plans.json").write_text(json.dumps(plans), encoding="utf-8")
    (source / "dataset.json").write_text(json.dumps(tiny_model_dataset), encoding="utf-8")
    for fold, torch_model in enumerate(torch_models):
        weights: dict[str, Weight] = {
            key: cast(Weight, tensor.detach().cpu().numpy())
            for key, tensor in torch_model.state_dict().items()
            if "all_modules" not in key and not key.startswith("decoder.encoder.")
        }
        _write_checkpoint(source / f"fold_{fold}" / _CHECKPOINT, weights, fold=fold)

    bundle = load_model_bundle(source)
    assert bundle.plans.configuration.name == "3d_fullres"
    assert bundle.folds == (0, 1)
    assert bundle.mirroring_axes == (0, 2)

    mx, _ = import_mlx()
    values = np.random.default_rng(19).standard_normal((1, 1, 8, 8, 8), dtype=np.float32)
    mlx_input = mx.array(np.moveaxis(values, 1, -1))
    with torch.inference_mode():
        expected = [
            cast(npt.NDArray[np.float32], model(torch.from_numpy(values)).numpy())
            for model in torch_models
        ]
    # Run fold 0, fold 1, and fold 0 again to exercise multi-fold in-place reload.
    for index in (0, 1, 0):
        actual = np.moveaxis(host_array(bundle.models[index](mlx_input)), -1, 1)
        np.testing.assert_allclose(actual, expected[index], rtol=1e-5, atol=1e-5)
        np.testing.assert_array_equal(actual.argmax(axis=1), expected[index].argmax(axis=1))

    # End-to-end generic runner and cohort on the unconverted v1 SafeTensors folder.
    from nnunet_mlx.named_models import folder as folder_runner

    nib = import_module("nibabel")
    case_path = tmp_path / "case_0000.nii.gz"
    nib.save(nib.Nifti1Image(values[0, 0], np.eye(4)), case_path)
    single = folder_runner.run(
        weights_path=source,
        image_path=case_path,
        output_dir=tmp_path / "direct_out",
        use_mirroring=False,
    )
    assert single["artifacts"]["mask"].get("grid_of") == "image_path"
    assert cast(dict[str, object], single["details"])["configuration"] == "3d_fullres"
    assert cast(dict[str, object], single["details"])["folds"] == [0, 1]
    with folder_runner.load_model(weights_path=source, use_mirroring=False) as loaded:
        cohort = loaded.run(image_paths=[case_path], output_dir=tmp_path / "cohort_out")
    assert cohort["artifacts"]["mask"].get("grid_of") == "image_paths.0"
    np.testing.assert_array_equal(
        np.asarray(nib.load(single["outputs"]["mask"]).dataobj),
        np.asarray(nib.load(cohort["outputs"]["mask"]).dataobj),
    )

    # Mutating a validated checkpoint on disk must fail on the next fold switch.
    fold_1_file = source / "fold_1" / _CHECKPOINT
    _write_checkpoint(
        fold_1_file,
        {
            key: cast(Weight, tensor.detach().cpu().numpy())
            for key, tensor in torch_models[0].state_dict().items()
            if "all_modules" not in key and not key.startswith("decoder.encoder.")
        },
        fold=1,
    )
    with pytest.raises(ContractError, match="changed after bundle validation"):
        bundle.models[1](mlx_input)

    # fold_all fallback when no numeric fold exists.
    all_only = tmp_path / "all_only"
    _write_checkpoint(
        all_only / "fold_all" / _CHECKPOINT,
        {"w": np.ones((1,), dtype=np.float32)},
    )
    assert auto_detect_folds(all_only, checkpoint_name="checkpoint_final") == ("all",)

    # Reject ambiguous fold containing both MLX directory and SafeTensors file.
    (source / "fold_0" / "checkpoint_final").mkdir()
    with pytest.raises(ContractError, match="keep only one"):
        load_model_bundle(source)
    (source / "fold_0" / "checkpoint_final").rmdir()

    # Reject mixed formats across folds.
    converted = tmp_path / "converted"
    upstream.convert_trained_model(source, converted, folds=(0,), checkpoint_name=_CHECKPOINT)
    (source / "fold_0" / _CHECKPOINT).unlink()
    (converted / "fold_0" / "checkpoint_final").rename(source / "fold_0" / "checkpoint_final")
    with pytest.raises(ContractError, match="cannot mix MLX and SafeTensors"):
        load_model_bundle(source)


@pytest.mark.host
@pytest.mark.parametrize(
    ("half", "alias_kind", "conflict"),
    [
        (False, "decoder.encoder", False),
        (True, "decoder.encoder", True),
        (False, "all_modules", False),
        (True, "all_modules", True),
    ],
)
@settings(max_examples=4, deadline=None, derandomize=True)
@given(
    axes=st.lists(st.integers(0, 2), unique=True, max_size=3).map(sorted),
    shape=st.tuples(st.integers(1, 3), st.integers(1, 4)),
)
def test_radnn_checkpoint_resolves_aliases_and_rejects_conflicts_property(
    half: bool,
    axes: list[int],
    alias_kind: str,
    conflict: bool,
    shape: tuple[int, int],
) -> None:
    """Resolve RadNN v1 aliases by identity and reject conflicting targets."""
    from tempfile import TemporaryDirectory

    from nnunet_mlx.storage.radnn_checkpoint import (
        read_radnn_checkpoint,
        read_radnn_checkpoint_metadata,
    )

    dtype = np.float16 if half else np.float32
    rng = np.random.default_rng(79)
    main_w = cast(Weight, rng.normal(size=shape).astype(dtype))
    other_w = cast(Weight, rng.normal(size=shape).astype(dtype))
    key = "encoder.stages.0.0.convs.0.conv.weight"
    alias = (
        f"decoder.{key}"
        if alias_kind == "decoder.encoder"
        else "encoder.stages.0.0.convs.0.all_modules.0.weight"
    )
    target = "other" if conflict else key

    with TemporaryDirectory() as directory:
        path = Path(directory) / _CHECKPOINT
        state = {
            "network_weights": {
                "$type": "OrderedDict",
                "items": [
                    [key, {"$type": "tensor", "name": key}],
                    ["other", {"$type": "tensor", "name": "other"}],
                    [alias, {"$type": "tensor", "name": target}],
                ],
            },
            "trainer_name": "nnUNetTrainer",
            "init_args": {"configuration": "3d_fullres", "fold": 0},
            "current_epoch": 5,
            "inference_allowed_mirroring_axes": {"$type": "tuple", "items": axes},
        }
        save_file = cast(_SaveSafeFile, import_module("safetensors.numpy").save_file)
        save_file(
            {
                key: main_w,
                "other": other_w,
                _STATE: np.frombuffer(json.dumps(state).encode("utf-8"), dtype=np.uint8),
            },
            path,
            metadata={"format": json.dumps("nnunetv2-checkpoint"), "format_version": "1"},
        )
        meta = read_radnn_checkpoint_metadata(path)
        assert meta["inference_allowed_mirroring_axes"] == tuple(axes)
        if conflict:
            with pytest.raises(ContractError, match="conflicting RadNN"):
                read_radnn_checkpoint(path)
        else:
            loaded = read_radnn_checkpoint(path)
            weights = cast(dict[str, Weight], loaded["network_weights"])
            assert weights[alias] is weights[key]
            np.testing.assert_array_equal(weights[key], main_w)


@pytest.mark.host
def test_radnn_checkpoint_converts_recursion_error_and_rejects_bad_weights_keys(
    tmp_path: Path,
) -> None:
    """Wrap RecursionError as ContractError and reject invalid weight keys/arrays."""
    from nnunet_mlx.storage.radnn_checkpoint import read_radnn_checkpoint_metadata
    from nnunet_mlx.storage.weights import convert_state_dict, map_key_and_layout

    save_file = cast(_SaveSafeFile, import_module("safetensors.numpy").save_file)
    path = tmp_path / _CHECKPOINT
    # Python 3.14 parses JSON nested about 100,000 deep; 2,000,000 levels still
    # overflow and stay under the 16 MiB state limit.
    nested = b'{"a":' * 2_000_000 + b"0" + b"}" * 2_000_000
    save_file(
        {_STATE: np.frombuffer(nested, dtype=np.uint8)},
        path,
        metadata={"format": json.dumps("nnunetv2-checkpoint"), "format_version": "1"},
    )
    with pytest.raises(ContractError, match="cannot read RadNN"):
        read_radnn_checkpoint_metadata(path)

    weight = np.zeros((1, 1, 3, 3, 3), dtype=np.float32)
    assert map_key_and_layout("decoder.stages.0.bogus.0.conv.weight", weight) is None
    assert map_key_and_layout("encoder.stages.².0.convs.0.conv.weight", weight) is None
    with pytest.raises(ContractError, match="unsupported nnU-Net checkpoint key"):
        convert_state_dict({"all_modules_extra": np.ones(1, dtype=np.float32)})
    with pytest.raises(ContractError, match="real values"):
        convert_state_dict({"decoder.seg_layers.0.bias": np.array([1 + 2j], dtype=np.complex64)})
