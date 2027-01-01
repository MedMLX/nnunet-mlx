"""Upstream conversion cache paths stay inside the selected model entry."""

from __future__ import annotations

import errno
import json
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import cast

import pytest

from nnunet_mlx.errors import ContractError
from nnunet_mlx.storage import upstream

pytestmark = pytest.mark.host


def test_cached_conversion_normalizes_parent_components_in_cache_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A trailing parent component normalizes to the trainer entry without touching neighbors."""
    trained = tmp_path / "Dataset001" / "Trainer"
    fold = trained / "fold_0"
    fold.mkdir(parents=True)
    (fold / upstream.UPSTREAM_CHECKPOINT).write_bytes(b"test checkpoint")
    child = trained / "child"
    child.mkdir()
    source = child / ".."
    cache = tmp_path / "cache"
    converted = cache / "converted"
    (converted / "child").mkdir(parents=True)
    neighbor = converted / "keep.txt"
    neighbor.write_text("keep", encoding="utf-8")

    def convert(
        _folder: Path, destination: Path, *, folds: Sequence[int | str], checkpoint_name: str
    ) -> None:
        destination.mkdir(parents=True)

    monkeypatch.setattr(upstream, "convert_trained_model", convert)

    result = upstream.cached_conversion(source, folds=None, cache=cache)

    assert result == converted / "Dataset001" / "Trainer"
    assert neighbor.read_text(encoding="utf-8") == "keep"


@pytest.mark.parametrize("ancestor", ["converted", "dataset"])
def test_cached_conversion_rejects_symlinked_cache_ancestor(
    tmp_path: Path, ancestor: str
) -> None:
    source = tmp_path / "source" / "Dataset001" / "Trainer"
    fold = source / "fold_0"
    fold.mkdir(parents=True)
    (fold / upstream.UPSTREAM_CHECKPOINT).write_bytes(b"test checkpoint")
    cache = tmp_path / "cache"
    cache.mkdir()
    outside = tmp_path / "outside"
    if ancestor == "converted":
        target = outside / "Dataset001" / "Trainer"
        (cache / "converted").symlink_to(outside, target_is_directory=True)
    else:
        target = outside / "Trainer"
        converted = cache / "converted"
        converted.mkdir()
        (converted / "Dataset001").symlink_to(outside, target_is_directory=True)
    target.mkdir(parents=True)
    sentinel = target / "keep.txt"
    sentinel.write_text("outside cache", encoding="utf-8")

    with pytest.raises(ContractError):
        upstream.cached_conversion(source, folds=None, cache=cache)

    assert sentinel.read_text(encoding="utf-8") == "outside cache"


@pytest.mark.parametrize("relation", ["equal", "symlink", "ancestor", "inside", "dependency"])
def test_cache_refuses_source_overlap_before_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, relation: str,
) -> None:
    cache = tmp_path / "cache"
    outside = tmp_path / "work" / "Dataset001" / "Trainer"
    target = cache / "converted" / outside.parent.name / outside.name
    model = outside
    if relation == "equal":
        model = target
    elif relation in ("symlink", "ancestor"):
        model = target if relation == "symlink" else target / "nested"
        model.mkdir(parents=True)
        outside.parent.mkdir(parents=True)
        outside.symlink_to(model, target_is_directory=True)
    elif relation == "inside":
        cache = outside / "cache"
    checkpoint = model / "fold_0" / "checkpoint_final.safetensors"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"preserve original model")
    if relation == "dependency":
        target.mkdir(parents=True)
        dependency = target / "source-plans.json"
        dependency.write_bytes(b"preserve original source dependency")
        (model / "plans.json").symlink_to(dependency)
    source = outside if relation in ("symlink", "ancestor") else model

    def no_delete(_path: Path) -> None:
        pytest.fail("cache must not try to remove its source or dependencies")

    monkeypatch.setattr(upstream.shutil, "rmtree", no_delete)
    with pytest.raises(ContractError, match="cache overlaps trained model files"):
        upstream.cached_conversion(source, folds=None, cache=cache, checkpoint_name=checkpoint.name)
    assert checkpoint.read_bytes() == b"preserve original model"
    if relation == "dependency":
        assert (model / "plans.json").read_bytes() == b"preserve original source dependency"
    assert not list(cache.glob("converted/*/.*.conversion.lock"))


@pytest.mark.parametrize(
    "ownership",
    ["absent", "wrong_source", "marker_link", "marker_only", "manifest_invalid", "manifest_link",
     "other_manifest"],
)
def test_conversion_leaves_unowned_target_untouched(
    tmp_path: Path, ownership: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source" / "Dataset001" / "Trainer"
    checkpoint = source / "fold_0" / "checkpoint_final.safetensors"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"trained source")
    cache = tmp_path / "cache"
    existing = cache / "converted" / "Dataset001" / "Trainer"
    existing.mkdir(parents=True)
    payload = existing / "notes.txt"
    payload.write_bytes(b"user not a conversion")
    marker = existing / ".source"
    manifest = existing / "conversion.json"
    fields = dict.fromkeys(
        ("engine_version", "configuration", "source_profile", "architecture", "spatial_dims",
         "folds"),
    )
    conversion = json.dumps(
        fields | {"folds": [{"fold": 0, "source_checkpoint": checkpoint.name}]}
    )
    if ownership in ("absent", "wrong_source", "marker_link"):
        manifest.write_text(conversion, encoding="utf-8")
    if ownership == "marker_link":
        external_marker = tmp_path / "source-marker.txt"
        external_marker.write_text(str(source) + "\n", encoding="utf-8")
        marker.symlink_to(external_marker)
    elif ownership == "wrong_source":
        marker.write_text("/different/model\n", encoding="utf-8")
    elif ownership != "absent":
        marker.write_text(str(source) + "\n", encoding="utf-8")
    if ownership == "manifest_invalid":
        manifest.write_text("{", encoding="utf-8")
    if ownership == "other_manifest":
        # Another tool's conversion.json may share every field name.
        manifest.write_text(json.dumps(fields), encoding="utf-8")
    if ownership == "manifest_link":
        external_manifest = tmp_path / "conversion-manifest.json"
        external_manifest.write_text(conversion, encoding="utf-8")
        manifest.symlink_to(external_manifest)

    def no_delete(_path: Path) -> None:
        pytest.fail("unowned target must never be removed")

    monkeypatch.setattr(upstream.shutil, "rmtree", no_delete)
    with pytest.raises(ContractError, match="unowned conversion cache"):
        upstream.cached_conversion(source, folds=None, cache=cache, checkpoint_name=checkpoint.name)
    assert payload.read_bytes() == b"user not a conversion"
    assert checkpoint.read_bytes() == b"trained source"
    assert not list(existing.parent.glob(".*.conversion.lock"))


@pytest.mark.parametrize(
    "refresh", ["healthy", "missing_payload", "converter_error", "no_park", "no_publish",
                "target_race", "user_file"]
)
def test_conversion_refresh_retains_only_unrecognized_files_or_failed_rollbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, refresh: str,
    tiny_model_plans: dict[str, object], tiny_model_dataset: dict[str, object],
) -> None:
    source = tmp_path / "source" / "Dataset001" / "Trainer"
    checkpoint = source / "fold_0" / "checkpoint_final.safetensors"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"trained source")
    (source / "plans.json").write_text(json.dumps(tiny_model_plans), encoding="utf-8")
    (source / "dataset.json").write_text(json.dumps(tiny_model_dataset), encoding="utf-8")
    cache = tmp_path / "cache"
    target = cache / "converted" / "Dataset001" / "Trainer"
    epochs: list[bytes] = []

    def convert(
        folder: Path, destination: Path, *, folds: Sequence[int | str], checkpoint_name: str
    ) -> None:
        assert folder == source and folds == (0,) and checkpoint_name == checkpoint.name
        model_version = checkpoint.read_bytes()
        epochs.append(model_version)
        _write_fake_conversion(destination, checkpoint, tiny_model_plans, tiny_model_dataset,
                               checkpoint_name)
        if refresh == "converter_error" and len(epochs) > 1:
            raise ContractError("synthetic converter failed after staging")

    monkeypatch.setattr(upstream, "convert_trained_model", convert)

    def cached() -> Path:
        return upstream.cached_conversion(source, folds=None, cache=cache,
                                          checkpoint_name=checkpoint.name)

    assert cached() == target
    assert cached() == target  # the real, unchanged manifest should supply a hit
    assert epochs == [b"trained source"]
    old_path = Path("fold_0/checkpoint_final/weights.safetensors")
    assert (target / old_path).read_bytes() == b"trained source"
    if refresh == "user_file":
        (target / "notes.txt").write_text("keep")
    if refresh == "missing_payload":
        (target / old_path).unlink()
        next_weights = b"trained source"
    else:
        next_weights = b"new native training result"
        checkpoint.write_bytes(next_weights)
    rename = cast(Callable[[Path, Path], None], vars(upstream)["_rename_cache_exclusive"])

    def maybe_block(a: Path, b: Path) -> None:
        if a == target and refresh == "no_park":
            raise OSError(errno.ENOTSUP, "exclusive rename unsupported")
        if b == target and ".conversion-" in str(a):
            if refresh == "no_publish":
                raise OSError(errno.ENOTSUP, "exclusive rename unsupported")
            if refresh == "target_race":
                b.mkdir()  # An empty non-cooperating target appears just before the syscall.
        rename(a, b)

    monkeypatch.setattr(upstream, "_rename_cache_exclusive", maybe_block)
    if refresh in ("healthy", "missing_payload", "user_file"):
        assert cached() == target
        assert (target / old_path).read_bytes() == next_weights
        assert cached() == target
    else:
        with pytest.raises(ContractError):
            cached()
        if refresh == "target_race":
            assert target.is_dir() and not tuple(target.iterdir())
        else:
            assert (target / old_path).read_bytes() == b"trained source"
    backups = list(target.parent.glob(f".{target.name}.previous-*/{target.name}"))
    if refresh in ("user_file", "target_race"):
        assert len(backups) == 1
        assert (backups[0] / old_path).read_bytes() == b"trained source"
        if refresh == "user_file":
            assert (backups[0] / "notes.txt").read_text() == "keep"
    else:
        assert backups == []
    assert not list(target.parent.glob(".conversion-*"))
    assert epochs == [b"trained source", next_weights]
    assert checkpoint.read_bytes() == next_weights


def test_resolve_results_folder_rejects_traversal_and_resolves_id(tmp_path: Path) -> None:
    """Reject traversal and non-ASCII digits in results components while admitting valid IDs."""
    results = tmp_path / "results"
    model = results / "Dataset003_Liver" / "nnUNetTrainer__nnUNetPlans__3d_fullres"
    model.mkdir(parents=True)
    assert (
        upstream.resolve_results_folder("3", configuration="3d_fullres", results=results) == model
    )

    for field in ("dataset", "trainer", "plans", "configuration"):
        for bad_component in ("", ".", "..", "a/b", "a\\b"):
            kwargs = {
                "dataset": "3",
                "configuration": "3d_fullres",
                "trainer": "nnUNetTrainer",
                "plans": "nnUNetPlans",
            }
            kwargs[field] = bad_component
            with pytest.raises(ContractError, match="path component"):
                upstream.resolve_results_folder(
                    kwargs["dataset"],
                    configuration=kwargs["configuration"],
                    trainer=kwargs["trainer"],
                    plans=kwargs["plans"],
                    results=results,
                )
    with pytest.raises(ContractError):
        upstream.resolve_results_folder("\u0663", configuration="3d_fullres", results=results)


def test_cached_conversion_tracks_metadata_edits_and_repairs_missing_payloads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tiny_model_plans: dict[str, object],
    tiny_model_dataset: dict[str, object],
) -> None:
    """Invalidate the cache when source plans/dataset change or any required payload is missing."""
    source = tmp_path / "Dataset999" / "trained"
    checkpoint = source / "fold_0" / "checkpoint_final.pth"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"weights")
    (source / "plans.json").write_text(json.dumps(tiny_model_plans), encoding="utf-8")
    (source / "dataset.json").write_text(json.dumps(tiny_model_dataset), encoding="utf-8")
    cache = tmp_path / "cache"
    conversions = 0

    def convert(
        folder: Path, destination: Path, *, folds: tuple[int | str, ...] | None = None,
        checkpoint_name: str = "checkpoint_final.pth", **_options: object,
    ) -> None:
        nonlocal conversions
        conversions += 1
        _write_fake_conversion(
            destination, folder / "fold_0" / checkpoint_name,
            json.loads((folder / "plans.json").read_text(encoding="utf-8")),
            json.loads((folder / "dataset.json").read_text(encoding="utf-8")),
            checkpoint_name,
        )

    monkeypatch.setattr(upstream, "convert_trained_model", convert)
    target = upstream.cached_conversion(source, folds=None, cache=cache)
    assert conversions == 1
    assert upstream.cached_conversion(source, folds=None, cache=cache) == target
    assert conversions == 1

    # Editing source plans.json or dataset.json forces reconversion.
    updated_plans = json.loads(json.dumps(tiny_model_plans))
    updated_plans["configurations"]["3d_fullres"]["spacing"] = [2.0, 2.0, 2.0]
    (source / "plans.json").write_text(json.dumps(updated_plans), encoding="utf-8")
    upstream.cached_conversion(source, folds=None, cache=cache)
    assert conversions == 2
    assert json.loads((target / "plans.json").read_text(encoding="utf-8")) == updated_plans

    updated_dataset = {**tiny_model_dataset, "labels": {"background": 0, "updated": 1}}
    (source / "dataset.json").write_text(json.dumps(updated_dataset), encoding="utf-8")
    upstream.cached_conversion(source, folds=None, cache=cache)
    assert conversions == 3
    assert json.loads((target / "dataset.json").read_text(encoding="utf-8")) == updated_dataset

    # Deleting any required payload forces cache repair.
    for relative in (
        Path("fold_0/checkpoint_final/weights.safetensors"),
        Path("fold_0/checkpoint_final/state.json"),
        Path("plans.json"),
        Path("dataset.json"),
    ):
        (target / relative).unlink()
        before = conversions
        upstream.cached_conversion(source, folds=None, cache=cache)
        assert conversions == before + 1
        assert (target / relative).is_file()


def _write_fake_conversion(
    destination: Path,
    source_checkpoint: Path,
    plans: dict[str, object],
    dataset: dict[str, object],
    checkpoint_name: str,
) -> None:
    native = destination / "fold_0" / "checkpoint_final"
    native.mkdir(parents=True)
    (native / "weights.safetensors").write_bytes(source_checkpoint.read_bytes())
    (native / "state.json").write_text("{}", encoding="utf-8")
    (destination / "plans.json").write_text(json.dumps(plans), encoding="utf-8")
    (destination / "dataset.json").write_text(json.dumps(dataset), encoding="utf-8")
    st = source_checkpoint.stat()
    (destination / "conversion.json").write_text(json.dumps({
        "conversion_contract_version": upstream.CONVERSION_CONTRACT_VERSION,
        "source_plans": plans, "source_dataset": dataset,
        "engine_version": "0.12.0", "configuration": "3d_fullres",
        "source_profile": "nnunet-v2.8.1-default", "spatial_dims": 3,
        "architecture": "dynamic_network_architectures.architectures.unet.PlainConvUNet",
        "folds": [{
            "fold": 0, "checkpoint": "checkpoint_final",
            "source_checkpoint": checkpoint_name,
            "source_size_bytes": st.st_size, "source_mtime_ns": st.st_mtime_ns,
            "source_device": st.st_dev, "source_inode": st.st_ino,
            "source_ctime_ns": st.st_ctime_ns,
        }],
    }), encoding="utf-8")


def test_cached_conversion_disambiguates_parent_roots_and_checkpoint_switches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tiny_model_plans: dict[str, object],
    tiny_model_dataset: dict[str, object],
) -> None:
    """Keep distinct parent roots and -chk checkpoints in separate cache entries."""
    source_a = tmp_path / "root_a" / "Dataset001" / "Trainer"
    source_b = tmp_path / "root_b" / "Dataset001" / "Trainer"
    for source, name in (
        (source_a, "checkpoint_final.pth"),
        (source_a, "checkpoint_best.pth"),
        (source_b, "checkpoint_final.pth"),
    ):
        (source / "fold_0").mkdir(parents=True, exist_ok=True)
        (source / "fold_0" / name).write_bytes(f"{source}:{name}".encode())
        (source / "plans.json").write_text(json.dumps(tiny_model_plans), encoding="utf-8")
        (source / "dataset.json").write_text(json.dumps(tiny_model_dataset), encoding="utf-8")

    calls: list[tuple[Path, str]] = []

    def fake_convert(
        folder: Path, destination: Path, *, folds: Sequence[int | str], checkpoint_name: str,
    ) -> None:
        assert folds == (0,)
        calls.append((folder, checkpoint_name))
        _write_fake_conversion(
            destination,
            folder / "fold_0" / checkpoint_name,
            tiny_model_plans,
            tiny_model_dataset,
            checkpoint_name,
        )

    monkeypatch.setattr(upstream, "convert_trained_model", fake_convert)
    cache = tmp_path / "cache"

    entry_a_final = upstream.cached_conversion(
        source_a, folds=None, checkpoint_name="checkpoint_final.pth", cache=cache,
    )
    entry_b_final = upstream.cached_conversion(
        source_b, folds=None, checkpoint_name="checkpoint_final.pth", cache=cache,
    )
    entry_a_best = upstream.cached_conversion(
        source_a, folds=None, checkpoint_name="checkpoint_best.pth", cache=cache,
    )

    assert entry_a_final == cache / "converted" / "Dataset001" / "Trainer"
    assert len({entry_a_final, entry_b_final, entry_a_best}) == 3
    assert upstream.cached_conversion(
        source_a, folds=None, checkpoint_name="checkpoint_final.pth", cache=cache,
    ) == entry_a_final
    assert upstream.cached_conversion(
        source_b, folds=None, checkpoint_name="checkpoint_final.pth", cache=cache,
    ) == entry_b_final
    assert upstream.cached_conversion(
        source_a, folds=None, checkpoint_name="checkpoint_best.pth", cache=cache,
    ) == entry_a_best
    assert len(calls) == 3


def test_conversion_cache_detects_timestamp_preserving_checkpoint_replacement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tiny_model_plans: dict[str, object],
    tiny_model_dataset: dict[str, object],
) -> None:
    """Inode/ctime stamps detect same-size, same-mtime checkpoint replacements."""
    source = tmp_path / "source" / "Dataset001" / "Trainer"
    chk = source / "fold_0" / "checkpoint_final.safetensors"
    chk.parent.mkdir(parents=True)
    chk.write_bytes(b"version-1")
    (source / "plans.json").write_text(json.dumps(tiny_model_plans), encoding="utf-8")
    (source / "dataset.json").write_text(json.dumps(tiny_model_dataset), encoding="utf-8")
    calls = 0

    def fake_convert(
        folder: Path, destination: Path, *, folds: Sequence[int | str], checkpoint_name: str,
    ) -> None:
        nonlocal calls
        calls += 1
        _write_fake_conversion(
            destination, folder / "fold_0" / checkpoint_name,
            tiny_model_plans, tiny_model_dataset, checkpoint_name,
        )

    monkeypatch.setattr(upstream, "convert_trained_model", fake_convert)
    cache = tmp_path / "cache"
    target = upstream.cached_conversion(source, folds=None, checkpoint_name=chk.name, cache=cache)
    assert calls == 1

    replacement = tmp_path / "replacement"
    replacement.write_bytes(b"version-2")
    st = chk.stat()
    os.utime(replacement, ns=(st.st_atime_ns, st.st_mtime_ns))
    replacement.replace(chk)
    assert (chk.stat().st_size, chk.stat().st_mtime_ns) == (st.st_size, st.st_mtime_ns)

    upstream.cached_conversion(source, folds=None, checkpoint_name=chk.name, cache=cache)
    assert calls == 2
    saved = (target / "fold_0" / "checkpoint_final" / "weights.safetensors").read_bytes()
    assert saved == b"version-2"


def test_storage_filesystem_cases_and_labels_contracts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tiny_model_plans: dict[str, object],
    tiny_model_dataset: dict[str, object],
) -> None:
    """Validate path component, symlink/OSError filesystem, case suffix, and label contracts."""
    from nnunet_mlx.data.cases import discover_input_cases
    from nnunet_mlx.data.labels import parse_dataset_label_semantics
    from nnunet_mlx.storage.conversion import read_conversion_manifest
    from nnunet_mlx.storage.filesystem import write_new_directory

    # Dangling symlink rejected by write_new_directory, and OSError on replace -> ContractError.
    dangling = tmp_path / "dangling"
    dangling.symlink_to(tmp_path / "missing")
    with pytest.raises(ContractError, match="already exists"):
        write_new_directory(dangling, lambda d: None)

    target = tmp_path / "new_dir"
    orig_replace = Path.replace

    def fail_replace(self: Path, dst: Path) -> Path:
        if self.parent == target.parent and dst == target:
            raise OSError(errno.EACCES, "simulated replace failure")
        return orig_replace(self, dst)

    def _write_staged(directory: Path) -> None:
        (directory / "ok.txt").write_text("x", encoding="utf-8")

    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(ContractError, match="cannot publish target directory"):
        write_new_directory(target, _write_staged)

    # conversion.py rejects traversal checkpoint names.
    conv_dir = tmp_path / "conv"
    (conv_dir / "fold_0" / "checkpoint_final").mkdir(parents=True)
    (conv_dir / "fold_0" / "checkpoint_final" / "weights.safetensors").write_bytes(b"w")
    (conv_dir / "fold_0" / "checkpoint_final" / "state.json").write_text("{}", encoding="utf-8")
    (conv_dir / "plans.json").write_text(json.dumps(tiny_model_plans), encoding="utf-8")
    (conv_dir / "conversion.json").write_text(json.dumps({
        "engine_version": "0.12.0",
        "configuration": "3d_fullres",
        "source_profile": "nnunet-v2.8.1-default",
        "architecture": "dynamic_network_architectures.architectures.unet.PlainConvUNet",
        "spatial_dims": 3,
        "folds": [{"fold": 0, "checkpoint": ".."}],
    }), encoding="utf-8")
    with pytest.raises(ContractError, match="path component"):
        read_conversion_manifest(conv_dir)

    # cases.py case-insensitive suffix + ASCII digit validation.
    cases_dir = tmp_path / "cases"
    cases_dir.mkdir()
    (cases_dir / "scan_0000.NII.GZ").write_bytes(b"img")
    (cases_dir / "._scan_0000.NII.GZ").write_bytes(b"metadata")
    assert [c.identifier for c in discover_input_cases(cases_dir, ".nii.gz")] == ["scan"]
    (cases_dir / "bad_000\u0660.nii.gz").write_bytes(b"img")
    with pytest.raises(ContractError, match="four-digit channel suffix"):
        discover_input_cases(cases_dir, ".nii.gz")
    (cases_dir / "bad_000\u0660.nii.gz").unlink()
    (cases_dir / "mixed_0000.Nii.Gz").write_bytes(b"img")
    with pytest.raises(ContractError, match=r"rename 'mixed_0000\.Nii\.Gz'"):
        discover_input_cases(cases_dir, ".nii.gz")

    # labels.py joins the names of one class and rejects an invalid regions_class_order.
    shared = parse_dataset_label_semantics({"labels": {"background": 0, "a": 1, "b": 1, "c": 2}})
    assert shared.output_channels == 3
    assert [(label.name, label.value) for label in shared.label_table] == [
        ("background", 0), ("a / b", 1), ("c", 2),
    ]
    with pytest.raises(ContractError, match=r"1\.\.65535"):
        parse_dataset_label_semantics({
            "labels": {"background": 0, "r": [1, 2], "sub": 2},
            "regions_class_order": [1, 99],
        })
    with pytest.raises(ContractError, match=r"1\.\.65535"):
        parse_dataset_label_semantics({
            "labels": {"background": 0, "r": [1, 2], "sub": 2},
            "regions_class_order": [0, 1],
        })
