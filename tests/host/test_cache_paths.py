"""Upstream conversion cache paths stay inside the selected model entry."""

from __future__ import annotations

import errno
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from nnunet_mlx.errors import ContractError
from nnunet_mlx.storage import upstream

pytestmark = pytest.mark.host


@settings(max_examples=16, deadline=None, derandomize=True)
@given(depth=st.integers(1, 8))
@example(depth=1)
def test_cached_conversion_normalizes_parent_components_in_cache_name(depth: int) -> None:
    """A trailing run of parent components leaves neighboring cache entries intact."""
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as monkeypatch:
        _check_cache_target(Path(directory), monkeypatch, depth)


def _check_cache_target(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, depth: int) -> None:
    trained = tmp_path / "Dataset001" / "Trainer"
    children = trained.joinpath(*(f"child_{index}" for index in range(depth)))
    children.mkdir(parents=True)
    source = children.joinpath(*("..",) * depth)
    cache = tmp_path / "cache"
    converted = cache / "converted"
    (converted / "child").mkdir(parents=True)
    neighbor = converted / "keep.txt"
    neighbor.write_text("keep", encoding="utf-8")

    def detect(_folder: Path, *, checkpoint_name: str) -> tuple[int, ...]:
        return (0,)

    def is_current(
        _target: Path, _folder: Path, _folds: tuple[int | str, ...], _checkpoint: str
    ) -> bool:
        return False

    def convert(
        _folder: Path, destination: Path, *, folds: Sequence[int | str], checkpoint_name: str
    ) -> None:
        destination.mkdir(parents=True)

    monkeypatch.setattr(upstream, "detect_upstream_folds", detect)
    monkeypatch.setattr(upstream, "_conversion_is_current", is_current)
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
     "manifest_schema"],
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
    schema = json.dumps({"schema_version": "nnunet-mlx.conversion.v1"})
    if ownership in ("absent", "wrong_source", "marker_link"):
        manifest.write_text(schema, encoding="utf-8")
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
    if ownership == "manifest_schema":
        manifest.write_text('{"schema_version":"unrelated-or-future-schema"}', encoding="utf-8")
    if ownership == "manifest_link":
        external_manifest = tmp_path / "conversion-manifest.json"
        external_manifest.write_text(schema, encoding="utf-8")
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
                "target_race"]
)
def test_conversion_refresh_never_loses_old_cache(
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
        native = destination / "fold_0" / "checkpoint_final"
        native.mkdir(parents=True)
        (native / "weights.safetensors").write_bytes(model_version)
        (native / "state.json").write_text("{}", encoding="utf-8")
        (destination / "plans.json").write_text(json.dumps(tiny_model_plans), encoding="utf-8")
        (destination / "dataset.json").write_text(json.dumps(tiny_model_dataset), encoding="utf-8")
        st = checkpoint.stat()
        (destination / "conversion.json").write_text(json.dumps({
            "schema_version": "nnunet-mlx.conversion.v1",
            "conversion_contract_version": upstream.CONVERSION_CONTRACT_VERSION,
            "source_plans": tiny_model_plans, "source_dataset": tiny_model_dataset,
            "engine_version": "0.10.1", "configuration": "3d_fullres",
            "source_profile": "nnunet-v2.8.1-default", "spatial_dims": 3,
            "architecture": "dynamic_network_architectures.architectures.unet.PlainConvUNet",
            "folds": [{
                "fold": 0, "checkpoint": "checkpoint_final",
                "source_checkpoint": checkpoint_name,
                "source_size_bytes": st.st_size, "source_mtime_ns": st.st_mtime_ns,
            }],
        }), encoding="utf-8")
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
    if refresh in ("healthy", "missing_payload"):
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
    if refresh in ("healthy", "missing_payload", "target_race"):
        assert len(backups) == 1
        if refresh != "missing_payload":
            assert (backups[0] / old_path).read_bytes() == b"trained source"
        else:
            assert not (backups[0] / old_path).exists()
            assert (backups[0] / "conversion.json").is_file()
    else:
        assert backups == []
    assert not list(target.parent.glob(".conversion-*"))
    assert epochs == [b"trained source", next_weights]
    assert checkpoint.read_bytes() == next_weights
