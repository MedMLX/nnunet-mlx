"""Resume stamps need local file identity without changing portable provenance."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from nnunet_mlx.model.folder import CheckpointProvenance
from nnunet_mlx.prediction.io import prediction_input_signature

pytestmark = pytest.mark.host


@pytest.mark.parametrize("changed", ["image-sidecar", "cascade", "cascade-sidecar"])
def test_source_stamp_distinguishes_timestamp_preserving_refresh(
    tmp_path: Path, changed: str,
) -> None:
    files = {
        "image": tmp_path / "case_0000.tif",
        "image-sidecar": tmp_path / "case.json",
        "cascade": tmp_path / "previous.tif",
        "cascade-sidecar": tmp_path / "previous.json",
    }
    for path in files.values():
        path.write_bytes(b"before")

    def signature() -> dict[str, object]:
        return prediction_input_signature(
            (files["image"],), files["cascade"], image_reader_writer="Tiff3DIO"
        )

    old = signature()
    target = files[changed]
    metadata = target.stat()
    new = tmp_path / "refresh"
    new.write_bytes(b"newest")
    os.utime(new, ns=(metadata.st_atime_ns, metadata.st_mtime_ns))
    new.replace(target)
    assert target.stat().st_size == metadata.st_size
    assert target.stat().st_mtime_ns == metadata.st_mtime_ns
    assert signature() != old


def test_missing_optional_reader_sidecars_are_recorded(tmp_path: Path) -> None:
    image = tmp_path / "case_0000.tif"
    previous = tmp_path / "previous.tif"
    for path in (image, previous):
        path.write_bytes(b"dummy")
    assert prediction_input_signature(
        (image,), previous, image_reader_writer="Tiff3DIO",
    )["reader_sidecars"] == [None, None]


def test_portable_checkpoint_summary_does_not_expose_local_identity() -> None:
    public = {"fold": 0, "checkpoint": "checkpoint_final", "weights_signature": [100, 200]}
    provenance = CheckpointProvenance(
        0, "checkpoint_final", [100, 200], local_weights_identity=(10, 20, 30)
    )
    assert provenance.to_payload() == public
