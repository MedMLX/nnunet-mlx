"""Download CLI contracts at the ``nnunet_mlx.commands.download`` boundary."""

from __future__ import annotations

import json
from collections.abc import Callable
from importlib.metadata import distribution
from pathlib import Path
from typing import cast

import pytest
from medmlx_core.declarations import ModelDeclaration
from medmlx_core.errors import MissingDependencyError

from nnunet_mlx.cli import main
from nnunet_mlx.commands import download as download_command

pytestmark = pytest.mark.host


def test_download_choices_match_installed_automatic_setup_declarations() -> None:
    """Every installed declaration with its own automatic bundle is a download choice."""
    expected: set[str] = set()
    for entry in distribution("nnunet-mlx").entry_points.select(group="medmlx.models"):
        declaration = cast(ModelDeclaration, entry.load())
        if (
            declaration.get("setup_supported", True)
            and declaration.get("requires_weights", True)
            and not declaration.get("weights_from")
        ):
            expected.add(declaration["id"])
    assert [choice.value for choice in download_command.DownloadModel] == sorted(expected)


@pytest.mark.parametrize("model_id", ["nnunet-liver", "siam", "siam-v4"])
def test_download_formats_json_and_path_outputs_from_weights_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    model_id: str,
) -> None:
    """Forward the validated model ID to weights_dir and emit JSON or path output."""
    revision = "a" * 40
    folder = tmp_path / model_id
    folder.mkdir()
    (folder / ".medmlx-revision").write_text(revision + "\n", encoding="utf-8")

    def fake_weights_dir(
        requested: str, *, progress: Callable[[str], None] | None = None,
    ) -> Path:
        assert requested == model_id
        if progress is not None:
            progress(f"Using cached weights for {requested}.")
        return folder

    monkeypatch.setattr(download_command, "weights_dir", fake_weights_dir)

    assert main(["download", model_id, "--json"]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out) == {
        "model_id": model_id,
        "weights_path": str(folder),
        "weights_revision": revision,
    }
    assert f"Using cached weights for {model_id}." in captured.err

    assert main(["download", model_id]) == 0
    captured = capsys.readouterr()
    assert captured.out == f"{folder}\n"


@pytest.mark.parametrize(
    ("exc_factory", "expected_message"),
    [
        (lambda: MissingDependencyError("missing hub dependency"), "missing hub dependency"),
        (lambda: OSError("network timeout"), "network timeout"),
    ],
    ids=["missing-dependency", "os-error"],
)
def test_download_translates_weights_dir_failures_to_cli_errors(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    exc_factory: Callable[[], Exception],
    expected_message: str,
) -> None:
    """MissingDependencyError and OSError from weights_dir become exit-1 JSON errors."""

    def failing_weights_dir(
        _requested: str, *, progress: Callable[[str], None] | None = None,
    ) -> Path:
        raise exc_factory()

    monkeypatch.setattr(download_command, "weights_dir", failing_weights_dir)

    assert main(["download", "siam-v4", "--json"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    payload = json.loads(captured.err.splitlines()[-1])
    assert payload["error"]["message"] == expected_message


@pytest.mark.parametrize("model_id", ["mrsegmentator", "nnunet", "swin-unetr"])
def test_download_rejects_manual_and_unknown_models_before_weights_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    model_id: str,
) -> None:
    """Reject IDs outside DownloadModel before invoking weights_dir or touching cache."""
    cache = tmp_path / "cache"
    monkeypatch.setenv("MEDMLX_ASSET_CACHE", str(cache))

    def unexpected_download(*_args: object, **_kwargs: object) -> Path:
        raise AssertionError("unsupported model IDs must be rejected before weights_dir")

    monkeypatch.setattr(download_command, "weights_dir", unexpected_download)

    assert main(["download", model_id]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    message = json.loads(captured.err)["error"]["message"]
    assert f"'{model_id}' is not one of" in message
    assert not cache.exists()
