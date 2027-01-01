"""Selective weight resolution and offline-first caching for SIAM v4."""

from __future__ import annotations

import fcntl
import os
import stat
from collections.abc import Callable, Generator
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
from typing import Protocol, cast

from httpx import HTTPError
from medmlx_core.errors import AssetNotReadyError, MissingDependencyError
from medmlx_core.files import PathLike
from medmlx_core.weights import (
    managed_tree_is_private,
    pinned_revision,
    weights_repo,
    weights_revision,
)

from nnunet_mlx.siam_v4.catalog import HF_CONFIG_FILE, HF_REPO, HF_REVISION, ModelPlan

_HF_TRUTHY: frozenset[str] = frozenset({"1", "true", "yes", "on"})


class _HubModule(Protocol):
    def hf_hub_download(
        self,
        repo_id: str,
        filename: str,
        *,
        revision: str,
        local_dir: str | Path,
    ) -> str: ...


def default_cache_root(repo: str = HF_REPO) -> Path:
    """Return the managed SIAM v4 weights directory under ``MEDMLX_ASSET_CACHE``."""
    cache = Path(os.environ.get("MEDMLX_ASSET_CACHE", Path.home() / ".cache/medmlx")).expanduser()
    return cache / "siam-v4" / repo.replace("/", "--")


def _hf_offline() -> bool:
    return os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in _HF_TRUTHY


def _require_private_managed_tree(
    cache_root: Path, root: Path, *, allow_missing: bool = False,
) -> None:
    """Reject managed SIAM v4 cache directories writable or redirectable by other users."""
    if not managed_tree_is_private(cache_root, root, allow_missing=allow_missing):
        raise AssetNotReadyError(
            f"Managed SIAM v4 weight cache is not private: {cache_root}",
            reason="unsafe managed cache",
            hint="Use a cache owned by the current user without group or other write access.",
        )


def _download_error_types() -> tuple[type[BaseException], ...]:
    errors: list[type[BaseException]] = [HTTPError, OSError]
    try:
        hub_errors = import_module("huggingface_hub.errors")
    except ImportError:
        return tuple(errors)
    for name in (
        "HfHubHTTPError",
        "EntryNotFoundError",
        "LocalEntryNotFoundError",
        "HFValidationError",
        "XetDownloadError",
    ):
        cls = getattr(hub_errors, name, None)
        if isinstance(cls, type) and issubclass(cls, BaseException):
            errors.append(cls)
    return tuple(errors)


def _present(path: Path) -> bool:
    """A zero-byte checkpoint or JSON file cannot be used by the loader."""
    try:
        info = path.stat()
    except OSError:
        return False
    return stat.S_ISREG(info.st_mode) and info.st_size > 0


def missing_plan_files(root: Path, plan: ModelPlan) -> list[str]:
    """Return any files required by ``plan`` that are missing under ``root``."""
    return [
        rel_path
        for rel_path in plan.required_repo_files()
        if rel_path != HF_CONFIG_FILE and not _present(root / rel_path)
    ]


def _recorded_commit(root: Path, rel_path: str, marker: str | None = None) -> str | None:
    """Read the commit that ``hf_hub_download`` recorded beside one downloaded file."""
    metadata = root / ".cache/huggingface/download" / f"{rel_path}.metadata"
    try:
        with metadata.open(encoding="utf-8") as stream:
            return stream.readline().strip() or None
    except FileNotFoundError:
        return marker
    except (OSError, UnicodeError):
        return None


@contextmanager
def _download_lock(root: Path) -> Generator[None]:
    """Let one process at a time change the folder; ``medmlx setup`` takes the same lock."""
    descriptor = os.open(root, os.O_RDONLY | os.O_CLOEXEC | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        os.close(descriptor)


def _drop_shared_writes(root: Path) -> None:
    """Clear group and other write access that the process umask gave to downloaded files."""
    for path in (root, *root.rglob("*")):
        mode = path.lstat().st_mode
        if not stat.S_ISLNK(mode) and mode & (stat.S_IWGRP | stat.S_IWOTH):
            path.chmod(stat.S_IMODE(mode) & ~(stat.S_IWGRP | stat.S_IWOTH))


def _download_file(
    hub: _HubModule, repo: str, rel_path: str, revision: str, root: Path,
    download_errors: tuple[type[BaseException], ...],
) -> None:
    """Download one file and confirm that the Hub client recorded it at ``revision``."""
    path = root / rel_path
    # The client keeps any file it recorded at this commit, even one that a crash emptied.
    if path.is_file() and not path.stat().st_size:
        path.unlink()
    try:
        hub.hf_hub_download(repo, rel_path, revision=revision, local_dir=root)
    except download_errors as error:
        raise AssetNotReadyError(
            f"Failed to download {rel_path} from {repo}@{revision}: {error}",
            reason="download failed",
            hint="Check network access and retry to resume, or pass local weights_path.",
        ) from error
    # On a failed metadata request the Hub can return an older local file.
    # A pre-existing folder marker cannot confirm a new transfer.
    if rel_path != HF_CONFIG_FILE and _recorded_commit(root, rel_path) != revision:
        raise AssetNotReadyError(
            f"SIAM v4 did not receive {rel_path} at revision {revision}.",
            reason="unverified download",
            hint="Check network access and retry, or pass a local weights_path.",
        )


def _outdated_plan_files(root: Path, plan: ModelPlan, revision: str) -> list[str]:
    """Return required files that are missing or were not downloaded at ``revision``.

    Each file answers for itself, because plans fetch different subsets into one
    folder. The folder's revision marker, written by ``medmlx setup`` after checking
    its own files, covers only files without a download record.
    """
    marker = weights_revision(root)
    return [
        rel_path
        for rel_path in plan.required_repo_files()
        if not _present(root / rel_path) or _recorded_commit(root, rel_path, marker) != revision
    ]


def missing_cached_plan_files(
    plan: ModelPlan,
    *,
    weights_path: PathLike | None = None,
) -> tuple[str, ...]:
    """Return required plan files missing or not cached at the pinned revision.

    Pure filesystem inspection: never creates directories, downloads files, or
    imports Hugging Face or accelerator modules.
    """
    if weights_path is not None:
        folder = Path(weights_path).expanduser()
        if not folder.is_dir():
            return tuple(
                rel_path
                for rel_path in plan.required_repo_files()
                if rel_path != HF_CONFIG_FILE
            )
        return tuple(missing_plan_files(folder, plan))

    repo = weights_repo("siam-v4") or HF_REPO
    revision = pinned_revision("siam-v4") or HF_REVISION
    root = default_cache_root(repo)
    _require_private_managed_tree(root.parent.parent, root, allow_missing=True)
    return tuple(
        rel_path
        for rel_path in _outdated_plan_files(root, plan, revision)
        if rel_path != HF_CONFIG_FILE
    )


def _noop(_message: str) -> None:
    return None


def ensure_plan_weights(
    plan: ModelPlan,
    *,
    weights_path: PathLike | None = None,
    progress: Callable[[str], None] | None = None,
) -> tuple[Path, str | None]:
    """Ensure every file required by ``plan`` is present locally.

    When ``weights_path`` is supplied, it is checked locally without triggering
    any download. When omitted, only the files required by ``plan`` are fetched
    from ``RomainValabregue/siam-model-v04`` at pinned revision
    ``e8f482dbae230d2b7276cfd1f9ec5942cb6ab781``. If every required file is
    already cached at that revision, no network request is made so offline reruns
    succeed.
    """
    notify: Callable[[str], None] = _noop if progress is None else progress
    if weights_path is not None:
        folder = Path(weights_path).expanduser()
        if not folder.is_dir():
            problem = "is a file" if folder.is_file() else "does not exist"
            raise AssetNotReadyError(
                f"weights_path {problem}: {folder}; pass the SIAM v4 weights folder",
                reason=f"weights_path {problem}",
                hint="Omit weights_path to download selectively, or pass a SIAM v4 folder.",
            )
        missing = missing_plan_files(folder, plan)
        if missing:
            raise AssetNotReadyError(
                f"SIAM v4 weights folder {folder} is missing {len(missing)} required file(s), "
                f"starting with {missing[0]}",
                reason="incomplete local weights_path",
                hint="Download the required models/folds or omit weights_path.",
            )
        return folder, weights_revision(folder)

    repo = weights_repo("siam-v4") or HF_REPO
    revision = pinned_revision("siam-v4") or HF_REVISION
    root = default_cache_root(repo)
    cache_root = root.parent.parent
    _require_private_managed_tree(cache_root, root, allow_missing=True)
    outdated = _outdated_plan_files(root, plan, revision)
    if not set(outdated) - {HF_CONFIG_FILE}:
        notify(f"Using cached SIAM v4 weights in {root}.")
        return root, revision

    missing = missing_plan_files(root, plan)
    if _hf_offline():
        if missing:
            raise AssetNotReadyError(
                f"HF_HUB_OFFLINE is enabled and {len(missing)} required SIAM v4 file(s) are "
                f"missing from {root}, starting with {missing[0]}",
                reason="offline missing weights",
                hint="Pre-download the required SIAM v4 models/folds while online.",
            )
        raise AssetNotReadyError(
            f"HF_HUB_OFFLINE is enabled and cached SIAM v4 weights in {root} are not from "
            f"revision {revision}, starting with {outdated[0]}",
            reason="offline unverified weights",
            hint="Download SIAM v4 weights while online to verify the pinned revision.",
        )

    try:
        hub = cast(_HubModule, import_module("huggingface_hub"))
    except ImportError as error:
        raise MissingDependencyError(
            "Automatic SIAM v4 weight downloads require huggingface-hub.",
            hint="Install huggingface-hub or pass a local weights_path.",
        ) from error

    cache_root.mkdir(parents=True, exist_ok=True, mode=0o700)
    root.parent.mkdir(exist_ok=True, mode=0o700)
    root.mkdir(exist_ok=True, mode=0o700)
    download_errors = _download_error_types()
    with _download_lock(root):
        _require_private_managed_tree(cache_root, root)
        # Another process may have downloaded some of these files while this one waited.
        outdated = _outdated_plan_files(root, plan, revision)
        if weights_revision(root) != revision:
            # Files left from the older revision must not borrow a newer marker.
            (root / ".medmlx-revision").unlink(missing_ok=True)
        if outdated:
            notify(f"Downloading {len(outdated)} SIAM v4 file(s) from {repo}@{revision[:12]}...")
        try:
            for rel_path in outdated:
                _download_file(hub, repo, rel_path, revision, root, download_errors)
        finally:
            _drop_shared_writes(root)
        still_missing = missing_plan_files(root, plan)
        if still_missing:
            raise AssetNotReadyError(
                f"SIAM v4 download incomplete; missing {still_missing[0]}",
                reason="incomplete download",
            )
        _require_private_managed_tree(cache_root, root)
    return root, revision
