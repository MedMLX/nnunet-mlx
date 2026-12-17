"""Selective weight resolution and offline-first caching for SIAM v4."""

from __future__ import annotations

import os
import stat
from collections.abc import Callable
from importlib import import_module
from pathlib import Path
from typing import Protocol, cast

from httpx import HTTPError
from medmlx_core.errors import AssetNotReadyError, MissingDependencyError
from medmlx_core.files import PathLike
from medmlx_core.weights import pinned_revision, weights_repo, weights_revision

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


def _unsafe_cache(cache: Path) -> AssetNotReadyError:
    return AssetNotReadyError(
        f"Managed SIAM v4 weight cache is not private: {cache}",
        reason="unsafe managed cache",
        hint="Use a cache owned by the current user without group or other write access.",
    )


def _owned_directory(path: Path, uid: int) -> bool:
    metadata = path.lstat()
    return (
        stat.S_ISDIR(metadata.st_mode)
        and metadata.st_uid == uid
        and not (metadata.st_mode & (stat.S_IWGRP | stat.S_IWOTH))
    )


def _protected_ancestors(path: Path, uid: int) -> bool:
    for directory in (path, *path.parents):
        metadata = directory.lstat()
        if stat.S_ISLNK(metadata.st_mode):
            if metadata.st_uid not in (0, uid):
                return False
            continue
        if not stat.S_ISDIR(metadata.st_mode) or metadata.st_uid not in (0, uid):
            return False
        writable = metadata.st_mode & (stat.S_IWGRP | stat.S_IWOTH)
        if writable and not (metadata.st_mode & stat.S_ISVTX):
            return False
    return True


def _owned_tree(path: Path, uid: int, *, lock_folder: Path, directory: bool = False) -> bool:
    metadata = path.lstat()
    if metadata.st_uid != uid:
        return False
    if metadata.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
        return (
            not directory
            and stat.S_ISREG(metadata.st_mode)
            and metadata.st_nlink == 1
            and path.suffix == ".lock"
            and path.is_relative_to(lock_folder)
            and not (metadata.st_mode & stat.S_IWOTH)
        )
    if stat.S_ISREG(metadata.st_mode):
        return not directory
    if not stat.S_ISDIR(metadata.st_mode):
        return False
    return all(_owned_tree(child, uid, lock_folder=lock_folder) for child in path.iterdir())


def _require_private_managed_tree(cache_root: Path, root: Path) -> None:
    """Reject managed SIAM v4 cache directories writable or redirectable by other users."""
    try:
        uid = os.geteuid()
        abs_cache = Path(os.path.abspath(cache_root))
        abs_root = Path(os.path.abspath(root))
        relative = abs_root.relative_to(abs_cache)
        if abs_cache.exists() or abs_cache.is_symlink():
            parent = abs_cache.parent
            resolved_parent = parent.resolve(strict=True)
            if not (
                _protected_ancestors(parent, uid)
                and _protected_ancestors(resolved_parent, uid)
                and _owned_directory(abs_cache, uid)
            ):
                raise _unsafe_cache(cache_root)
        else:
            ancestor = abs_cache.parent
            while not (ancestor.exists() or ancestor.is_symlink()):
                if ancestor == ancestor.parent:
                    break
                ancestor = ancestor.parent
            resolved_ancestor = ancestor.resolve(strict=True)
            if not (
                _protected_ancestors(ancestor, uid)
                and _protected_ancestors(resolved_ancestor, uid)
            ):
                raise _unsafe_cache(cache_root)
        current = abs_cache
        for part in relative.parts[:-1]:
            current /= part
            if (current.exists() or current.is_symlink()) and not _owned_directory(current, uid):
                raise _unsafe_cache(cache_root)
        if (abs_root.exists() or abs_root.is_symlink()) and not _owned_tree(
            abs_root,
            uid,
            lock_folder=abs_root / ".cache/huggingface/download",
            directory=True,
        ):
            raise _unsafe_cache(cache_root)
    except AssetNotReadyError:
        raise
    except (AttributeError, OSError, RuntimeError, ValueError) as error:
        raise _unsafe_cache(cache_root) from error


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


def missing_plan_files(root: Path, plan: ModelPlan) -> list[str]:
    """Return any files required by ``plan`` that are missing under ``root``."""
    return [
        rel_path
        for rel_path in plan.required_repo_files()
        if rel_path != HF_CONFIG_FILE and not (root / rel_path).is_file()
    ]


def _recorded_commit(root: Path, rel_path: str) -> str | None:
    """Read the commit that ``hf_hub_download`` recorded beside one downloaded file."""
    metadata = root / ".cache/huggingface/download" / f"{rel_path}.metadata"
    try:
        with metadata.open(encoding="utf-8") as stream:
            return stream.readline().strip() or None
    except (FileNotFoundError, UnicodeDecodeError):
        return None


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
        if not (root / rel_path).is_file()
        or (_recorded_commit(root, rel_path) or marker) != revision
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
    _require_private_managed_tree(root.parent.parent, root)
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
    _require_private_managed_tree(cache_root, root)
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
    _require_private_managed_tree(cache_root, root)

    if weights_revision(root) != revision:
        # Files left from the older revision must not borrow a newer marker.
        (root / ".medmlx-revision").unlink(missing_ok=True)
    notify(
        f"Downloading {len(outdated)} SIAM v4 file(s) from {repo}@{revision[:12]}..."
    )
    download_errors = _download_error_types()
    for rel_path in outdated:
        try:
            hub.hf_hub_download(repo, rel_path, revision=revision, local_dir=root)
        except download_errors as error:
            raise AssetNotReadyError(
                f"Failed to download {rel_path} from {repo}@{revision}: {error}",
                reason="download failed",
                hint="Check network access and retry to resume, or pass local weights_path.",
            ) from error

    still_missing = missing_plan_files(root, plan)
    if still_missing:
        raise AssetNotReadyError(
            f"SIAM v4 download incomplete; missing {still_missing[0]}",
            reason="incomplete download",
        )
    _require_private_managed_tree(cache_root, root)
    return root, revision
