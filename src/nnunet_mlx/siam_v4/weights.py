"""Selective weight resolution and offline-first caching for SIAM v4."""

from __future__ import annotations

import os
from collections.abc import Callable
from importlib import import_module
from pathlib import Path
from typing import Protocol, cast

from httpx import HTTPError
from medmlx_core.errors import AssetNotReadyError, MissingDependencyError
from medmlx_core.files import PathLike
from medmlx_core.weights import cached_weights, pinned_revision, weights_repo, weights_revision

from nnunet_mlx.siam_v4.catalog import HF_REPO, HF_REVISION, ModelPlan


class _HubModule(Protocol):
    def hf_hub_download(
        self,
        repo_id: str,
        filename: str,
        *,
        revision: str,
        local_dir: str | Path,
    ) -> str: ...


def default_cache_root() -> Path:
    """Return the managed SIAM v4 weights directory under ``MEDMLX_ASSET_CACHE``."""
    cache = Path(os.environ.get("MEDMLX_ASSET_CACHE", Path.home() / ".cache/medmlx")).expanduser()
    return cache / "siam-v4" / HF_REPO.replace("/", "--")


def _hf_offline() -> bool:
    return os.environ.get("HF_HUB_OFFLINE", "0") not in ("0", "", "false", "False")


def missing_plan_files(root: Path, plan: ModelPlan) -> list[str]:
    """Return any files required by ``plan`` that are missing under ``root``."""
    return [
        rel_path
        for rel_path in plan.required_repo_files()
        if rel_path != "config.json" and not (root / rel_path).is_file()
    ]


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
    already cached, no network request is made so offline reruns succeed.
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
    cached_full = cached_weights("siam-v4")
    if cached_full is not None and not missing_plan_files(cached_full, plan):
        notify(f"Using cached SIAM v4 weights in {cached_full}.")
        return cached_full, weights_revision(cached_full) or revision

    root = default_cache_root()
    missing = missing_plan_files(root, plan)
    if not missing:
        notify(f"Using cached SIAM v4 weights in {root}.")
        return root, revision

    if _hf_offline():
        raise AssetNotReadyError(
            f"HF_HUB_OFFLINE is enabled and {len(missing)} required SIAM v4 file(s) are "
            f"missing from {root}, starting with {missing[0]}",
            reason="offline missing weights",
            hint="Pre-download the required SIAM v4 models/folds while online.",
        )

    try:
        hub = cast(_HubModule, import_module("huggingface_hub"))
    except ImportError as error:
        raise MissingDependencyError(
            "Automatic SIAM v4 weight downloads require huggingface-hub.",
            hint="Install huggingface-hub or pass a local weights_path.",
        ) from error

    cache_root = root.parent.parent
    cache_root.mkdir(parents=True, exist_ok=True, mode=0o700)
    root.parent.mkdir(exist_ok=True, mode=0o700)
    root.mkdir(exist_ok=True, mode=0o700)
    to_fetch = list(missing)
    if not (root / "config.json").is_file():
        to_fetch.insert(0, "config.json")
    notify(
        f"Downloading {len(to_fetch)} SIAM v4 file(s) from {repo}@{revision[:12]}..."
    )
    for rel_path in to_fetch:
        try:
            hub.hf_hub_download(repo, rel_path, revision=revision, local_dir=root)
        except (HTTPError, OSError) as error:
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
    return root, revision
