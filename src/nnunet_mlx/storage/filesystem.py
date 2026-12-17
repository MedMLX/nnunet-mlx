"""Shared filesystem transactions for new artifacts and output names."""

from __future__ import annotations

import errno
import os
import shutil
import sys
import tempfile
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

from nnunet_mlx.errors import ContractError

_NO_HARD_LINKS = frozenset({errno.ENOTSUP, errno.EOPNOTSUPP, errno.EPERM})
_PC_CASE_SENSITIVE = 11  # <sys/unistd.h> on macOS; absent from os.pathconf_names.


def write_new_directory(target: str | Path, writer: Callable[[Path], None]) -> None:
    """Create ``target`` by staging a new directory beside it.

    ``writer`` fills a temporary sibling directory that is renamed to ``target`` only
    if it returns normally; on any exception the temporary directory is removed.
    The target-existence check and rename are not a concurrency-safe no-clobber
    transaction, and parent directories created before staging are retained.

    Raises:
        ContractError: If ``target`` already exists.
    """
    destination = Path(target)
    if destination.exists() or destination.is_symlink():
        raise ContractError(f"target already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}.", dir=destination.parent)
    )
    try:
        writer(temporary)
        try:
            temporary.replace(destination)
        except OSError as error:
            raise ContractError(
                f"cannot publish target directory {destination}: {error}"
            ) from error
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def publish_files(
    pairs: Sequence[tuple[Path, Path]], *, overwrite: bool, name: str,
) -> None:
    """Move staged ``(source, target)`` files to their final names.

    Without ``overwrite``, hard links keep a target another process created. exFAT, FAT
    and some network volumes have no hard links, so the file is copied into an
    exclusively created target with its modification time, which completion receipts
    record. If one target fails, the targets this call created are removed.

    Raises:
        ContractError: If a target exists or cannot be created without ``overwrite``.
    """
    if overwrite:
        for source, target in pairs:
            source.replace(target)
        return
    published: list[tuple[Path, tuple[int, int]]] = []
    try:
        for source, target in pairs:
            try:
                os.link(source, target)
            except OSError as error:
                if error.errno not in _NO_HARD_LINKS:
                    raise
                _copy_to_new_file(source, target)
            published.append((target, _content_stamp(target)))
    except OSError as error:
        for target, stamp in reversed(published):
            if target.exists() and _content_stamp(target) == stamp:
                target.unlink()
        raise ContractError(f"cannot publish {name} without overwrite: {error}") from error


def _copy_to_new_file(source: Path, target: Path) -> None:
    """Copy into an exclusively created file, removing a partial copy on failure."""
    with source.open("rb") as staged, target.open("xb") as stream:
        try:
            shutil.copyfileobj(staged, stream)
        except BaseException:
            target.unlink()
            raise
    metadata = source.stat()
    os.utime(target, ns=(metadata.st_atime_ns, metadata.st_mtime_ns))


def _content_stamp(path: Path) -> tuple[int, int]:
    """Identify published content by size and modification time."""
    metadata = path.stat()
    return metadata.st_size, metadata.st_mtime_ns


def require_distinct_outputs(names: Iterable[str], folder: Path) -> None:
    """Reject output names that would share one file in ``folder``.

    Names that differ only in capitalization collide when the volume ignores case, as
    macOS volumes do by default. ``folder`` need not exist yet.
    """
    existing = folder.absolute()
    while not existing.exists():
        existing = existing.parent
    ignores_case = sys.platform == "darwin" and os.pathconf(existing, _PC_CASE_SENSITIVE) == 0
    seen: dict[str, str] = {}
    for name in names:
        key = name.casefold() if ignores_case else name
        if key in seen:
            raise ContractError(
                f"cases {seen[key]!r} and {name!r} would write the same file in {folder}"
            )
        seen[key] = name
