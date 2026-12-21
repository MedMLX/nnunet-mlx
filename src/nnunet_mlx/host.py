"""Host-derived limits shared by prediction and resampling."""

from __future__ import annotations

import os
from functools import lru_cache

from nnunet_mlx.errors import ContractError

#: Fraction of physical memory used as the default prepared/queued payload budget.
INFLIGHT_MEMORY_FRACTION = 4  # one quarter
#: Fraction of physical memory that concurrent resize working sets may occupy.
RESIZE_MEMORY_FRACTION = 4
_THREADS_ENV = "NNUNET_MLX_RESIZE_THREADS"


@lru_cache(maxsize=1)
def physical_memory_bytes() -> int:
    """Return installed RAM from ``os.sysconf``; raise when the host does not report it."""
    try:
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError) as error:
        raise ContractError(
            f"cannot read physical memory ({error}); pass an explicit byte budget"
        ) from error
    if total <= 0:
        raise ContractError("host reports no physical memory; pass an explicit byte budget")
    return int(total)


def default_inflight_bytes() -> int:
    """Default prepared-input and queued-export budget: a quarter of physical memory."""
    return physical_memory_bytes() // INFLIGHT_MEMORY_FRACTION


def resize_memory_bytes() -> int:
    """Budget for concurrent float64 resize working sets: a quarter of physical memory."""
    return physical_memory_bytes() // RESIZE_MEMORY_FRACTION


def resize_thread_limit(default_cap: int | None = None) -> int:
    """CPU count, optionally capped, or ``NNUNET_MLX_RESIZE_THREADS`` when set."""
    raw = os.environ.get(_THREADS_ENV)
    if raw is not None:
        if not (raw.isascii() and raw.isdigit()) or int(raw) < 1:
            raise ContractError(f"{_THREADS_ENV} must be a positive integer; got {raw!r}")
        return int(raw)
    count = os.cpu_count() or 1
    return count if default_cap is None else min(default_cap, count)
