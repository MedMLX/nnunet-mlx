"""Host-derived thread limits."""

from __future__ import annotations

import os

import pytest

from nnunet_mlx import host
from nnunet_mlx.errors import ContractError


@pytest.mark.host
def test_thread_limit_follows_cpu_count_and_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NNUNET_MLX_RESIZE_THREADS", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 18)
    assert host.resize_thread_limit() == 18
    monkeypatch.setenv("NNUNET_MLX_RESIZE_THREADS", "24")
    assert host.resize_thread_limit() == 24
    for bad in ("0", "-1", "many"):
        monkeypatch.setenv("NNUNET_MLX_RESIZE_THREADS", bad)
        with pytest.raises(ContractError, match="NNUNET_MLX_RESIZE_THREADS"):
            host.resize_thread_limit()
