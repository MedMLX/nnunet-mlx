"""Host-derived memory and thread limits."""

from __future__ import annotations

import os

import numpy as np
import pytest

from nnunet_mlx import host
from nnunet_mlx.data.resampling import resample_probabilities_or_data
from nnunet_mlx.errors import ContractError
from nnunet_mlx.plans import ResamplingContract


def test_budgets_follow_physical_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(host, "physical_memory_bytes", lambda: 128 * 1024**3)
    assert host.default_inflight_bytes() == 32 * 1024**3
    assert host.resize_memory_bytes() == 32 * 1024**3


def test_thread_limit_follows_cpu_count_and_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NNUNET_MLX_RESIZE_THREADS", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 18)
    assert host.resize_thread_limit() == 18
    assert host.resize_thread_limit(8) == 8
    monkeypatch.setattr(os, "cpu_count", lambda: 4)
    assert host.resize_thread_limit(8) == 4
    monkeypatch.setenv("NNUNET_MLX_RESIZE_THREADS", "24")
    assert host.resize_thread_limit(8) == 24
    for bad in ("0", "-1", "many"):
        monkeypatch.setenv("NNUNET_MLX_RESIZE_THREADS", bad)
        with pytest.raises(ContractError, match="NNUNET_MLX_RESIZE_THREADS"):
            host.resize_thread_limit()


@pytest.mark.parametrize(("order", "channels", "shape", "target"), [
    (3, 2, (40, 36, 30), (52, 41, 27)),      # cubic strips, whole volume
    (3, 1, (300, 12, 10), (400, 9, 11)),     # many cubic slabs
    (1, 1, (300, 12, 10), (350, 14, 9)),     # linear slabs
    (1, 3, (20, 18, 16), (24, 20, 15)),      # channel parallelism
])
def test_resampling_is_bit_identical_across_thread_counts(
    monkeypatch: pytest.MonkeyPatch, order: int, channels: int,
    shape: tuple[int, int, int], target: tuple[int, int, int],
) -> None:
    rng = np.random.default_rng(7)
    data = rng.standard_normal((channels, *shape)).astype(np.float32)
    contract = ResamplingContract("resample_data_or_seg_to_shape", order, 0, False)
    results: list[np.ndarray] = []
    for threads in ("1", "2", "5", "18", "32"):
        monkeypatch.setenv("NNUNET_MLX_RESIZE_THREADS", threads)
        results.append(resample_probabilities_or_data(
            data, target, (1.0, 1.0, 1.0), (1.3, 0.9, 1.1), contract,
        ))
    for other in results[1:]:
        np.testing.assert_array_equal(other, results[0])
