"""Check the source-checkout proof obligations and floating-point witnesses."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.host


@pytest.mark.parametrize(("file", "expected"), [
    ("geometry.smt2", ["unsat"] * 21 + ["sat", "unsat", "unsat", "sat", "unsat", "sat"]
     + ["unsat"] * 4),
    ("arithmetic.smt2", ["sat"] * 9 + ["unsat", "sat"] + ["unsat"] * 6 + ["sat"]
     + ["unsat"] * 3 + ["sat"] * 2 + ["unsat", "sat"] + ["unsat"] * 3),
    ("convolution.smt2", ["unsat", "unsat", "unsat", "sat", "unsat", "sat", "unsat", "sat"]),
    ("storage.smt2", ["unsat", "unsat", "sat", "unsat", "unsat", "unsat"]),
    ("restore.smt2", ["unsat"] * 9),
    ("sitk_fast_fp16.smt2", ["unsat"] * 9),
])
def test_z3_proofs(file: str, expected: list[str]) -> None:
    """Refute the geometry violations and reproduce the arithmetic counterexamples."""
    executable = shutil.which("z3")
    if executable is None:
        pytest.skip("install Z3 to run the formal proofs")
    output = subprocess.run(
        [executable, str(Path(__file__).with_name(file))],
        capture_output=True, text=True, check=True, timeout=10,
    ).stdout
    assert [line for line in output.splitlines() if line in {"unsat", "sat", "unknown"}] == (
        expected
    ), output
