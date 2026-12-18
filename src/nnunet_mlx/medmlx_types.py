"""The JSON result contract of ``run``."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, NotRequired, Protocol, TypedDict

from medmlx_core.outputs import OutputLabel
from medmlx_core.outputs import RunResult as _RunResult

if TYPE_CHECKING:
    from nibabel.nifti1 import Nifti1Image


class CaseAdapter(Protocol):
    """A declaration module with one label-only NIfTI check, loaded by model ID."""

    __name__: str
    TENSORS: Mapping[str, object]

    def predict_case(
        self, source: Path, staged_mask: Path, predict: Callable[[Nifti1Image], Nifti1Image], /
    ) -> tuple[tuple[int, ...], str]:
        """Call predict once and return the verified staged mask's shape and dtype."""
        ...


class RunDetails(TypedDict):
    """Record the metadata returned alongside a completed MedMLX run."""

    weights_revision: str | None
    labels: list[OutputLabel]
    training_labels: NotRequired[dict[str, object]]
    regions_class_order: NotRequired[list[int]]
    configuration: str
    source_profile: str
    precision: str
    folds: list[int | str]
    checkpoints: list[dict[str, object]]
    mirroring_axes: list[int]
    step_fraction: float
    accumulation: str
    decoding: str
    save_probabilities: bool
    backend: str
    preprocessed_shape: list[int]
    metrics: dict[str, object]
    tensor_adapter: NotRequired[str]


# Return value of ``nnunet_mlx.run``: ``mask`` (a label_map, or a binary_mask for
# a {0, 1} label table) and, with ``save_probabilities``, ``probabilities``.
type RunResult = _RunResult[RunDetails]
