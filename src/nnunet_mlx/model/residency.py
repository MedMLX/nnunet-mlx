"""Checkpoint-backed fold residency, independent of prediction orchestration.

All wrappers in a bundle share one network and one activation marker. Calls must
be serialized by a single owner, including materialization of lazy MLX outputs
before another fold activates. This module does not provide thread safety.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, Protocol

from medmlx_core.typing import ArrayTree

from nnunet_mlx.errors import ContractError
from nnunet_mlx.runtime import import_mlx

if TYPE_CHECKING:
    from mlx.core import array


class ResidentModel[I, O, S](Protocol):
    """Structural type of the shared MLX network whose weights are swapped per fold."""

    @property
    def spec(self) -> S:
        """Return the resident network topology specification."""
        ...

    @property
    def training(self) -> bool:
        """Report whether the resident network is in training mode."""
        ...

    def __call__(self, values: I, /) -> O:
        """Run the resident network on its input."""
        ...

    def load_weights(
        self, file_or_weights: str | list[tuple[str, array]], /, *, strict: bool
    ) -> object:
        """Load named weights into the resident network."""
        ...

    def parameters(self) -> ArrayTree:
        """Return the resident network parameter tree."""
        ...


@dataclass(slots=True)
class FoldActivation:
    """Marker for which fold's weights are currently loaded; ``None`` means unknown."""

    fold: int | str | None = None


class CheckpointFileStamp(NamedTuple):
    """Portable size and mtime followed by local device, inode and change time."""

    size: int
    mtime_ns: int
    device: int
    inode: int
    ctime_ns: int


def checkpoint_file_stamp(weights_file: Path) -> CheckpointFileStamp:
    """Read the file-change indicators used by validation and fold activation."""
    info = weights_file.stat()
    return CheckpointFileStamp(
        info.st_size, info.st_mtime_ns, info.st_dev, info.st_ino, info.st_ctime_ns,
    )


class CheckpointBackedFoldModel[I, O, S]:
    """Activate one verified fold into a shared resident MLX network on demand.

    The weights stamp must match bundle validation before and after each reload.
    This detects ordinary file changes, not content identity. A fold that stays
    active uses its resident parameters without checking the file.
    Calls and lazy output materialization require the serialization described above.
    """

    def __init__(
        self,
        model: ResidentModel[I, O, S],
        *,
        fold: int | str,
        weights_file: Path,
        validated_stamp: CheckpointFileStamp,
        activation: FoldActivation,
        loader: Callable[[ResidentModel[I, O, S], Path], None] | None = None,
    ) -> None:
        """Bind a fold and its file metadata to the shared resident network."""
        self._model = model
        self.fold = fold
        self._weights_file = weights_file
        self._validated_stamp = validated_stamp
        self._activation = activation
        self._loader = load_fold_weights if loader is None else loader

    @property
    def spec(self) -> S:
        """Return the shared network topology specification."""
        return self._model.spec

    @property
    def training(self) -> bool:
        """Report the shared network training state."""
        return bool(self._model.training)

    @property
    def inference_source_profile(self) -> str | None:
        """Return the validated source profile attached to the shared network."""
        value = getattr(self._model, "inference_source_profile", None)
        return value if isinstance(value, str) else None

    @property
    def inference_precision(self) -> str:
        """Return the active inference precision mode of the shared network."""
        value = getattr(self._model, "inference_precision", "fast-fp32")
        return value if isinstance(value, str) else "fast-fp32"

    def __call__(self, values: I) -> O:
        """Activate this fold and run the shared network."""
        self._activate()
        return self._model(values)

    def _activate(self) -> None:
        """Verify file metadata and load this fold when it is not already active."""
        if self._activation.fold == self.fold:
            return
        self._require_unchanged_weights()
        # Loading, evaluating or checking weights can fail after mutating the network.
        # Never let the previous fold take the fast path after a failed switch.
        self._activation.fold = None
        self._loader(self._model, self._weights_file)
        self._require_unchanged_weights()
        self._activation.fold = self.fold

    def _require_unchanged_weights(self) -> None:
        """Refuse to make a different file instance resident under a validated fold."""
        try:
            stamp = checkpoint_file_stamp(self._weights_file)
        except OSError as error:
            raise ContractError(
                f"checkpoint weights are unavailable: {self._weights_file}"
            ) from error
        if stamp != self._validated_stamp:
            raise ContractError(
                f"fold {self.fold} checkpoint weights changed after bundle validation"
            )


def load_fold_weights[I, O, S](model: ResidentModel[I, O, S], weights_file: Path) -> None:
    """Load ``weights_file`` into ``model`` (``strict=True``) and materialize the parameters."""
    mx, _ = import_mlx()
    model.load_weights(str(weights_file), strict=True)
    mx.eval(model.parameters())


def load_radnn_fold_weights[I, O, S](model: ResidentModel[I, O, S], weights_file: Path) -> None:
    """Convert and load a v1 SafeTensors checkpoint directly into ``model``."""
    from nnunet_mlx.contracts import parse_mapping
    from nnunet_mlx.storage.radnn_checkpoint import read_radnn_checkpoint
    from nnunet_mlx.storage.weights import convert_state_dict

    mx, _ = import_mlx()
    raw = read_radnn_checkpoint(weights_file)
    network_weights = parse_mapping(raw.get("network_weights"), name="network_weights")
    converted = convert_state_dict(network_weights)
    weights = [(key, mx.array(value)) for key, value in converted.weights.items()]
    model.load_weights(weights, strict=True)
    mx.eval(model.parameters())
