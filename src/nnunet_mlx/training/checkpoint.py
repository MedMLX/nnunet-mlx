"""Atomically persist the last completed epoch and export native inference weights."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Literal, cast

from mlx.optimizers import AdamW
from mlx.utils import tree_flatten, tree_unflatten

from nnunet_mlx.contracts import parse_mapping, parse_sequence
from nnunet_mlx.errors import ContractError
from nnunet_mlx.model.network import Network
from nnunet_mlx.prediction.source import NATIVE_TRAINER_NAME
from nnunet_mlx.runtime import import_mlx
from nnunet_mlx.storage.checkpoint import (
    CheckpointIdentity,
    InferenceCheckpointState,
    assert_finite,
    read_inference_checkpoint_state,
    save_inference_checkpoint,
)

if TYPE_CHECKING:
    from mlx.nn import Parameters

type History = list[dict[str, object]]
_SCHEMA = "nnunet-mlx.training-checkpoint.v1"
_mx, _ = import_mlx()


def save_training_state(
    path: Path, model: Network, optimizer: AdamW, history: History, *, run_id: str | None,
) -> None:
    """Replace the resume file only after all weights, moments and metrics are written."""
    weights = model.parameters()
    state = optimizer.state
    assert_finite(weights, name="model")
    assert_finite(state, name="optimizer")
    arrays = dict(tree_flatten({"model": weights, "optimizer": state}))
    metadata = {"schema": _SCHEMA, "history": json.dumps(history, allow_nan=False)}
    if run_id is not None:
        metadata["run_id"] = run_id
    with TemporaryDirectory(dir=path.parent, prefix=".training-") as temporary:
        staged = Path(temporary) / path.name
        _mx.save_safetensors(staged, arrays, metadata=metadata)
        staged.replace(path)


def load_training_state(
    path: Path, model: Network, optimizer: AdamW, *, run_id: str | None, steps_per_epoch: int,
) -> History:
    """Verify provenance and completed steps before restoring both state trees."""
    if not path.is_file():
        raise ContractError(f"training checkpoint does not exist: {path}")
    try:
        arrays, metadata = _mx.load(path, format="safetensors", return_metadata=True)
    except (OSError, RuntimeError) as error:
        # MLX reports SafeTensors I/O and header parsing through RuntimeError.
        if isinstance(error, RuntimeError) and not str(error).startswith(
            ("[load_safetensors]", "[read]", "[json.exception."),
        ):
            raise
        raise ContractError(f"cannot read training checkpoint {path}: {error}") from error
    if metadata.get("schema") != _SCHEMA or "history" not in metadata:
        raise ContractError("unsupported training checkpoint schema")
    # An old run stays unbound only if both its manifest and checkpoint lack an ID.
    if metadata.get("run_id") != run_id:
        raise ContractError("training checkpoint run ID does not match training.json")
    expected = dict(tree_flatten({"model": model.parameters(), "optimizer": optimizer.state}))
    if arrays.keys() != expected.keys() or any(
        actual.shape != expected[key].shape or actual.dtype != expected[key].dtype
        for key, actual in arrays.items()
    ):
        raise ContractError("training checkpoint tensors do not match the model and optimizer")
    try:
        records: object = json.loads(metadata["history"])
    except json.JSONDecodeError as error:
        raise ContractError("training checkpoint history is invalid") from error
    history = [
        parse_mapping(record, name="epoch metrics")
        for record in parse_sequence(records, name="history")
    ]
    if any(record.get("epoch") != index for index, record in enumerate(history, start=1)):
        raise ContractError("training checkpoint epochs are out of sequence")
    step = arrays["optimizer.step"].item()
    expected_step = len(history) * steps_per_epoch
    if step != expected_step:
        raise ContractError(
            f"training checkpoint optimizer step {step} does not match {expected_step} "
            f"updates for {len(history)} completed epochs"
        )
    trees = parse_mapping(tree_unflatten(arrays), name="training checkpoint tensors")
    weights = cast("Parameters", trees["model"])
    state = cast("Parameters", trees["optimizer"])
    assert_finite(weights, name="model")
    assert_finite(state, name="optimizer")
    model.update(weights)
    optimizer.state = state
    optimizer.init(model.trainable_parameters())
    return history


def export_checkpoint(
    folder: Path,
    model: Network | None,
    *,
    configuration: str,
    fold: int | str,
    epoch: int,
    augment: bool,
    name: Literal["checkpoint_best", "checkpoint_final"],
) -> Path:
    """Publish or validate an epoch snapshot before selecting it for inference."""
    snapshot = folder / f"checkpoint_epoch_{epoch}"
    identity = CheckpointIdentity(NATIVE_TRAINER_NAME, configuration, fold)
    if snapshot.exists() or snapshot.is_symlink():
        try:
            existing = read_inference_checkpoint_state(snapshot)
        except (ContractError, OSError) as error:
            raise ContractError(
                f"cannot reuse checkpoint snapshot {snapshot.name}: {error}"
            ) from error
        if not (snapshot / "weights.safetensors").is_file():
            raise ContractError(f"checkpoint snapshot {snapshot.name} weights are not a file")
        if existing.identity != identity or existing.current_epoch != epoch:
            raise ContractError(
                f"checkpoint snapshot {snapshot.name} does not match the training run "
                f"(expected {identity}, epoch {epoch}; got {existing.identity}, "
                f"epoch {existing.current_epoch})"
            )
    else:
        if model is None:
            raise ContractError(f"saved validation checkpoint is missing: {snapshot}")
        rank = model.spec.spatial_dims
        save_inference_checkpoint(
            snapshot,
            model=model,
            state=InferenceCheckpointState(
                identity=identity,
                current_epoch=epoch,
                spatial_dims=rank,
                inference_allowed_mirroring_axes=tuple(range(rank)) if augment else (),
                dropped_source_keys=(),
            ),
        )
    alias = folder / name
    if alias.exists() and not alias.is_symlink():
        raise ContractError(f"cannot replace a checkpoint directory: {alias}")
    with TemporaryDirectory(dir=folder, prefix=".inference-") as temporary:
        staged = Path(temporary) / name
        staged.symlink_to(snapshot.name, target_is_directory=True)
        staged.replace(alias)
    return alias


def write_training_json(path: Path, payload: object) -> None:
    """Replace run metadata and metrics atomically within the run filesystem."""
    with TemporaryDirectory(dir=path.parent, prefix=".metadata-") as temporary:
        staged = Path(temporary) / path.name
        staged.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        staged.replace(path)
