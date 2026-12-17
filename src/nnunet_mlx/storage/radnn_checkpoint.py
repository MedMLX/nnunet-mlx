"""Read the inference subset of a RadNN v1 SafeTensors checkpoint."""

from __future__ import annotations

import json
from collections.abc import Iterable
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Protocol, cast

import numpy as np
from safetensors import SafetensorError, safe_open

from nnunet_mlx.contracts import parse_mapping, parse_sequence, parse_string
from nnunet_mlx.errors import ContractError

_JSON_STATE = "__nnunet_checkpoint_state__"
_MAX_STATE_BYTES = 16 * 1024 * 1024


class _TensorSlice(Protocol):
    def get_dtype(self) -> str: ...

    def get_shape(self) -> list[int]: ...


class _TensorFile(Protocol):
    def metadata(self) -> dict[str, str] | None: ...

    def get_slice(self, name: str) -> _TensorSlice: ...

    def get_tensor(self, name: str) -> object: ...


def _unique_object(items: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = dict(items)
    if len(result) != len(items):
        raise ContractError("duplicate fields in RadNN checkpoint state")
    return result


def _weight_items(value: object) -> Iterable[tuple[object, object]]:
    weights = parse_mapping(value, name="RadNN network_weights")
    tag = weights.get("$type")
    if "$type" not in weights:
        yield from weights.items()
    elif tag in ("OrderedDict", "dict"):
        for entry in parse_sequence(weights.get("items"), name="RadNN network_weights items"):
            pair = parse_sequence(entry, name="RadNN weight entry")
            if len(pair) != 2:
                raise ContractError("RadNN weight entry requires a name and a tensor reference")
            yield pair[0], pair[1]
    else:
        raise ContractError("unsupported RadNN network_weights mapping")


def _read_weights(file: _TensorFile, value: object) -> dict[str, object]:
    references: dict[str, str] = {}
    for key, entry in _weight_items(value):
        name = parse_string(key, name="RadNN parameter name")
        reference = parse_mapping(entry, name=f"RadNN parameter {name!r}")
        if reference.get("$type") != "tensor" or name in references:
            raise ContractError(f"invalid or duplicate RadNN tensor reference for {name!r}")
        storage = parse_string(reference.get("name"), name=f"RadNN tensor name for {name!r}")
        if storage == _JSON_STATE:
            raise ContractError(f"RadNN parameter {name!r} refers to checkpoint state, not weights")
        references[name] = storage
    _validate_dropped_aliases(references)
    weights: dict[str, object] = {}
    stored: dict[str, object] = {}
    for name, storage in references.items():
        if storage not in stored:
            if file.get_slice(storage).get_dtype() not in {"F32", "F16"}:
                raise ContractError(f"expected float32 or float16 for RadNN parameter {name!r}")
            stored[storage] = file.get_tensor(storage)
        weights[name] = stored[storage]
    return weights


def _validate_dropped_aliases(references: dict[str, str]) -> None:
    """Only drop old nnU-Net names if they point to the retained tensor."""
    for name, storage in references.items():
        if name.startswith("decoder.encoder."):
            if storage != references.get(name.removeprefix("decoder.")):
                raise ContractError(f"conflicting RadNN encoder alias {name!r}")
        elif ".all_modules." in name:
            layer, _, alias = name.partition(".all_modules.")
            slot, _, parameter = alias.partition(".")
            if not slot.isdecimal() or not parameter or not any(
                references.get(f"{layer}.{module}.{parameter}") == storage
                for module in ("conv", "norm", "dropout", "nonlin")
            ):
                raise ContractError(f"conflicting RadNN layer alias {name!r}")


def _read_state_root(file: _TensorFile) -> dict[str, object]:
    metadata = file.metadata() or {}
    if (
        metadata.get("format") != json.dumps("nnunetv2-checkpoint")
        or metadata.get("format_version") != "1"
    ):
        raise ContractError("expected a RadNN v1 nnunetv2-checkpoint SafeTensors file")
    state = file.get_slice(_JSON_STATE)
    shape = state.get_shape()
    if state.get_dtype() != "U8" or len(shape) != 1 or shape[0] > _MAX_STATE_BYTES:
        raise ContractError("expected a RadNN uint8 JSON state vector of at most 16 MiB")
    encoded = file.get_tensor(_JSON_STATE)
    if not isinstance(encoded, np.ndarray):
        raise ContractError("RadNN state tensor did not load as a NumPy array")
    raw: object = json.loads(
        encoded.tobytes().decode("utf-8"), object_pairs_hook=_unique_object
    )
    root = parse_mapping(raw, name="RadNN checkpoint state")
    axes = root.get("inference_allowed_mirroring_axes")
    if isinstance(axes, dict):
        sequence = parse_mapping(
            cast(dict[object, object], axes), name="RadNN mirroring axes"
        )
        if sequence.get("$type") != "tuple":
            raise ContractError("RadNN mirroring axes must be a tuple or array")
        root["inference_allowed_mirroring_axes"] = parse_sequence(
            sequence.get("items"), name="RadNN mirroring axes items"
        )
    return root


def read_radnn_checkpoint_metadata(source: Path) -> dict[str, object]:
    """Read only the JSON state vector of a RadNN v1 SafeTensors checkpoint."""
    try:
        handle = cast(AbstractContextManager[_TensorFile], safe_open(source, framework="numpy"))
        with handle as file:
            return _read_state_root(file)
    except (
        SafetensorError,
        OSError,
        OverflowError,
        RecursionError,
        UnicodeDecodeError,
        json.JSONDecodeError,
    ) as error:
        raise ContractError(f"cannot read RadNN SafeTensors {source}: {error}") from error


def read_radnn_checkpoint(source: Path) -> dict[str, object]:
    """Use only SafeTensors and JSON, never Torch or a generic object decoder.

    The header identifies the version. Read only tensor references named by
    the network state, including aliases; training state and mapping attributes
    do not participate in inference and are not decoded.
    """
    try:
        handle = cast(AbstractContextManager[_TensorFile], safe_open(source, framework="numpy"))
        with handle as file:
            root = _read_state_root(file)
            root["network_weights"] = _read_weights(file, root.get("network_weights"))
            return root
    except (
        SafetensorError,
        OSError,
        OverflowError,
        RecursionError,
        UnicodeDecodeError,
        json.JSONDecodeError,
    ) as error:
        raise ContractError(f"cannot read RadNN SafeTensors {source}: {error}") from error
