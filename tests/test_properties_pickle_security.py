"""Persisted nnU-Net properties reject executable pickle globals."""

from __future__ import annotations

import copyreg
import pickle
import pickletools
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from nnunet_mlx.data.labels import parse_dataset_label_semantics
from nnunet_mlx.errors import ContractError
from nnunet_mlx.prediction.ensembling import merge_probability_files
from nnunet_mlx.storage.properties import load_properties_pickle


def _touch(path: str) -> None:
    """Create a marker if an unsafe pickle callable is executed."""
    Path(path).touch()


class _ExecutableProperties:
    def __init__(self, marker: Path) -> None:
        """Retain a marker path for an executable-properties fixture."""
        self.marker = marker

    def __reduce__(self) -> tuple[object, tuple[str]]:
        """Encode the marker-writing callable in an adversarial pickle."""
        return _touch, (str(self.marker),)


def _write_executable_pickle(path: Path, marker: Path) -> None:
    """Write a fixture pickle that would execute the marker callable if unsafe."""
    with path.open("wb") as handle:
        pickle.dump(_ExecutableProperties(marker), handle)


@pytest.mark.host
def test_case_properties_reject_executable_pickle_without_running_it(tmp_path: Path) -> None:
    """Reject an executable properties pickle without creating its marker."""
    marker = tmp_path / "case-properties-executed"
    properties = tmp_path / "case.pkl"
    _write_executable_pickle(properties, marker)

    with pytest.raises(ContractError):
        load_properties_pickle(properties)

    assert not marker.exists()


@pytest.mark.host
def test_case_properties_reject_cached_pickle_extension(tmp_path: Path) -> None:
    """Reject cached pickle extension opcodes before execution."""
    marker = tmp_path / "cached-extension-executed"
    properties = tmp_path / "case.pkl"
    extension_code = 42_420
    copyreg.add_extension(__name__, "_touch", extension_code)
    try:
        payload = pickle.dumps(_ExecutableProperties(marker), protocol=4)
        # Seed the extension cache that can bypass a restricted find_class.
        pickle.loads(payload)
        assert marker.exists()
        marker.unlink()
        properties.write_bytes(payload)

        with pytest.raises(ContractError):
            load_properties_pickle(properties)

        assert not marker.exists()
    finally:
        copyreg.remove_extension(__name__, "_touch", extension_code)
        copyreg.clear_extension_cache()
        marker.unlink(missing_ok=True)


@pytest.mark.host
def test_probability_merge_rejects_executable_pickle_without_running_it(
    tmp_path: Path,
) -> None:
    """Reject executable probability properties without running their callable."""
    probabilities = tmp_path / "case.npz"
    np.savez_compressed(
        probabilities,
        probabilities=np.full((2, 1, 2, 3), 0.5, dtype=np.float32),
    )
    marker = tmp_path / "probability-properties-executed"
    _write_executable_pickle(probabilities.with_suffix(".pkl"), marker)
    semantics = parse_dataset_label_semantics({
        "channel_names": {"0": "CT"},
        "labels": {"background": 0, "target": 1},
        "file_ending": ".nii.gz",
    })

    with pytest.raises(ContractError):
        merge_probability_files(
            (probabilities,),
            tmp_path / "merged",
            file_ending=".nii.gz",
            image_reader_writer="SimpleITKIO",
            semantics=semantics,
            overwrite=False,
            save_probabilities=False,
        )

    assert not marker.exists()


@pytest.mark.host
@pytest.mark.parametrize("protocol", (4, pickle.HIGHEST_PROTOCOL))
@pytest.mark.parametrize("fortran", (False, True))
@settings(max_examples=12, derandomize=True)
@given(
    scale=st.integers(1, 256),
    offset=st.integers(-1000, 1000),
)
def test_case_properties_accept_plain_numpy_metadata(
    protocol: int, scale: int, offset: int, fortran: bool,
) -> None:
    """Accept supported plain NumPy values in properties metadata."""
    affine = np.eye(4, dtype=np.float64, order="F" if fortran else "C")
    affine[0, 0], affine[0, 3] = scale / 16, offset
    spacing = (np.float32(scale / 16), 2.0, 3.0)
    expected: dict[str, object] = {
        "spacing": spacing,
        "affine": affine,
    }
    with TemporaryDirectory() as directory:
        properties = Path(directory) / "case.pkl"
        properties.write_bytes(pickle.dumps(expected, protocol=protocol))
        loaded = load_properties_pickle(properties)
    assert loaded["spacing"] == spacing
    np.testing.assert_array_equal(np.asarray(loaded["affine"]), affine, strict=True)


@pytest.mark.host
@pytest.mark.parametrize("protocol", [4, pickle.HIGHEST_PROTOCOL])
def test_case_properties_reject_dtype_mutation_after_array_build(
    tmp_path: Path, protocol: int
) -> None:
    """Reject a memoized dtype changed to object-bearing after an array uses it."""
    dtype = np.dtype("i8", copy=True)
    serialized = pickle.dumps({"array": np.zeros(1, dtype=dtype)}, protocol=protocol)
    memo_index = 0
    dtype_memo: int | None = None
    reduced = False
    for opcode, _argument, _position in pickletools.genops(serialized):
        if opcode.name == "REDUCE":
            reduced = True
        elif opcode.name == "MEMOIZE":
            if reduced:
                dtype_memo = memo_index
            memo_index += 1
            reduced = False
        elif opcode.name == "BUILD":
            break
        else:
            reduced = False
    assert dtype_memo is not None and dtype_memo < 256
    assert serialized[2:3] == b"\x95"  # The small fixture occupies one pickle frame.
    dtype_state = (3, "<", None, None, None, -1, -1, 1)
    mutation = (
        b"h" + bytes((dtype_memo,)) + pickle.dumps(dtype_state, protocol=2)[2:-1] + b"b0"
    )
    frame_size = int.from_bytes(serialized[3:11], "little") + len(mutation)
    properties = tmp_path / "case.pkl"
    properties.write_bytes(
        serialized[:3]
        + frame_size.to_bytes(8, "little")
        + serialized[11:-1]
        + mutation
        + b"."
    )

    with pytest.raises(ContractError):
        load_properties_pickle(properties)


@pytest.mark.host
def test_case_properties_reject_rebuilding_frombuffer_array(tmp_path: Path) -> None:
    """A pickle BUILD must not bypass validation on an already rebuilt array."""
    serialized = pickle.dumps({"array": np.zeros(1, dtype="i8")}, protocol=5)
    reduce_memos: list[int] = []
    memo_index = 0
    reduced = False
    for opcode, _argument, _position in pickletools.genops(serialized):
        if opcode.name == "REDUCE":
            reduced = True
        elif opcode.name == "MEMOIZE":
            if reduced:
                reduce_memos.append(memo_index)
            memo_index += 1
            reduced = False
        else:
            reduced = False
    assert len(reduce_memos) == 2
    dtype_memo, array_memo = reduce_memos
    assert dtype_memo < 256 and array_memo < 256
    assert serialized[2:3] == b"\x95"
    # Replay an otherwise valid legacy state on the protocol-5 array result.
    rebuild = (
        b"h"
        + bytes((array_memo,))
        + b"(K\x01K\x01\x85h"
        + bytes((dtype_memo,))
        + b"\x89C\x08"
        + bytes(8)
        + b"tb0"
    )
    frame_size = int.from_bytes(serialized[3:11], "little") + len(rebuild)
    properties = tmp_path / "case.pkl"
    properties.write_bytes(
        serialized[:3] + frame_size.to_bytes(8, "little") + serialized[11:-1] + rebuild + b"."
    )

    with pytest.raises(ContractError):
        load_properties_pickle(properties)


def _craft_dtype_build_pickle(initial_descriptor: str, state: tuple[object, ...]) -> bytes:
    """Build a protocol-4 pickle constructing ``np.dtype(initial_descriptor)`` then BUILD."""
    state_body = pickle.dumps(state, protocol=4)[11:-1]
    descriptor_body = pickle.dumps(initial_descriptor, protocol=4)[11:-1]
    body = (
        b"}"
        b"\x8c\x01d"
        b"\x8c\x05numpy\x8c\x05dtype\x93"
        + descriptor_body
        + b"\x89\x88\x87R"
        + state_body
        + b"b"
        b"s."
    )
    return b"\x80\x04\x95" + len(body).to_bytes(8, "little") + body


@pytest.mark.host
@pytest.mark.parametrize(
    "payload",
    [
        pickle.dumps({"dtype": np.dtype("V8")}, protocol=4),
        pickle.dumps({"scalar": np.void(b"12345678")}, protocol=4),
        _craft_dtype_build_pickle(
            "V8", (3, "|", None, ("a",), {"a": (np.dtype("i8"), 100)}, 108, 8, 0)
        ),
        _craft_dtype_build_pickle(
            "i8", (3, "|", None, ("a",), {"a": (np.dtype("i8"), 100)}, 108, 8, 0)
        ),
        _craft_dtype_build_pickle(
            "V8", (3, "|", (np.dtype("i8"), (1_000_000,)), None, None, 8_000_000, 8, 0)
        ),
        _craft_dtype_build_pickle(
            "i8", (3, "|", (np.dtype("i8"), (1_000_000,)), None, None, 8_000_000, 8, 0)
        ),
    ],
    ids=[
        "void-dtype",
        "void-scalar",
        "v8-oob-fields",
        "i8-oob-fields",
        "v8-oversized-subdtype",
        "i8-oversized-subdtype",
    ],
)
def test_case_properties_reject_void_and_crafted_dtype_build(
    tmp_path: Path, payload: bytes,
) -> None:
    """Reject V8/void scalars and crafted BUILD structured or oversized subdtypes."""
    properties = tmp_path / "crafted.pkl"
    properties.write_bytes(payload)

    with pytest.raises(ContractError):
        load_properties_pickle(properties)


@pytest.mark.host
def test_case_properties_reject_recursive_dtype_descriptor_with_contract_error(
    tmp_path: Path,
) -> None:
    """Convert RecursionError during dtype construction or unpickling into ContractError."""
    properties = tmp_path / "recursive.pkl"
    properties.write_bytes(
        b"\x80\x04\x8c\x05numpy\x8c\x05dtype\x93\x8c\x02i8" + b"\x85" * 1500 + b"\x85R."
    )

    with pytest.raises(ContractError):
        load_properties_pickle(properties)
