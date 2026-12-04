"""Write saved probabilities as standard NumPy ZIP archives."""

from __future__ import annotations

import io
import os
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from struct import pack

import numpy as np
import numpy.typing as npt

_NAME = b"probabilities.npy"
_LEVEL = 3
_BLOCK_BYTES = 4 << 20
_MIN_PARALLEL_BYTES = 32 << 20
_MAX_WORKERS = 6
_ZIP64 = 45
_DESCRIPTOR = 8
_DOS_EPOCH = 33
_UINT32_MAX = 0xFFFFFFFF


def write_probability_archive(path: Path, values: npt.NDArray[np.float32]) -> None:
    """Stream one compressed NPY member in its original contiguous memory order."""
    workers = min(_MAX_WORKERS, os.process_cpu_count() or 1)
    if (
        workers > 1 and values.nbytes >= _MIN_PARALLEL_BYTES
        and values.dtype == np.float32
        and (values.flags.c_contiguous or values.flags.f_contiguous)
    ):
        _write_parallel_zip(path, values, workers)
        return
    with (
        zipfile.ZipFile(
            path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=_LEVEL,
        ) as archive,
        archive.open("probabilities.npy", "w", force_zip64=True) as member,
    ):
        np.save(member, values, allow_pickle=False)


def _deflate_block(raw: bytes | memoryview) -> bytes:
    """Emit byte-aligned raw DEFLATE blocks with a fresh dictionary and no final block."""
    encoder = zlib.compressobj(_LEVEL, zlib.DEFLATED, -15)
    return encoder.compress(raw) + encoder.flush(zlib.Z_FULL_FLUSH)


def _write_parallel_zip(path: Path, values: npt.NDArray[np.float32], workers: int) -> None:
    """Write a single ZIP64 member from independently compressed, ordered blocks."""
    header = io.BytesIO()
    header_data = np.lib.format.header_data_from_array_1_0(values)
    np.lib.format.write_array_header_1_0(header, header_data)
    preamble = header.getvalue()
    order = "C" if values.flags.c_contiguous else "F"
    payload = memoryview(values.ravel(order=order).view(np.uint8))
    raw_size = len(preamble) + len(payload)
    crc = zlib.crc32(payload, zlib.crc32(preamble))
    method = zipfile.ZIP_DEFLATED
    local_extra = pack("<HHQQ", 1, 16, 0, 0)

    # ZIP64 sizes follow the payload in a data descriptor. The layouts below
    # follow PKWARE APPNOTE sections 4.3 and 4.5.3.
    with path.open("wb") as stream:
        stream.write(pack(
            "<4s5H3I2H", b"PK\x03\x04", _ZIP64, _DESCRIPTOR, method, 0, _DOS_EPOCH,
            0, _UINT32_MAX, _UINT32_MAX, len(_NAME), len(local_extra),
        ) + _NAME + local_extra)
        start = stream.tell()
        stream.write(_deflate_block(preamble))
        batch_bytes = workers * _BLOCK_BYTES
        with ThreadPoolExecutor(max_workers=workers) as pool:
            # Limit the outstanding compressed output to one block per worker.
            for group in range(0, len(payload), batch_bytes):
                positions = range(group, min(group + batch_bytes, len(payload)), _BLOCK_BYTES)
                for compressed in pool.map(
                    _deflate_block, (payload[i : i + _BLOCK_BYTES] for i in positions),
                ):
                    stream.write(compressed)
        stream.write(zlib.compress(b"", _LEVEL, wbits=-15))
        compressed_size = stream.tell() - start
        stream.write(pack("<4sIQQ", b"PK\x07\x08", crc, compressed_size, raw_size))

        directory = stream.tell()
        extra = pack("<HHQQ", 1, 16, raw_size, compressed_size)
        made_by = 3 << 8 | _ZIP64
        stream.write(pack(
            "<4s6H3I5H2I", b"PK\x01\x02", made_by, _ZIP64, _DESCRIPTOR, method, 0,
            _DOS_EPOCH, crc, _UINT32_MAX, _UINT32_MAX, len(_NAME), len(extra),
            0, 0, 0, 0o600 << 16, 0,
        ) + _NAME + extra)
        directory_end = stream.tell()
        stream.write(pack(
            "<4sQ2H2I4Q", b"PK\x06\x06", 44, made_by, _ZIP64, 0, 0, 1, 1,
            directory_end - directory, directory,
        ))
        stream.write(pack("<4sIQI", b"PK\x06\x07", 0, directory_end, 1))
        stream.write(pack("<4s4H2IH", b"PK\x05\x06", 0, 0, 1, 1, _UINT32_MAX, _UINT32_MAX, 0))
