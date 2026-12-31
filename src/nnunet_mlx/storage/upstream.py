"""Convert trained upstream nnU-Net v2 model folders into native MLX model folders.

An upstream trained model folder is what ``nnUNetv2_train`` leaves in
``nnUNet_results/<dataset>/<trainer>__<plans>__<configuration>``: ``plans.json``,
``dataset.json`` and ``fold_<n>/checkpoint_final.pth``. Conversion can also
read RadNN v1 ``checkpoint_final.safetensors`` explicitly. It renames and
re-lays-out the network weights for the MLX network built from the same plans,
loads them strictly, and writes the ``nnunet-mlx`` model folder that
``load_model_bundle`` and the CLI run. Only legacy ``.pth`` reads need Torch
(``torch.load(weights_only=True)``).
"""

from __future__ import annotations

import ctypes
import fcntl
import hashlib
import json
import os
import pickle
import re
import shutil
import stat
import warnings
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from importlib import import_module
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from typing import Protocol, cast

from nnunet_mlx.contracts import parse_integer, parse_mapping, parse_sequence, parse_string
from nnunet_mlx.data.labels import parse_dataset_label_semantics
from nnunet_mlx.errors import ContractError
from nnunet_mlx.model import metadata as model_metadata
from nnunet_mlx.model.factory import build_model_from_plans
from nnunet_mlx.model.residency import CheckpointFileStamp, checkpoint_file_stamp
from nnunet_mlx.model.source_plans import upgrade_legacy_plans
from nnunet_mlx.plans import PlansContract, read_json_object
from nnunet_mlx.prediction.source import (
    DEFAULT_INFERENCE_SOURCE_PROFILE,
    PLANS_BUILT_TRAINERS,
)
from nnunet_mlx.storage.checkpoint import (
    CheckpointIdentity,
    InferenceCheckpointState,
    save_inference_checkpoint,
)
from nnunet_mlx.storage.conversion import (
    CONVERSION_FIELDS,
    CONVERSION_FILENAME,
    read_conversion_manifest,
    require_path_component,
)
from nnunet_mlx.storage.filesystem import write_new_directory
from nnunet_mlx.storage.properties import PendingNumpyDtype, safe_numpy_scalar
from nnunet_mlx.storage.weights import convert_state_dict, load_converted_state

UPSTREAM_CHECKPOINT = "checkpoint_final.pth"
MLX_CHECKPOINT = "checkpoint_final"
CONVERSION_CONTRACT_VERSION = 1
_DEFAULT_CACHE_CHECKPOINTS = frozenset({UPSTREAM_CHECKPOINT, f"{MLX_CHECKPOINT}.safetensors"})
# nnU-Net's own environment variable for trained models; its spelling is upstream's.
_RESULTS_VARIABLE = "nnUNet_results"
_INSTALL_HINT = "install the converter with: pip install 'nnunet-mlx[convert]'"


class _PendingTorchDtype(PendingNumpyDtype):
    """Validate NumPy dtypes and restrict BUILD state inside Torch checkpoints."""


def _safe_torch_dtype(
    descriptor: object,
    align: object = False,
    copy: object = False,
) -> _PendingTorchDtype:
    """Construct a validated pending dtype for restricted Torch checkpoint loading."""
    return _PendingTorchDtype(descriptor, align=align, copy=copy)


def _safe_torch_scalar(dtype: object, data: object) -> object:
    """Construct a validated plain NumPy scalar inside Torch checkpoint loading."""
    return safe_numpy_scalar(dtype, data)


def _require_path_component(value: str, *, name: str) -> str:
    """Reject empty, dot, or separator-bearing path components."""
    return require_path_component(value, name=name)


class _Serialization(Protocol):
    def safe_globals(self, safe_globals: list[object]) -> AbstractContextManager[object]:
        """Temporarily allow the given globals during restricted Torch loading."""
        ...


@dataclass(frozen=True, slots=True)
class UpstreamCheckpoint:
    """The fields of an upstream or RadNN checkpoint that inference needs.

    ``mirroring_axes`` is the trainer's ``inference_allowed_mirroring_axes``, with
    ``None`` (mirroring disabled, e.g. ``nnUNetTrainerNoMirroring``) as ``()``.
    """

    network_weights: dict[str, object]
    trainer_name: str
    configuration: str
    mirroring_axes: tuple[int, ...]
    current_epoch: int | None
    source_fold: int | str | None = None


@dataclass(frozen=True, slots=True)
class ConversionResult:
    """What ``convert_trained_model`` wrote."""

    destination: Path
    configuration: str
    trainer_name: str
    folds: tuple[int | str, ...]


def load_upstream_checkpoint(path: str | Path) -> UpstreamCheckpoint:
    """Read a RadNN SafeTensors or a legacy upstream nnU-Net checkpoint.

    SafeTensors never uses Torch or falls back to a sibling pickle.

    Raises:
        ContractError: If Torch is not installed, the file cannot be loaded, or it
            lacks the network weights, trainer name, configuration or mirroring axes.
    """
    source = Path(path)
    if not source.is_file():
        raise ContractError(f"upstream checkpoint does not exist: {source}")
    if source.suffix.lower() == ".safetensors":
        from nnunet_mlx.storage.radnn_checkpoint import read_radnn_checkpoint

        return _inference_fields(read_radnn_checkpoint(source), source.name, radnn=True)
    if source.suffix.lower() != ".pth":
        raise ContractError("upstream checkpoint must end in .safetensors or .pth")
    return _inference_fields(_read_legacy_checkpoint(source), source.name)


def _read_legacy_checkpoint(source: Path) -> object:
    """Read a .pth with Torch's restricted loader and only validated NumPy scalar globals."""
    if find_spec("torch") is None:
        raise ContractError(f"reading {source.name} requires torch; {_INSTALL_HINT}")
    torch = import_module("torch")
    serialization = cast(_Serialization, import_module("torch.serialization"))
    allowed: list[object] = [
        _PendingTorchDtype,
        (_safe_torch_scalar, "numpy._core.multiarray.scalar"),
        (_safe_torch_scalar, "numpy.core.multiarray.scalar"),
        (_safe_torch_dtype, "numpy.dtype"),
    ]
    with serialization.safe_globals(allowed):
        try:
            raw: object = torch.load(source, map_location="cpu", weights_only=True)
        # Restricted unpickling rejects with UnpicklingError; a damaged archive
        # raises RuntimeError from Torch's zip reader.
        except (
            pickle.UnpicklingError, RuntimeError, EOFError, OSError,
            TypeError, ValueError, OverflowError, MemoryError, RecursionError,
        ) as error:
            raise ContractError(f"cannot read upstream checkpoint {source}: {error}") from error
    return raw


def _same_instance(left: CheckpointFileStamp, right: CheckpointFileStamp) -> bool:
    """Compare stamps around a read, ignoring the change time.

    Cloud-synced folders download a placeholder on first read, which updates only
    the change time.
    """
    return left._replace(ctime_ns=0) == right._replace(ctime_ns=0)


def _load_stamped_checkpoint(path: Path) -> tuple[UpstreamCheckpoint, CheckpointFileStamp]:
    """Read an upstream checkpoint while checking its file instance stays unchanged."""
    if not path.is_file():
        raise ContractError(f"upstream checkpoint does not exist: {path}")
    try:
        before = checkpoint_file_stamp(path)
        checkpoint = load_upstream_checkpoint(path)
        after = checkpoint_file_stamp(path)
    except OSError as error:
        raise ContractError(f"cannot stat upstream checkpoint {path}: {error}") from error
    if not _same_instance(before, after):
        raise ContractError(f"upstream checkpoint changed during conversion: {path}")
    return checkpoint, after


def _inference_fields(raw: object, filename: str, *, radnn: bool = False) -> UpstreamCheckpoint:
    root = parse_mapping(raw, name=filename)
    init_args = parse_mapping(root.get("init_args"), name="checkpoint init_args")
    axes = root.get("inference_allowed_mirroring_axes")
    epoch = root.get("current_epoch")
    fold = init_args.get("fold") if radnn else None
    source_fold = None if fold is None else (
        "all" if fold == "all" else parse_integer(fold, name="RadNN checkpoint fold")
    )
    return UpstreamCheckpoint(
        network_weights=parse_mapping(root.get("network_weights"), name="network_weights"),
        trainer_name=parse_string(root.get("trainer_name"), name="trainer_name"),
        configuration=parse_string(init_args.get("configuration"), name="configuration"),
        mirroring_axes=(
            () if axes is None else tuple(
                parse_integer(axis, name="mirroring axis")
                for axis in parse_sequence(axes, name="inference_allowed_mirroring_axes")
            )
        ),
        current_epoch=None if epoch is None else parse_integer(epoch, name="current_epoch"),
        source_fold=source_fold,
    )


def detect_upstream_folds(
    model_folder: str | Path, *, checkpoint_name: str = UPSTREAM_CHECKPOINT
) -> tuple[int | str, ...]:
    """Return the numeric folds, then ``"all"``, whose folder holds ``checkpoint_name``."""
    _require_path_component(checkpoint_name, name="checkpoint name")
    folder = Path(model_folder)
    numeric: list[int] = []
    has_all = False
    for candidate in folder.glob("fold_*"):
        if not (candidate / checkpoint_name).is_file():
            continue
        suffix = candidate.name.removeprefix("fold_")
        if suffix.isascii() and suffix.isdecimal() and str(int(suffix)) == suffix:
            numeric.append(int(suffix))
        elif suffix == "all":
            has_all = True
    folds: tuple[int | str, ...] = (*sorted(numeric), *(("all",) if has_all else ()))
    if not folds:
        raise ContractError(f"no fold_* folder in {folder} contains {checkpoint_name}")
    return folds


def convert_trained_model(
    source: str | Path,
    destination: str | Path,
    *,
    folds: Sequence[int | str] | None = None,
    checkpoint_name: str = UPSTREAM_CHECKPOINT,
) -> ConversionResult:
    """Convert a trained upstream model folder into a new MLX model folder.

    Every fold must come from the same trainer and configuration. The trainer must
    be one that builds its network from the plans (``PLANS_BUILT_TRAINERS``);
    otherwise the plans would not describe the trained network. Each fold's weights
    must map onto that network exactly. The finished folder is loaded with
    ``load_model_bundle`` before it is moved into place, so a folder that exists
    is one that loads.

    Args:
        source: Upstream trained model folder with ``plans.json``, ``dataset.json``
            and ``fold_<n>/<checkpoint_name>``.
        destination: New folder to create; it must not exist.
        folds: Folds to convert; ``None`` converts every fold that has the checkpoint.
        checkpoint_name: Upstream checkpoint file name in each fold folder.

    Raises:
        ContractError: If the source is incomplete, the trainer or architecture is
            unsupported, folds disagree, weights do not fit the planned network, or
            the destination exists.
    """
    folder = Path(source)
    if not folder.is_dir():
        raise ContractError(f"trained model folder does not exist: {folder}")
    _require_path_component(checkpoint_name, name="checkpoint name")
    source_plans = read_json_object(folder / "plans.json")
    # Pre-2.4 plans get the architecture block nnU-Net itself reconstructs on load.
    plans_json = upgrade_legacy_plans(source_plans)
    dataset_json = read_json_object(folder / "dataset.json")
    selected = (
        detect_upstream_folds(folder, checkpoint_name=checkpoint_name)
        if folds is None
        else model_metadata.validate_folds(folds)
    )
    paths = [folder / f"fold_{fold}" / checkpoint_name for fold in selected]
    first, first_stamp = _load_stamped_checkpoint(paths[0])
    if first.trainer_name not in PLANS_BUILT_TRAINERS:
        raise ContractError(
            f"trainer {first.trainer_name!r} is not supported: only nnU-Net v2.8.1 trainers "
            "that build the network from plans.json can be converted"
        )
    configuration = first.configuration
    plans = PlansContract.from_payload(plans_json, configuration=configuration)
    semantics = parse_dataset_label_semantics(dataset_json)
    topology = plans.topology_payload()
    model = build_model_from_plans(
        topology,
        configuration=configuration,
        input_channels=model_metadata.model_input_channel_count(dataset_json, plans, semantics),
        output_channels=semantics.output_channels,
    )
    configurations = parse_mapping(topology["configurations"], name="configurations")
    architecture = parse_mapping(
        parse_mapping(configurations[configuration], name=configuration)["architecture"],
        name="architecture",
    )
    spatial_dims = len(plans.configuration.patch_size)

    def write(staging: Path) -> None:
        if plans_json == source_plans:
            shutil.copyfile(folder / "plans.json", staging / "plans.json")
        else:
            (staging / "plans.json").write_text(
                json.dumps(plans_json, indent=2) + "\n", encoding="utf-8"
            )
        shutil.copyfile(folder / "dataset.json", staging / "dataset.json")
        entries: list[dict[str, object]] = []
        for fold, path in zip(selected, paths, strict=True):
            if path == paths[0]:
                try:
                    current_stamp = checkpoint_file_stamp(path)
                except OSError as error:
                    raise ContractError(
                        f"cannot stat upstream checkpoint {path}: {error}"
                    ) from error
                if not _same_instance(current_stamp, first_stamp):
                    raise ContractError(f"upstream checkpoint changed during conversion: {path}")
                checkpoint, stamp = first, first_stamp
            else:
                checkpoint, stamp = _load_stamped_checkpoint(path)
            if checkpoint.source_fold is not None and checkpoint.source_fold != fold:
                raise ContractError(
                    f"RadNN checkpoint records fold {checkpoint.source_fold}, not fold {fold}"
                )
            if (checkpoint.trainer_name, checkpoint.configuration) != (
                first.trainer_name, configuration
            ):
                raise ContractError(f"fold {fold} was trained with a different trainer or "
                                    "configuration than the other folds")
            converted = convert_state_dict(checkpoint.network_weights)
            try:
                load_converted_state(model, converted)
            except ValueError as error:
                raise ContractError(
                    f"fold {fold} weights do not match the network planned in plans.json: {error}"
                ) from error
            save_inference_checkpoint(
                staging / f"fold_{fold}" / MLX_CHECKPOINT,
                model=model,
                state=InferenceCheckpointState(
                    identity=CheckpointIdentity(checkpoint.trainer_name, configuration, fold),
                    current_epoch=checkpoint.current_epoch,
                    spatial_dims=spatial_dims,
                    inference_allowed_mirroring_axes=checkpoint.mirroring_axes,
                    dropped_source_keys=converted.dropped_keys,
                ),
            )
            # Size, timestamps and inode detect retrained or replaced checkpoints. The
            # device number is left out because it changes when a drive is remounted.
            entries.append({
                "fold": fold, "checkpoint": MLX_CHECKPOINT,
                "source_checkpoint": checkpoint_name,
                "source_size_bytes": stamp.size,
                "source_mtime_ns": stamp.mtime_ns,
                "source_inode": stamp.inode,
                "source_ctime_ns": stamp.ctime_ns,
            })
        manifest = {
            "conversion_contract_version": CONVERSION_CONTRACT_VERSION,
            "source_plans": source_plans,
            "source_dataset": dataset_json,
            "engine_version": version("nnunet-mlx"),
            "configuration": configuration,
            "source_profile": DEFAULT_INFERENCE_SOURCE_PROFILE,
            "architecture": architecture["network_class_name"],
            "spatial_dims": spatial_dims,
            "folds": entries,
        }
        (staging / CONVERSION_FILENAME).write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        read_conversion_manifest(staging)
        from nnunet_mlx.model.folder import load_model_bundle

        load_model_bundle(staging, configuration=configuration, folds=selected)

    write_new_directory(Path(destination), write)
    return ConversionResult(Path(destination), configuration, first.trainer_name, selected)


def resolve_results_folder(
    dataset: str, *, configuration: str, trainer: str = "nnUNetTrainer",
    plans: str = "nnUNetPlans", results: str | Path | None = None,
) -> Path:
    """Find ``<results>/<dataset>/<trainer>__<plans>__<configuration>`` as nnU-Net does.

    ``dataset`` is a dataset ID (``3``) or full name (``Dataset003_Liver``); an ID
    selects the one ``Dataset<ID:03d>_*`` folder. ``results`` defaults to the
    ``nnUNet_results`` environment variable.
    """
    _require_path_component(dataset, name="dataset")
    _require_path_component(trainer, name="trainer")
    _require_path_component(plans, name="plans")
    _require_path_component(configuration, name="configuration")
    root_value = results if results is not None else os.environ.get(_RESULTS_VARIABLE)
    if not root_value:
        raise ContractError("set nnUNet_results, or pass a trained model folder with -m")
    root = Path(root_value).expanduser()
    if dataset.isascii() and dataset.isdecimal():
        pattern = re.compile(rf"Dataset{int(dataset):03d}_.+")
        matches = sorted(path.name for path in root.glob("Dataset*")
                         if path.is_dir() and pattern.fullmatch(path.name))
        if len(matches) != 1:
            raise ContractError(f"expected one Dataset{int(dataset):03d}_* folder in {root}, "
                                f"found {len(matches)}")
        dataset = matches[0]
    folder = root / dataset / f"{trainer}__{plans}__{configuration}"
    if not folder.is_dir():
        raise ContractError(f"trained model folder does not exist: {folder}")
    return folder


def _same_resolved(left: Path, right: Path) -> bool:
    try:
        return left.resolve() == right.resolve()
    except OSError:
        return False


def _manifest_source_checkpoints(manifest: Mapping[str, object]) -> set[str]:
    raw_folds = manifest.get("folds")
    if not isinstance(raw_folds, list):
        return set()
    checkpoints: set[str] = set()
    for entry in cast(list[object], raw_folds):
        if isinstance(entry, Mapping):
            name = cast(Mapping[object, object], entry).get("source_checkpoint")
            if isinstance(name, str):
                checkpoints.add(name)
    return checkpoints


def _owned_cache_for_checkpoint(
    target: Path, source_identity: Path, checkpoint_name: str,
) -> bool:
    manifest = _owned_cache_manifest(target, source_identity)
    if manifest is None:
        return False
    checkpoints = _manifest_source_checkpoints(manifest)
    return not checkpoints or checkpoints == {checkpoint_name}


def _is_valid_other_conversion(
    target: Path, source_identity: Path, checkpoint_name: str,
) -> bool:
    if target.is_symlink() or not target.is_dir():
        return False
    marker = target / ".source"
    manifest_path = target / CONVERSION_FILENAME
    if (
        marker.is_symlink()
        or not marker.is_file()
        or manifest_path.is_symlink()
        or not manifest_path.is_file()
    ):
        return False
    try:
        read_conversion_manifest(target)
    except (ContractError, OSError):
        return False
    return not _owned_cache_for_checkpoint(target, source_identity, checkpoint_name)


def _disambiguated_cache_name(
    cache_folder: Path, source_identity: Path, checkpoint_name: str,
) -> str:
    digest = hashlib.sha256(
        f"{source_identity}\0{checkpoint_name}".encode()
    ).hexdigest()[:12]
    if checkpoint_name in _DEFAULT_CACHE_CHECKPOINTS:
        return f"{cache_folder.name}--{digest}"
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(checkpoint_name).stem).strip("._-")
    return f"{cache_folder.name}--{stem or 'checkpoint'}--{digest}"


def _select_cache_target(
    dataset_cache: Path, cache_folder: Path, source_identity: Path, checkpoint_name: str,
) -> Path:
    disambiguated = dataset_cache / _disambiguated_cache_name(
        cache_folder, source_identity, checkpoint_name
    )
    primary = dataset_cache / cache_folder.name
    if checkpoint_name not in _DEFAULT_CACHE_CHECKPOINTS:
        # v0.12.0 kept every checkpoint name under the primary entry.
        if not disambiguated.exists() and _owned_cache_for_checkpoint(
            primary, source_identity, checkpoint_name
        ):
            return primary
        return disambiguated
    if _owned_cache_for_checkpoint(disambiguated, source_identity, checkpoint_name):
        return disambiguated
    if not primary.exists() and not primary.is_symlink():
        return primary
    if _owned_cache_for_checkpoint(primary, source_identity, checkpoint_name):
        return primary
    if _is_valid_other_conversion(primary, source_identity, checkpoint_name):
        return disambiguated
    return primary


def cached_conversion(
    trained_folder: str | Path, *, folds: Sequence[int | str] | None,
    checkpoint_name: str = UPSTREAM_CHECKPOINT, cache: str | Path | None = None,
) -> Path:
    """Return an MLX conversion of ``trained_folder``, converting when needed.

    Conversions live under ``NNUNET_MLX_CACHE`` (default ``~/.cache/nnunet-mlx``) in
    ``converted/<dataset>/<trainer__plans__configuration>``, disambiguating sibling
    entries when parent roots or ``-chk`` checkpoints differ. A conversion is reused
    while it came from the same folder, holds the requested folds, and each source
    checkpoint keeps its recorded stamp, source JSON metadata is unchanged, and all
    payload files exist. A conversion-contract revision also forces rebuilding. Every
    available fold is converted for later fold selections. After a successful refresh,
    obsolete conversions are removed only when they contain just the expected files.
    If exclusive rename is unsupported or the existing directory cannot
    be identified as this source's conversion, the files are preserved and the command
    reports an error; choose another cache.
    """
    _require_path_component(checkpoint_name, name="checkpoint name")
    # Normalize dot components in the cache name without resolving symlink aliases.
    # A trailing /.. must never stand in for one of the cache entry names.
    folder = Path(trained_folder).absolute()
    available = detect_upstream_folds(folder, checkpoint_name=checkpoint_name)
    wanted = available if folds is None else model_metadata.validate_folds(folds)
    missing = [fold for fold in wanted if fold not in available]
    if missing:
        raise ContractError(f"folds {missing} have no {checkpoint_name} in {folder}")
    root = Path(cache or os.environ.get("NNUNET_MLX_CACHE", "~/.cache/nnunet-mlx")).expanduser()
    cache_folder = Path(os.path.normpath(str(folder)))
    if not cache_folder.name or not cache_folder.parent.name:
        raise ContractError("trained folder needs dataset and model directory names")
    source_identity = cache_folder if _same_resolved(cache_folder, folder) else folder
    dataset_cache = root / "converted" / cache_folder.parent.name
    expected_parent = root.resolve() / "converted" / cache_folder.parent.name
    if (dataset_cache.exists() or dataset_cache.is_symlink()) and (
        dataset_cache.resolve() != expected_parent
    ):
        raise ContractError(f"conversion cache has a symlinked parent: {dataset_cache}")
    target = _select_cache_target(dataset_cache, cache_folder, source_identity, checkpoint_name)
    _require_disjoint_cache(target, expected_parent, folder, available, checkpoint_name)
    if _conversion_is_current(target, folder, source_identity, available, checkpoint_name):
        return target
    _require_cache_ownership(target, source_identity)
    dataset_cache.mkdir(parents=True, exist_ok=True)
    lock_path = dataset_cache / f".{target.name}.conversion.lock"
    try:
        lock_fd = os.open(
            lock_path, os.O_CREAT | os.O_WRONLY | os.O_NONBLOCK | os.O_NOFOLLOW, 0o600,
        )
    except OSError as error:
        raise ContractError(f"cannot open conversion cache lock: {lock_path}") from error
    with os.fdopen(lock_fd, "a") as lock:
        if not stat.S_ISREG(os.fstat(lock.fileno()).st_mode):
            raise ContractError(f"conversion cache lock is not a regular file: {lock_path}")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ContractError(f"a conversion process is already using {target}") from error
        _require_disjoint_cache(target, expected_parent, folder, available, checkpoint_name)
        if _conversion_is_current(target, folder, source_identity, available, checkpoint_name):
            return target
        _require_cache_ownership(target, source_identity)
        with TemporaryDirectory(dir=dataset_cache, prefix=".conversion-") as temporary:
            staged = Path(temporary) / target.name
            convert_trained_model(folder, staged, folds=available, checkpoint_name=checkpoint_name)
            (staged / ".source").write_text(str(source_identity) + "\n", encoding="utf-8")
            _require_disjoint_cache(target, expected_parent, folder, available, checkpoint_name)
            _publish_cache_refresh(staged, target, source_identity)
    return target


def _require_disjoint_cache(
    target: Path, expected_parent: Path, folder: Path, folds: tuple[int | str, ...],
    checkpoint_name: str,
) -> None:
    """Refuse any overlap with the source tree or its resolved conversion inputs."""
    if target.parent.resolve() != expected_parent:
        raise ContractError(f"conversion cache has a symlinked parent: {target.parent}")
    if target.is_symlink():
        raise ContractError(f"conversion cache entry must not be a symlink: {target}")
    source, destination = folder.resolve(), target.resolve()
    dependencies = (
        folder / "plans.json", folder / "dataset.json",
        *(folder / f"fold_{fold}" / checkpoint_name for fold in folds),
    )
    if (
        destination.is_relative_to(source)
        or source.is_relative_to(destination)
        or any(path.resolve().is_relative_to(destination) for path in dependencies)
    ):
        raise ContractError(
            f"conversion cache overlaps trained model files: {target}; "
            "choose another NNUNET_MLX_CACHE"
        )


def _owned_cache_manifest(target: Path, folder: Path) -> dict[str, object] | None:
    """Recognize a source marker and recorded folds without requiring all payloads to exist."""
    marker = target / ".source"
    manifest = target / CONVERSION_FILENAME
    try:
        if (
            target.is_symlink() or not target.is_dir()
            or marker.is_symlink() or not marker.is_file()
            or manifest.is_symlink() or not manifest.is_file()
            or marker.read_text(encoding="utf-8") != str(folder) + "\n"
        ):
            return None
        payload = read_json_object(manifest)
    except (ContractError, OSError, UnicodeError):
        return None
    folds = payload.get("folds")
    # Only a cached conversion records which source checkpoint each fold came from.
    if not payload.keys() >= CONVERSION_FIELDS or not isinstance(folds, list) or not folds:
        return None
    owned = all(
        isinstance(fold, dict) and "source_checkpoint" in fold
        for fold in cast(list[object], folds)
    )
    return payload if owned else None


def _require_cache_ownership(target: Path, folder: Path) -> None:
    if (target.exists() or target.is_symlink()) and _owned_cache_manifest(target, folder) is None:
        raise ContractError(
            f"refusing to replace unowned conversion cache: {target}; "
            "choose another NNUNET_MLX_CACHE"
        )


def _rename_cache_exclusive(source: Path, target: Path) -> None:
    """Publish on supported macOS filesystems without replacing even an empty target."""
    try:
        rename = cast(
            Callable[[bytes, bytes, int], int],
            ctypes.CFUNCTYPE(
                ctypes.c_int, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint, use_errno=True,
            )(("renamex_np", ctypes.CDLL(None))),
        )
    except AttributeError as error:
        raise ContractError(
            "conversion cache requires exclusive directory rename support"
        ) from error
    # Darwin <sys/stdio.h>: RENAME_EXCL. A non-supporting filesystem fails closed.
    if rename(os.fsencode(source), os.fsencode(target), 0x00000004) != 0:
        detail = ctypes.get_errno()
        raise OSError(detail, os.strerror(detail), target)


def _discard_previous_conversion(previous: Path, folder: Path) -> None:
    """Keep parked generations with unrecognized files or links for manual recovery."""
    manifest = _owned_cache_manifest(previous, folder)
    if manifest is None:
        return
    expected = {".source", CONVERSION_FILENAME, "plans.json", "dataset.json"}
    for entry in cast(list[dict[str, object]], manifest["folds"]):
        fold = str(entry.get("fold"))
        if not re.fullmatch(r"all|[0-9]+", fold) or entry.get("checkpoint") != MLX_CHECKPOINT:
            return
        checkpoint = f"fold_{fold}/{MLX_CHECKPOINT}"
        expected.update((f"fold_{fold}", checkpoint, f"{checkpoint}/weights.safetensors",
                         f"{checkpoint}/state.json"))
    paths = list(previous.rglob("*"))
    for path in paths:
        if path.is_symlink() or path.relative_to(previous).as_posix() not in expected:
            return
    # Only remove files we recognized. A concurrently added file keeps its directory.
    for path in sorted(paths, key=lambda p: len(p.parts), reverse=True):
        if path.is_dir():
            path.rmdir()
        else:
            path.unlink()
    previous.rmdir()
    previous.parent.rmdir()


def _publish_cache_refresh(staged: Path, target: Path, folder: Path) -> None:
    """Retain the old generation until exclusive publication succeeds."""
    _require_cache_ownership(target, folder)
    previous: Path | None = None
    if target.exists():
        archive = Path(mkdtemp(dir=target.parent, prefix=f".{target.name}.previous-"))
        previous = archive / target.name
        try:
            _rename_cache_exclusive(target, previous)
        except (ContractError, OSError) as error:
            archive.rmdir()
            raise ContractError(
                f"cannot park previous conversion cache {target}: {error}"
            ) from error
    try:
        _rename_cache_exclusive(staged, target)
    except (ContractError, OSError) as error:
        if previous is not None:
            try:
                _rename_cache_exclusive(previous, target)
            except (ContractError, OSError):
                raise ContractError(
                    f"cannot publish conversion cache {target}; previous cache kept at {previous}"
                ) from error
            previous.parent.rmdir()
        raise ContractError(f"cannot publish conversion cache {target}: {error}") from error
    if previous is not None:
        try:
            _discard_previous_conversion(previous, folder)
        except OSError as error:
            warnings.warn(f"cannot clean previous conversion at {previous}: {error}", stacklevel=2)


def _conversion_is_current(
    target: Path,
    folder: Path,
    source_identity: Path,
    folds: tuple[int | str, ...],
    checkpoint_name: str,
) -> bool:
    """Check source metadata, conversion semantics and expected payload availability."""
    manifest = _owned_cache_manifest(target, source_identity)
    if manifest is None:
        return False
    try:
        read_conversion_manifest(target)
        source_plans = read_json_object(folder / "plans.json")
        source_dataset = read_json_object(folder / "dataset.json")
        if (
            manifest.get("conversion_contract_version") != CONVERSION_CONTRACT_VERSION
            or manifest.get("source_plans") != source_plans
            or manifest.get("source_dataset") != source_dataset
            or read_json_object(target / "plans.json") != upgrade_legacy_plans(source_plans)
            or read_json_object(target / "dataset.json") != source_dataset
        ):
            return False
    except ContractError:
        return False
    recorded: dict[object, tuple[object, object, object, object, object]] = {}
    for value in parse_sequence(manifest.get("folds"), name="conversion folds"):
        entry = parse_mapping(value, name="conversion fold")
        recorded[entry.get("fold")] = (
            entry.get("source_checkpoint"),
            entry.get("source_size_bytes"),
            entry.get("source_mtime_ns"),
            entry.get("source_inode"),
            entry.get("source_ctime_ns"),
        )
    if set(recorded) != set(folds):
        return False
    for fold in folds:
        try:
            file_stamp = checkpoint_file_stamp(folder / f"fold_{fold}" / checkpoint_name)
        except OSError:
            return False
        checkpoint, size, mtime_ns, inode, ctime_ns = recorded[fold]
        if (checkpoint, size, mtime_ns) != (
            checkpoint_name, file_stamp.size, file_stamp.mtime_ns,
        ):
            return False
        # Conversions written by v0.12.0 and earlier record only size and mtime.
        if (inode, ctime_ns) not in (
            (None, None), (file_stamp.inode, file_stamp.ctime_ns),
        ):
            return False
    return True
