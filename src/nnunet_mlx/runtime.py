"""Explicit MLX runtime boundary and metadata."""

from __future__ import annotations

import importlib.metadata
import os
import platform
import sys
from collections.abc import Callable
from contextlib import suppress
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Literal, Protocol, cast, runtime_checkable

from medmlx_core import runtime as core_runtime
from medmlx_core.errors import InvalidInputError
from medmlx_core.typing import MlxRuntime, NeuralRuntime, Tree, UtilsRuntime
from packaging.specifiers import SpecifierSet
from packaging.version import InvalidVersion

from nnunet_mlx.errors import ContractError
from nnunet_mlx.model.topology import PlainConvUNetSpec, ResidualEncoderUNetSpec
from nnunet_mlx.prediction.source import SMILE_SOURCE_PROFILE

if TYPE_CHECKING:
    from mlx.nn import (
        AvgPool2d,
        AvgPool3d,
        Conv2d,
        Conv3d,
        ConvTranspose2d,
        ConvTranspose3d,
        Module,
    )


class LayerRuntime(NeuralRuntime, Protocol):
    """Add the ``mlx.nn`` layer classes the network subclasses to core's activations."""

    Module: type[Module]
    Conv2d: type[Conv2d]
    Conv3d: type[Conv3d]
    ConvTranspose2d: type[ConvTranspose2d]
    ConvTranspose3d: type[ConvTranspose3d]
    AvgPool2d: type[AvgPool2d]
    AvgPool3d: type[AvgPool3d]

MLX_VERSION_SPEC = ">=0.32.5,<0.33"
_MLX_VERSIONS = SpecifierSet(MLX_VERSION_SPEC, prereleases=False)
_CACHE_LIMIT_ENV = "MEDMLX_MLX_CACHE_LIMIT_MB"
_GIB = 1 << 30
_MIB = 1 << 20
_applied_cache_key: tuple[int, str | None] | None = None


@runtime_checkable
class _CacheLimitRuntime(Protocol):
    def apply_default_cache_limit(self, mx: MlxRuntime | None = None) -> int | None: ...


def _apply_cache_limit(mx: MlxRuntime) -> int | None:
    """Apply medmlx-core's default MLX cache limit, with a bounded fallback on core <0.3.8."""
    global _applied_cache_key
    raw = os.environ.get(_CACHE_LIMIT_ENV)
    key = (id(mx), raw)
    if key == _applied_cache_key:
        return None
    if isinstance(core_runtime, _CacheLimitRuntime):
        limit = core_runtime.apply_default_cache_limit(mx)
        _applied_cache_key = key
        return limit
    if raw is not None and raw.strip():
        text = raw.strip().casefold()
        if text in {"off", "unlimited", "none"}:
            _applied_cache_key = key
            return None
        if not (text.isascii() and text.isdigit()):
            raise InvalidInputError(
                f"{_CACHE_LIMIT_ENV} must be a non-negative integer (MiB) or "
                f"'unlimited'; got {raw!r}"
            )
        target = int(text) * _MIB
    else:
        try:
            total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        except (AttributeError, OSError, ValueError):
            total = 0
        if total <= 0:
            target = _GIB
        elif total <= 24 * _GIB:
            target = 512 * _MIB
        elif total <= 48 * _GIB:
            target = _GIB
        else:
            target = 2 * _GIB
    mx.set_cache_limit(target)
    _applied_cache_key = key
    return target


class CompilableModel[I, O](Protocol):
    """Describe a model with fixed state that MLX can compile."""

    @property
    def state(self) -> object:
        """Return the model state used by MLX compilation."""
        ...

    def __call__(self, values: I, /) -> O:
        """Run the compilable model on its input."""
        ...


class InferenceExecutionState(Protocol):
    """Expose the training flag that gates ordered residual inference."""

    @property
    def training(self) -> bool:
        """Report whether the model is in training mode."""
        ...


@dataclass(frozen=True, slots=True)
class RuntimeInfo:
    """Record active MLX, Python and platform versions and the Metal device.

    Compilation is chosen per model by ``inference_compilation_eligible``, so
    this process-wide record carries no compile flag.
    """

    backend: Literal["metal"]
    mlx_version: str
    python_version: str
    platform: str
    machine: str
    device: str
    dtype: str = "float32"
    module_version: str = ""

    def to_payload(self) -> dict[str, object]:
        """Serialize the active runtime settings."""
        return asdict(self)


def import_mlx() -> tuple[MlxRuntime, LayerRuntime]:
    """Import MLX on Apple Silicon with Metal, or fail before model execution."""

    if (platform.system(), platform.machine()) != ("Darwin", "arm64"):
        raise ContractError("MLX Metal requires Apple-silicon macOS")
    return _mlx_dependencies()


def is_supported_mlx_version(version: str | None) -> bool:
    """Return whether ``version`` satisfies ``MLX_VERSION_SPEC`` (no prereleases)."""
    if not version:
        return False
    with suppress(InvalidVersion):
        return version in _MLX_VERSIONS
    return False


@lru_cache(maxsize=1)
def _mlx_dependencies() -> tuple[MlxRuntime, LayerRuntime]:
    """Import MLX core and nn modules, requiring a release matching ``MLX_VERSION_SPEC``."""
    from medmlx_core.errors import MissingDependencyError
    from medmlx_core.runtime import import_mlx as import_metal

    try:
        import_metal()
        import mlx.core as core
        import mlx.nn as nn
    except MissingDependencyError as error:
        raise ContractError(str(error)) from error
    except ModuleNotFoundError as error:
        raise ContractError(f"MLX {MLX_VERSION_SPEC} is required; run `make env`") from error
    version = _mlx_version()
    if not is_supported_mlx_version(version):
        raise ContractError(f"MLX {MLX_VERSION_SPEC} is required, found {version}")
    runtime = cast(MlxRuntime, core)
    _apply_cache_limit(runtime)
    return cast(tuple[MlxRuntime, LayerRuntime], (runtime, nn))


@lru_cache(maxsize=1)
def _mlx_version() -> str:
    """Return the installed MLX distribution version."""
    return importlib.metadata.version("mlx")


def runtime_info() -> RuntimeInfo:
    """Describe the active MLX runtime; raise unless the default device is a Metal GPU."""
    mx, _ = import_mlx()
    device = str(mx.default_device())
    if "gpu" not in device.lower():
        raise ContractError(f"nnU-Net MLX requires a Metal GPU device, found {device}")
    return RuntimeInfo(
        backend="metal",
        mlx_version=_mlx_version(),
        module_version=str(mx.__version__),
        python_version=platform.python_version(),
        platform=sys.platform,
        machine=platform.machine(),
        device=device,
    )


def compile_inference_model[I, O](model: Callable[[I], O]) -> Callable[[I], O]:
    """Compile a fixed-state inference model for the selected MLX accelerator."""

    from nnunet_mlx.model.residency import CheckpointBackedFoldModel

    if isinstance(model, CheckpointBackedFoldModel):
        raise ContractError(
            "compile_models=True is not supported for checkpoint-backed multi-fold models; "
            "use compile_models=False so fold weight changes are applied on every switch"
        )

    if not inference_compilation_eligible(model):
        raise ContractError(f"inference compilation is not qualified for {type(model).__name__}")
    from nnunet_mlx.model import network

    mx, _ = import_mlx()
    if type(model) is network.PlainConvUNet:
        plain = cast(network.PlainConvUNet, model)
        return cast(Callable[[I], O], mx.compile(plain.lazy_logits, inputs=plain.state))
    if isinstance(getattr(model, "spec", None), ResidualEncoderUNetSpec):
        return cast(
            Callable[[I], O],
            network.compile_residual_inference_model(cast(network.ResidualEncoderUNet, model)),
        )
    compiled = cast(CompilableModel[I, O], model)
    return mx.compile(compiled, inputs=compiled.state)


def inference_compilation_eligible(model: object) -> bool:
    """Return whether exact compiled inference is qualified for this class scale."""

    if getattr(model, "inference_precision", "fast-fp32") != "fast-fp32":
        return False
    spec = getattr(model, "spec", None)
    return hasattr(model, "state") and (
        (isinstance(spec, PlainConvUNetSpec) and spec.num_classes <= 3)
        or _residual_inference_eligible(spec)
    )


def validate_inference_execution(model: object) -> None:
    """Reject residual configurations outside the qualified inference envelopes."""

    spec = getattr(model, "spec", None)
    if (
        isinstance(spec, ResidualEncoderUNetSpec)
        and getattr(model, "inference_precision", "fast-fp32") == "source-fp32"
    ):
        execution_state = cast(InferenceExecutionState, model)
        if (
            getattr(model, "inference_source_profile", None) == SMILE_SOURCE_PROFILE
            and getattr(model, "inference_input_shape", None) == (1, 640, 640, 1)
            and not execution_state.training
            and residual_ordered_arithmetic_topology_eligible(spec)
        ):
            return
        raise ContractError(
            "ordered residual inference requires the qualified Metal SMILE envelope"
        )


def _residual_inference_eligible(spec: object) -> bool:
    """Identify the bounded 3D basic residual topology for the optimized path."""
    return (
        isinstance(spec, ResidualEncoderUNetSpec)
        and spec.spatial_dims == 3
        and spec.bottleneck_channels is None
        and spec.num_classes <= 27
    )


def residual_ordered_arithmetic_topology_eligible(spec: object) -> bool:
    """Bound 2-D parity arithmetic to the demonstrated SMILE BasicBlockD topology."""
    return isinstance(spec, ResidualEncoderUNetSpec) and spec == ResidualEncoderUNetSpec(
        input_channels=1,
        num_classes=26,
        features=(32, 64, 128, 256, 512, 512, 512, 512),
        kernel_sizes=((3, 3),) * 8,
        strides=((1, 1),) + ((2, 2),) * 7,
        encoder_blocks=(1, 3, 4, 6, 6, 6, 6, 6),
        decoder_convs=(1,) * 7,
    )


def tree_flatten[T](tree: Tree[T]) -> list[tuple[str, T]]:
    """Flatten a nested MLX parameter tree into named leaves."""
    from mlx import utils

    return cast(UtilsRuntime, utils).tree_flatten(tree)
