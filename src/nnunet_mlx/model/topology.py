"""Topology specs for the supported nnU-Net v2 networks, parsed from plans.

Only ``PlainConvUNet`` and ``ResidualEncoderUNet`` (2-D or 3-D, InstanceNorm and
LeakyReLU, no dropout, no batch-norm running statistics) are accepted; anything
else raises ``ContractError`` rather than being approximated.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from math import prod

from nnunet_mlx.contracts import (
    parse_boolean as _boolean,
)
from nnunet_mlx.contracts import (
    parse_mapping as _mapping,
)
from nnunet_mlx.contracts import (
    parse_number as _number,
)
from nnunet_mlx.contracts import (
    parse_sequence as _sequence,
)
from nnunet_mlx.errors import ContractError

SpatialShape = tuple[int, ...]

_COMMON_ARCH_KWARGS = frozenset({
    "n_stages",
    "features_per_stage",
    "conv_op",
    "kernel_sizes",
    "strides",
    "n_conv_per_stage_decoder",
    "conv_bias",
    "norm_op",
    "norm_op_kwargs",
    "dropout_op",
    "dropout_op_kwargs",
    "nonlin",
    "nonlin_kwargs",
})
_PLAIN_ARCH_KWARGS = _COMMON_ARCH_KWARGS | {"n_conv_per_stage", "nonlin_first"}
_RESIDUAL_ARCH_KWARGS = _COMMON_ARCH_KWARGS | {
    "n_blocks_per_stage",
    "block",
    "bottleneck_channels",
    "stem_channels",
}


def _positive_int(value: object, *, name: str) -> int:
    """Require a positive integer, excluding booleans."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ContractError(f"{name} must be a positive integer")
    return value


def _positive_ints(value: object, *, name: str) -> tuple[int, ...]:
    """Require a nonempty sequence of positive integers."""
    result = tuple(_positive_int(item, name=name) for item in _sequence(value, name=name))
    if not result:
        raise ContractError(f"{name} must not be empty")
    return result


def _stage_positive_ints(
    value: object, *, stages: int, name: str
) -> tuple[int, ...]:
    """Expand one stage count or validate one positive count per stage."""
    if isinstance(value, int) and not isinstance(value, bool):
        return (_positive_int(value, name=name),) * stages
    result = _positive_ints(value, name=name)
    if len(result) != stages:
        raise ContractError(f"{name} must have one entry per encoder stage")
    return result


def _spatial_rows(value: object, *, name: str) -> tuple[SpatialShape, ...]:
    """Parse consistently two- or three-dimensional positive spatial rows."""
    rows: list[SpatialShape] = []
    for raw_row in _sequence(value, name=name):
        row = _positive_ints(raw_row, name=name)
        if len(row) not in (2, 3):
            raise ContractError(f"{name} rows must contain two or three integers")
        rows.append(row)
    dimensions = {len(row) for row in rows}
    if len(dimensions) != 1:
        raise ContractError(f"{name} rows must use one spatial dimensionality")
    return tuple(rows)


def _validate_architecture_ops(
    kwargs: Mapping[str, object], *, spatial_dims: int
) -> None:
    """Require matching convolution, instance normalization and LeakyReLU operations."""
    conv_op = kwargs.get("conv_op")
    norm_op = kwargs.get("norm_op")
    nonlin = kwargs.get("nonlin")
    expected_conv = f".Conv{spatial_dims}d"
    expected_norm = f".InstanceNorm{spatial_dims}d"
    if not isinstance(conv_op, str) or not conv_op.endswith(expected_conv):
        raise ContractError(
            f"{spatial_dims}-D nnU-Net requires Conv{spatial_dims}d, got {conv_op!r}"
        )
    if not isinstance(norm_op, str) or not norm_op.endswith(expected_norm):
        raise ContractError(
            f"{spatial_dims}-D nnU-Net requires InstanceNorm{spatial_dims}d, "
            f"got {norm_op!r}"
        )
    if not isinstance(nonlin, str) or not nonlin.endswith(".LeakyReLU"):
        raise ContractError(
            f"{spatial_dims}-D nnU-Net requires LeakyReLU, got {nonlin!r}"
        )


def _validate_architecture_semantics(kwargs: Mapping[str, object]) -> None:
    """Reject unsupported normalization, activation and dropout settings."""
    if _boolean(kwargs.get("nonlin_first", False), name="nonlin_first"):
        raise ContractError("unsupported nonlin_first activation ordering")
    stages = len(_sequence(kwargs.get("features_per_stage"), name="features_per_stage"))
    if "n_stages" in kwargs and _positive_int(kwargs["n_stages"], name="n_stages") != stages:
        raise ContractError("n_stages does not match features_per_stage")
    dropout = kwargs.get("dropout_op")
    options = kwargs.get("dropout_op_kwargs")
    if dropout is not None:
        if not isinstance(dropout, str) or dropout not in {
            "torch.nn.Dropout", "torch.nn.Dropout2d", "torch.nn.Dropout3d",
            "torch.nn.modules.dropout.Dropout", "torch.nn.modules.dropout.Dropout2d",
            "torch.nn.modules.dropout.Dropout3d",
        }:
            raise ContractError("unsupported dropout_op")
        dropout_kwargs = _mapping(options, name="dropout_op_kwargs")
        if _number(dropout_kwargs.get("p", 0.5), name="dropout p") != 0:
            raise ContractError("unsupported nonzero dropout")
        if set(dropout_kwargs) - {"p", "inplace"}:
            raise ContractError("unsupported dropout options")
        _boolean(dropout_kwargs.get("inplace", False), name="dropout inplace")
    norm = _mapping(kwargs.get("norm_op_kwargs", {}), name="norm_op_kwargs")
    if set(norm) - {"eps", "affine", "momentum", "track_running_stats"}:
        raise ContractError("unsupported normalization options")
    if _boolean(norm.get("track_running_stats", False), name="track_running_stats"):
        raise ContractError("unsupported normalization running statistics")
    if "momentum" in norm and norm["momentum"] is not None:
        momentum = _number(norm["momentum"], name="normalization momentum")
        if not 0 <= momentum <= 1:
            raise ContractError("normalization momentum must be in [0, 1]")
    nonlin = _mapping(kwargs.get("nonlin_kwargs", {}), name="nonlin_kwargs")
    if set(nonlin) - {"negative_slope", "inplace"}:
        raise ContractError("unsupported activation options")
    _boolean(nonlin.get("inplace", False), name="activation inplace")


def _architecture_kwargs(
    plans: Mapping[str, object],
    configuration: str,
    class_suffix: str,
    *,
    allowed_kwargs: frozenset[str],
) -> tuple[dict[str, object], tuple[SpatialShape, ...]]:
    """Read the resolved configuration and validate its shared layer operations."""
    configurations = _mapping(plans.get("configurations"), name="configurations")
    raw = configurations.get(configuration)
    if raw is None:
        raise ContractError(f"nnU-Net plans lack configuration {configuration!r}")
    config = _mapping(raw, name=configuration)
    architecture = _mapping(config.get("architecture"), name="architecture")
    class_name = architecture.get("network_class_name")
    if not isinstance(class_name, str) or not class_name.endswith(class_suffix):
        raise ContractError(f"unsupported nnU-Net architecture {class_name!r}")
    kwargs = _mapping(architecture.get("arch_kwargs"), name="arch_kwargs")
    unknown = kwargs.keys() - allowed_kwargs
    if unknown:
        raise ContractError(
            f"unsupported {class_suffix.lstrip('.')} arch_kwargs: {', '.join(sorted(unknown))}"
        )
    _validate_architecture_semantics(kwargs)
    kernels = _spatial_rows(kwargs.get("kernel_sizes"), name="kernel_sizes")
    _validate_architecture_ops(kwargs, spatial_dims=len(kernels[0]))
    return kwargs, kernels


@dataclass(frozen=True, slots=True)
class PlainConvUNetSpec:
    """Topology of upstream's ``PlainConvUNet`` (2-D or 3-D), read from nnU-Net plans.

    Per-stage fields are ordered from the highest-resolution encoder stage down to
    the bottleneck. ``kernel_sizes`` and ``strides`` hold one spatial row per
    encoder stage, in the plans' axis order. ``decoder_convs`` has one entry per
    skip connection (``len(features) - 1``).
    """

    input_channels: int
    num_classes: int
    features: tuple[int, ...]
    kernel_sizes: tuple[SpatialShape, ...]
    strides: tuple[SpatialShape, ...]
    encoder_convs: tuple[int, ...]
    decoder_convs: tuple[int, ...]
    conv_bias: bool = True
    norm_eps: float = 1e-5
    # nnU-Net's planner writes affine=True. Omitted plan keys use PyTorch's default.
    norm_affine: bool = True
    leaky_slope: float = 0.01

    def __post_init__(self) -> None:
        """Validate stage lengths, spatial dimensions and normalization parameters."""
        _validate_topology(self, self.encoder_convs, "PlainConvUNet", "encoder")

    @property
    def spatial_dims(self) -> int:
        """Return the number of spatial dimensions in the topology."""
        return len(self.kernel_sizes[0])

    @classmethod
    def from_plans(
        cls,
        plans: Mapping[str, object],
        *,
        configuration: str,
        input_channels: int,
        num_classes: int,
    ) -> PlainConvUNetSpec:
        """Build the spec from ``plans["configurations"][configuration]["architecture"]``.

        ``input_channels`` and ``num_classes`` come from the dataset, not the plans.
        The configuration is looked up directly: ``inherits_from`` is not followed,
        so pass plans whose configuration is already resolved
        (``PlansContract.topology_payload``).

        Raises:
            ContractError: If the architecture class, ops or options are unsupported.
        """
        kwargs, kernel_sizes = _architecture_kwargs(
            plans, configuration, ".PlainConvUNet", allowed_kwargs=_PLAIN_ARCH_KWARGS,
        )
        norm = _mapping(kwargs.get("norm_op_kwargs", {}), name="norm_op_kwargs")
        nonlin = _mapping(kwargs.get("nonlin_kwargs", {}), name="nonlin_kwargs")
        return cls(
            input_channels=input_channels,
            num_classes=num_classes,
            features=_positive_ints(kwargs.get("features_per_stage"), name="features"),
            kernel_sizes=kernel_sizes,
            strides=_spatial_rows(kwargs.get("strides"), name="strides"),
            encoder_convs=_positive_ints(kwargs.get("n_conv_per_stage"), name="encoder"),
            decoder_convs=_positive_ints(
                kwargs.get("n_conv_per_stage_decoder"), name="decoder"
            ),
            conv_bias=_boolean(kwargs.get("conv_bias", False), name="conv_bias"),
            norm_eps=_number(norm.get("eps", 1e-5), name="norm eps"),
            norm_affine=_boolean(norm.get("affine", False), name="norm affine"),
            leaky_slope=_number(nonlin.get("negative_slope", 0.01), name="leaky slope"),
        )

    def to_payload(self) -> dict[str, object]:
        """Serialize the validated plain-convolution topology."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ResidualEncoderUNetSpec:
    """Topology of upstream's ``ResidualEncoderUNet`` (2-D or 3-D), read from nnU-Net plans.

    The encoder uses ``BasicBlockD`` blocks, or ``BottleneckD`` when
    ``bottleneck_channels`` is set (one entry per encoder stage). ``encoder_blocks``
    is the number of residual blocks per stage; all other per-stage fields follow
    the ordering described for ``PlainConvUNetSpec``. ``stem_channels`` of ``None``
    means the stem uses ``features[0]`` channels.
    """

    input_channels: int
    num_classes: int
    features: tuple[int, ...]
    kernel_sizes: tuple[SpatialShape, ...]
    strides: tuple[SpatialShape, ...]
    encoder_blocks: tuple[int, ...]
    decoder_convs: tuple[int, ...]
    conv_bias: bool = True
    norm_eps: float = 1e-5
    norm_affine: bool = True
    leaky_slope: float = 0.01
    stem_channels: int | None = None
    bottleneck_channels: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        """Validate residual stage lengths, spatial dimensions and parameters."""
        _validate_topology(self, self.encoder_blocks, "ResidualEncoderUNet", "residual encoder")
        if self.stem_channels is not None:
            _positive_int(self.stem_channels, name="stem channels")
        if self.bottleneck_channels is not None:
            if len(self.bottleneck_channels) != len(self.features):
                raise ContractError(
                    "bottleneck channels must have one entry per encoder stage"
                )
            for channels in self.bottleneck_channels:
                _positive_int(channels, name="bottleneck channels")

    @property
    def spatial_dims(self) -> int:
        """Return the number of spatial dimensions in the topology."""
        return len(self.kernel_sizes[0])

    @property
    def effective_stem_channels(self) -> int:
        """Return the configured stem width or the first stage width."""
        return self.stem_channels or self.features[0]

    @classmethod
    def from_plans(
        cls,
        plans: Mapping[str, object],
        *,
        configuration: str,
        input_channels: int,
        num_classes: int,
    ) -> ResidualEncoderUNetSpec:
        """Build the spec from ``plans["configurations"][configuration]["architecture"]``.

        See ``PlainConvUNetSpec.from_plans`` for the arguments and lookup rules.

        Raises:
            ContractError: If the architecture class, block type, ops or options are
                unsupported.
        """
        kwargs, kernel_sizes = _architecture_kwargs(
            plans, configuration, ".ResidualEncoderUNet", allowed_kwargs=_RESIDUAL_ARCH_KWARGS,
        )
        features = _positive_ints(kwargs.get("features_per_stage"), name="features")
        block = kwargs.get("block")
        raw_bottlenecks = kwargs.get("bottleneck_channels")
        if block is None or (
            isinstance(block, str) and block.endswith(".BasicBlockD")
        ):
            if raw_bottlenecks is not None:
                raise ContractError(
                    "BasicBlockD plans must not define bottleneck channels"
                )
            bottleneck_channels = None
        elif isinstance(block, str) and block.endswith(".BottleneckD"):
            if raw_bottlenecks is None:
                raise ContractError("BottleneckD requires bottleneck channels")
            bottleneck_channels = _stage_positive_ints(
                raw_bottlenecks,
                stages=len(features),
                name="bottleneck channels",
            )
        else:
            raise ContractError(f"unsupported residual block {block!r}")
        norm = _mapping(kwargs.get("norm_op_kwargs", {}), name="norm_op_kwargs")
        nonlin = _mapping(kwargs.get("nonlin_kwargs", {}), name="nonlin_kwargs")
        raw_stem = kwargs.get("stem_channels")
        stem_channels = (
            None if raw_stem is None else _positive_int(raw_stem, name="stem channels")
        )
        return cls(
            input_channels=input_channels,
            num_classes=num_classes,
            features=features,
            kernel_sizes=kernel_sizes,
            strides=_spatial_rows(kwargs.get("strides"), name="strides"),
            encoder_blocks=_positive_ints(
                kwargs.get("n_blocks_per_stage"), name="encoder blocks"
            ),
            decoder_convs=_positive_ints(
                kwargs.get("n_conv_per_stage_decoder"), name="decoder"
            ),
            conv_bias=_boolean(kwargs.get("conv_bias", False), name="conv_bias"),
            norm_eps=_number(norm.get("eps", 1e-5), name="norm eps"),
            norm_affine=_boolean(norm.get("affine", False), name="norm affine"),
            leaky_slope=_number(nonlin.get("negative_slope", 0.01), name="leaky slope"),
            stem_channels=stem_channels,
            bottleneck_channels=bottleneck_channels,
        )

    def to_payload(self) -> dict[str, object]:
        """Serialize the validated residual-encoder topology."""
        return asdict(self)


def _validate_topology(
    spec: PlainConvUNetSpec | ResidualEncoderUNetSpec,
    encoder_counts: tuple[int, ...],
    class_name: str,
    encoder_name: str,
) -> None:
    """Validate the shared spatial, stage-count and arithmetic contracts."""
    stages = len(spec.features)
    if (
        isinstance(spec.input_channels, bool)
        or spec.input_channels < 1
        or isinstance(spec.num_classes, bool)
        or spec.num_classes < 1
    ):
        raise ContractError(f"{class_name} needs input channels and at least one output")
    if stages < 2:
        raise ContractError(f"{class_name} needs at least two stages")
    if any(len(rows) != stages for rows in (spec.kernel_sizes, spec.strides, encoder_counts)):
        raise ContractError(f"{encoder_name} topology lengths do not match")
    if len(spec.decoder_convs) != stages - 1:
        raise ContractError("decoder topology must have one entry per skip connection")
    dimensions = {len(row) for row in (*spec.kernel_sizes, *spec.strides)}
    if len(dimensions) != 1 or next(iter(dimensions)) not in (2, 3):
        raise ContractError(f"{class_name} requires consistent 2-D or 3-D spatial rows")
    for field_name, values in (
        ("features", spec.features),
        (encoder_name, encoder_counts),
        ("decoder_convs", spec.decoder_convs),
    ):
        for value in values:
            _positive_int(value, name=field_name)
    for row in spec.strides:
        for value in row:
            _positive_int(value, name="strides")
    _number(spec.norm_eps, name="norm eps")
    _number(spec.leaky_slope, name="leaky slope")
    if any(
        isinstance(value, bool) or value < 1 or value % 2 == 0
        for row in spec.kernel_sizes
        for value in row
    ):
        raise ContractError("only positive odd convolution kernels are supported")
    if spec.norm_eps <= 0:
        raise ContractError("normalization epsilon must be positive")
    # The fused maximum equals piecewise LeakyReLU on this range of slopes.
    if not 0 <= spec.leaky_slope <= 1:
        raise ContractError("LeakyReLU negative_slope must be in [0, 1]")


def validate_tile(spec: PlainConvUNetSpec | ResidualEncoderUNetSpec, patch: SpatialShape) -> None:
    """Require each upsampled feature map to align with its encoder skip.

    A strided convolution rounds an odd size up. The first stage has no skip above
    it, so a plain network only needs its output to divide by the later strides.
    Residual shortcuts pool and round down, so they also need the first stride to divide.
    """
    axes = tuple(zip(*spec.strides, strict=True))
    residual = isinstance(spec, ResidualEncoderUNetSpec)
    if len(patch) != len(axes) or any(
        size < 1 or -(-size // first) % prod(later) or (residual and size % first)
        for size, (first, *later) in zip(patch, axes, strict=True)
    ):
        multiples = tuple(prod(axis) for axis in axes)
        raise ContractError(
            f"patch_size {patch} does not align with the network strides; "
            f"use positive sizes divisible by {multiples}"
        )
