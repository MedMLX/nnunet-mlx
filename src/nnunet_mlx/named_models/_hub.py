"""Named models from the DKFZ nnU-Net Model Hub."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from medmlx_core.declarations import ImageInput, InputOption, ModelDeclaration
from medmlx_core.errors import AssetNotReadyError
from medmlx_core.files import PathLike, input_channels
from medmlx_core.outputs import OutputLabel
from medmlx_core.weights import model_folder

from nnunet_mlx import medmlx
from nnunet_mlx.contracts import parse_mapping
from nnunet_mlx.data.labels import parse_dataset_label_semantics
from nnunet_mlx.errors import ContractError
from nnunet_mlx.medmlx_types import RunResult
from nnunet_mlx.named_models import READINESS
from nnunet_mlx.named_models._cohort import MultiImageModel, SingleImageModel
from nnunet_mlx.named_models._orientation import segment_in_axes
from nnunet_mlx.plans import read_json_object
from nnunet_mlx.storage.radnn_checkpoint import read_radnn_checkpoint_metadata

type DatasetLabelValue = int | list[int]
type NamedModel = HubModel | MultiChannelHubModel


def exported_labels(model: NamedModel, dataset: Mapping[str, object]) -> list[OutputLabel]:
    """Bind anatomical names to *decoded values*, never to head indices or region names."""
    expected = _expected_labels(model.foreground, model.dataset_labels, model.ignore_label)
    semantics = parse_dataset_label_semantics(dataset)
    raw = parse_mapping(dataset["labels"], name="dataset labels")
    # Region insertion order binds each head to its training targets. Dictionary
    # equality alone misses swaps, even when regions_class_order stays the same.
    if (
        raw != expected
        or semantics.regions_class_order != model.regions_class_order
        or (semantics.has_regions and list(raw) != list(expected))
    ):
        raise ContractError(
            f"{model.model_id} requires the original {model.dataset} labels {expected} "
            f"and region order {model.regions_class_order}"
        )
    names = _declared_labels(model.foreground, model.declared_labels)
    values = sorted({label.value for label in semantics.label_table if label.value})
    if set(names) != {str(value) for value in values}:
        raise ContractError(
            f"{model.model_id} declares labels {names} but the dataset exports {values}"
        )
    return [
        {"value": 0, "name": "background"},
        *({"value": value, "name": names[str(value)]} for value in values),
    ]


def _folder(model: NamedModel, weights_path: PathLike | None) -> Path:
    """Reject a swapped local model even when the networks have the same output count."""
    folder = model_folder(model.model_id, weights_path)
    channels = (
        {"0": model.channel} if isinstance(model, HubModel)
        else {str(i): name for i, (_, name) in enumerate(model.channels)}
    )
    try:
        dataset = read_json_object(folder / "dataset.json")
        plans = read_json_object(folder / "plans.json")
        source = folder / "fold_all" / "checkpoint_final.safetensors"
        if source.is_file():
            metadata = read_radnn_checkpoint_metadata(source)
            args = parse_mapping(metadata.get("init_args"), name="checkpoint init_args")
            if args.get("plans") != plans or args.get("dataset_json") != dataset:
                raise ContractError(f"Plans or dataset do not match the checkpoint in {folder}")
            if model.regions_class_order is not None:
                # Check the embedded region sequence too. The equality above
                # compares dictionaries without considering insertion order.
                embedded = parse_mapping(args["dataset_json"], name="checkpoint dataset_json")
                exported_labels(model, embedded)
        exported_labels(model, dataset)
    except ContractError as error:
        raise AssetNotReadyError(str(error)) from error
    if (
        dataset.get("name") != model.dataset or plans.get("dataset_name") != model.dataset
        or dataset.get("channel_names") != channels
    ):
        raise AssetNotReadyError(
            f"{model.model_id} requires the {model.dataset} folder with channels {channels}.",
            hint="Omit weights_path to download the matching checkpoint.",
        )
    return folder


def _expected_labels(
    foreground: tuple[tuple[str, str], ...],
    dataset_labels: Mapping[str, DatasetLabelValue] | None,
    ignore_label: int | None,
) -> dict[str, DatasetLabelValue]:
    if dataset_labels is not None:
        return dict(dataset_labels)
    labels: dict[str, DatasetLabelValue] = {
        "background": 0, **{key: i for i, (key, _) in enumerate(foreground, 1)},
    }
    if ignore_label is not None:
        labels["ignore"] = ignore_label
    return labels


def _declared_labels(
    foreground: tuple[tuple[str, str], ...],
    declared_labels: tuple[tuple[int, str], ...] | None,
) -> dict[str, str]:
    if declared_labels is not None:
        return {str(value): name for value, name in declared_labels}
    return {str(i): name for i, (_, name) in enumerate(foreground, 1)}


@dataclass(frozen=True, slots=True)
class _DatasetModel:
    """One dataset's classes, weights and MedMLX declaration, whatever its channel count."""

    model_id: str
    dataset: str
    label: str = field(kw_only=True)
    summary: str = field(kw_only=True)
    peak_memory_gb: float = field(kw_only=True)
    asset_note: str = field(kw_only=True)
    checkpoint_label: str | None = field(default=None, kw_only=True)
    # Publisher keys and searchable anatomical names, in voxel-value order.
    foreground: tuple[tuple[str, str], ...] = field(default=(), kw_only=True)
    dataset_labels: Mapping[str, DatasetLabelValue] | None = field(default=None, kw_only=True)
    regions_class_order: tuple[int, ...] | None = field(default=None, kw_only=True)
    ignore_label: int | None = field(default=None, kw_only=True)
    declared_labels: tuple[tuple[int, str], ...] | None = field(default=None, kw_only=True)

    @property
    def declaration(self) -> ModelDeclaration:
        """Declare a ``dkfz`` table entry, whose name is its model ID in identifier form."""
        name = self.model_id.removeprefix("nnunet-").replace("-", "_")
        return self.declare(f"nnunet_mlx.named_models.dkfz:{name}.")

    def declare(self, prefix: str) -> ModelDeclaration:
        """Expose identical single-case and cohort settings through MedMLX.

        Args:
            prefix: Reference text before ``run`` and ``load_model``, ending in ``:`` or ``.``.
        """
        options, examples = self._inputs()
        return {
            "id": self.model_id, "label": self.label, "task": "segmentation",
            "readiness": READINESS, "run": f"{prefix}run", "cohort": f"{prefix}load_model",
            "input_requirements": options,
            "validate_arguments": "nnunet_mlx.medmlx:validate_arguments",
            "estimate_peak_bytes": "nnunet_mlx.medmlx:estimate_peak_bytes",
            "summary": self.summary, "peak_memory_gb": self.peak_memory_gb,
            "labels": _declared_labels(self.foreground, self.declared_labels),
            "example_arguments": {**examples, "output_dir": f"{self.model_id}_out"},
        }

    def _inputs(self) -> tuple[list[InputOption], dict[str, object]]:
        """Return the accepted image inputs and the matching example arguments."""
        raise NotImplementedError


@dataclass(frozen=True, slots=True)
class HubModel(_DatasetModel):
    """Bind one single-channel dataset's channel and class order to its fold_all model."""

    channel: str
    channel_label: str | None = field(default=None, kw_only=True)
    image: ImageInput = field(kw_only=True)
    extra_images: tuple[ImageInput, ...] = field(default=(), kw_only=True)
    example: str = field(kw_only=True)
    # Direction of the training scans' voxel axes. Set it for a model that labels left and
    # right and was trained without left-right mirroring: it tells the sides by voxel order.
    trained_axes: str | None = field(default=None, kw_only=True)

    def _inputs(self) -> tuple[list[InputOption], dict[str, object]]:
        images = (self.image, *self.extra_images)
        return [{"images": {"image_path": item}} for item in images], {"image_path": self.example}

    def run(
        self, *, image_path: PathLike, output_dir: PathLike, weights_path: PathLike | None = None,
        overwrite: bool = False, use_mirroring: bool = True, step_fraction: float = 0.5,
    ) -> RunResult:
        """Segment one volume with the full-training-set checkpoint on its original grid.

        Args:
            image_path: One 3D NIfTI scan matching the model's acquisition requirements.
            output_dir: Folder for mask.nii.gz, created if missing.
            weights_path: Local model folder containing fold_all. Omit for automatic download.
            overwrite: Replace an existing output mask.
            use_mirroring: Average test-time flips as in the publisher's default prediction.
            step_fraction: Sliding-window step as a fraction of the patch, in (0, 1].
        """
        def predict(image: Path, destination: Path, replace: bool) -> RunResult:
            return medmlx.segment_case(
                download_id=self.model_id if weights_path is None else None,
                named_model=self,
                weights_path=lambda: _folder(self, weights_path), configuration="3d_fullres",
                folds=["all"], use_mirroring=use_mirroring, step_fraction=step_fraction,
                image_paths=[image], output_dir=destination, overwrite=replace,
                grid_of="image_path",
            )

        (source,), _ = medmlx.check_request(
            [image_path], output_dir=output_dir, overwrite=overwrite, folds=["all"],
            use_mirroring=use_mirroring, step_fraction=step_fraction,
        )
        output = Path(output_dir).expanduser()
        if self.trained_axes is None:
            return predict(source, output, overwrite)
        return segment_in_axes(
            source, output, axes=self.trained_axes, name=self.model_id, overwrite=overwrite,
            predict=predict,
        )

    def load_model(
        self, *, weights_path: PathLike | None = None, use_mirroring: bool = True,
        step_fraction: float = 0.5,
    ) -> SingleImageModel:
        """Load the same checkpoint once for a series of individual scans."""
        return SingleImageModel(medmlx.load_model(
            weights_path=lambda: _folder(self, weights_path), configuration="3d_fullres",
            folds=["all"], use_mirroring=use_mirroring, step_fraction=step_fraction,
        ), named_model=self, trained_axes=self.trained_axes)


@dataclass(frozen=True, slots=True)
class MultiChannelHubModel(_DatasetModel):
    """Bind one multi-channel dataset's channel order and classes to its fold_all model."""

    # (caller argument key, dataset.json channel name) in network channel order.
    channels: tuple[tuple[str, str], ...]
    channel_labels: Mapping[str, str] = field(default_factory=dict[str, str], kw_only=True)
    images: Mapping[str, ImageInput] = field(kw_only=True)
    examples: Mapping[str, str] = field(kw_only=True)

    @property
    def channel_keys(self) -> tuple[str, ...]:
        """Return caller ``image_paths`` keys in network channel order."""
        return tuple(key for key, _ in self.channels)

    def _inputs(self) -> tuple[list[InputOption], dict[str, object]]:
        images = {f"image_paths.{key}": self.images[key] for key in self.channel_keys}
        examples = {key: self.examples[key] for key in self.channel_keys}
        return [{"images": images, "same_grid": True}], {"image_paths": examples}

    def run(
        self, *, image_paths: Mapping[str, PathLike], output_dir: PathLike,
        weights_path: PathLike | None = None, overwrite: bool = False, use_mirroring: bool = True,
        step_fraction: float = 0.5,
    ) -> RunResult:
        """Segment co-registered NIfTI channels with the full-training-set checkpoint.

        Args:
            image_paths: Mapping of modality keys to co-registered 3D NIfTI scans on one grid.
            output_dir: Folder for mask.nii.gz, created if missing.
            weights_path: Local model folder containing fold_all. Omit for automatic download.
            overwrite: Replace an existing output mask.
            use_mirroring: Average test-time flips as in the publisher's default prediction.
            step_fraction: Sliding-window step as a fraction of the patch, in (0, 1].
        """
        ordered = input_channels(image_paths, self.channel_keys)
        return medmlx.segment_case(
            download_id=self.model_id if weights_path is None else None,
            named_model=self,
            weights_path=lambda: _folder(self, weights_path), configuration="3d_fullres",
            folds=["all"], use_mirroring=use_mirroring, step_fraction=step_fraction,
            image_paths=list(ordered.values()), output_dir=output_dir, overwrite=overwrite,
            grid_of=f"image_paths.{self.channel_keys[0]}",
        )

    def load_model(
        self, *, weights_path: PathLike | None = None, use_mirroring: bool = True,
        step_fraction: float = 0.5,
    ) -> MultiImageModel:
        """Load the same checkpoint once for a series of co-registered multi-channel cases."""
        return MultiImageModel(medmlx.load_model(
            weights_path=lambda: _folder(self, weights_path), configuration="3d_fullres",
            folds=["all"], use_mirroring=use_mirroring, step_fraction=step_fraction,
        ), self.channel_keys, named_model=self)
