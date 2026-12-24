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
class HubModel:
    """Bind one single-channel dataset's channel and class order to its fold_all model."""

    model_id: str
    dataset: str
    channel: str
    asset_note: str = field(kw_only=True)
    checkpoint_label: str | None = field(default=None, kw_only=True)
    channel_label: str | None = field(default=None, kw_only=True)
    # Publisher keys and searchable anatomical names, in voxel-value order.
    foreground: tuple[tuple[str, str], ...] = ()
    dataset_labels: Mapping[str, DatasetLabelValue] | None = None
    regions_class_order: tuple[int, ...] | None = None
    ignore_label: int | None = None
    declared_labels: tuple[tuple[int, str], ...] | None = None

    def declaration(
        self, module: str, *, label: str, summary: str, image: ImageInput, example: str,
        peak_memory_gb: float, extra_images: tuple[ImageInput, ...] = (),
    ) -> ModelDeclaration:
        """Expose identical single-case and cohort settings through MedMLX."""
        options: list[InputOption] = [
            {"images": {"image_path": item}} for item in (image, *extra_images)
        ]
        return {
            "id": self.model_id, "label": label, "task": "segmentation",
            "readiness": READINESS, "run": f"{module}:run", "cohort": f"{module}:load_model",
            "input_requirements": options,
            "validate_arguments": "nnunet_mlx.medmlx:validate_arguments",
            "estimate_peak_bytes": "nnunet_mlx.medmlx:estimate_peak_bytes",
            "summary": summary, "peak_memory_gb": peak_memory_gb,
            "labels": _declared_labels(self.foreground, self.declared_labels),
            "example_arguments": {"image_path": example, "output_dir": f"{self.model_id}_out"},
        }

    def run(
        self, *, image_path: PathLike, output_dir: PathLike, weights_path: PathLike | None = None,
        overwrite: bool = False, use_mirroring: bool = True,
    ) -> RunResult:
        """Segment one volume with the full-training-set checkpoint on its original grid.

        Args:
            image_path: One 3D NIfTI scan matching the model's acquisition requirements.
            output_dir: Folder for mask.nii.gz, created if missing.
            weights_path: Local model folder containing fold_all. Omit for automatic download.
            overwrite: Replace an existing output mask.
            use_mirroring: Average test-time flips as in the publisher's default prediction.
        """
        return medmlx.segment_case(
            named_model=self,
            weights_path=lambda: _folder(self, weights_path), configuration="3d_fullres",
            folds=["all"], use_mirroring=use_mirroring, image_paths=[image_path],
            output_dir=output_dir, overwrite=overwrite, grid_of="image_path",
        )

    def load_model(
        self, *, weights_path: PathLike | None = None, use_mirroring: bool = True,
    ) -> SingleImageModel:
        """Load the same checkpoint once for a series of individual scans."""
        return SingleImageModel(medmlx.load_model(
            weights_path=lambda: _folder(self, weights_path), configuration="3d_fullres",
            folds=["all"], use_mirroring=use_mirroring,
        ), named_model=self)


@dataclass(frozen=True, slots=True)
class MultiChannelHubModel:
    """Bind one multi-channel dataset's channel order and classes to its fold_all model."""

    model_id: str
    dataset: str
    # (caller argument key, dataset.json channel name) in network channel order.
    channels: tuple[tuple[str, str], ...]
    asset_note: str = field(kw_only=True)
    checkpoint_label: str | None = field(default=None, kw_only=True)
    channel_labels: Mapping[str, str] = field(default_factory=dict[str, str], kw_only=True)
    foreground: tuple[tuple[str, str], ...] = ()
    dataset_labels: Mapping[str, DatasetLabelValue] | None = None
    regions_class_order: tuple[int, ...] | None = None
    ignore_label: int | None = None
    declared_labels: tuple[tuple[int, str], ...] | None = None

    @property
    def channel_keys(self) -> tuple[str, ...]:
        """Return caller ``image_paths`` keys in network channel order."""
        return tuple(key for key, _ in self.channels)

    def declaration(
        self, module: str, *, label: str, summary: str, images: Mapping[str, ImageInput],
        examples: Mapping[str, str], peak_memory_gb: float,
    ) -> ModelDeclaration:
        """Expose identical single-case and cohort multi-channel settings through MedMLX."""
        return {
            "id": self.model_id, "label": label, "task": "segmentation",
            "readiness": READINESS, "run": f"{module}:run", "cohort": f"{module}:load_model",
            "input_requirements": [{
                "images": {f"image_paths.{key}": images[key] for key in self.channel_keys},
                "same_grid": True,
            }],
            "validate_arguments": "nnunet_mlx.medmlx:validate_arguments",
            "estimate_peak_bytes": "nnunet_mlx.medmlx:estimate_peak_bytes",
            "summary": summary, "peak_memory_gb": peak_memory_gb,
            "labels": _declared_labels(self.foreground, self.declared_labels),
            "example_arguments": {
                "image_paths": {key: examples[key] for key in self.channel_keys},
                "output_dir": f"{self.model_id}_out",
            },
        }

    def run(
        self, *, image_paths: Mapping[str, PathLike], output_dir: PathLike,
        weights_path: PathLike | None = None, overwrite: bool = False, use_mirroring: bool = True,
    ) -> RunResult:
        """Segment co-registered NIfTI channels with the full-training-set checkpoint.

        Args:
            image_paths: Mapping of modality keys to co-registered 3D NIfTI scans on one grid.
            output_dir: Folder for mask.nii.gz, created if missing.
            weights_path: Local model folder containing fold_all. Omit for automatic download.
            overwrite: Replace an existing output mask.
            use_mirroring: Average test-time flips as in the publisher's default prediction.
        """
        ordered = input_channels(image_paths, self.channel_keys)
        return medmlx.segment_case(
            named_model=self,
            weights_path=lambda: _folder(self, weights_path), configuration="3d_fullres",
            folds=["all"], use_mirroring=use_mirroring, image_paths=list(ordered.values()),
            output_dir=output_dir, overwrite=overwrite,
            grid_of=f"image_paths.{self.channel_keys[0]}",
        )

    def load_model(
        self, *, weights_path: PathLike | None = None, use_mirroring: bool = True,
    ) -> MultiImageModel:
        """Load the same checkpoint once for a series of co-registered multi-channel cases."""
        return MultiImageModel(medmlx.load_model(
            weights_path=lambda: _folder(self, weights_path), configuration="3d_fullres",
            folds=["all"], use_mirroring=use_mirroring,
        ), self.channel_keys, named_model=self)
