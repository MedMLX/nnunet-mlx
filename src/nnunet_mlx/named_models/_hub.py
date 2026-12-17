"""Named models from the DKFZ nnU-Net Model Hub."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from medmlx_core.declarations import ImageInput, InputOption, ModelDeclaration
from medmlx_core.errors import AssetNotReadyError
from medmlx_core.files import PathLike, input_channels
from medmlx_core.weights import model_folder

from nnunet_mlx import medmlx
from nnunet_mlx.contracts import parse_mapping
from nnunet_mlx.errors import ContractError
from nnunet_mlx.medmlx_types import RunResult
from nnunet_mlx.named_models import READINESS
from nnunet_mlx.named_models._cohort import MultiImageModel, SingleImageModel
from nnunet_mlx.plans import read_json_object
from nnunet_mlx.storage.radnn_checkpoint import read_radnn_checkpoint_metadata

type DatasetLabelValue = int | list[int]


def _validate_hub_folder(
    *,
    model_id: str,
    dataset_name: str,
    channel_names: Mapping[str, str],
    labels: Mapping[str, DatasetLabelValue],
    regions_class_order: tuple[int, ...] | None,
    weights_path: PathLike | None,
) -> Path:
    """Reject a swapped local model even when the networks have the same output count."""
    folder = model_folder(model_id, weights_path)
    try:
        dataset = read_json_object(folder / "dataset.json")
        plans = read_json_object(folder / "plans.json")
        source = folder / "fold_all" / "checkpoint_final.safetensors"
        if source.is_file():
            metadata = read_radnn_checkpoint_metadata(source)
            args = parse_mapping(metadata.get("init_args"), name="checkpoint init_args")
            if args.get("plans") != plans or args.get("dataset_json") != dataset:
                raise ContractError(f"Plans or dataset do not match the checkpoint in {folder}")
    except ContractError as error:
        raise AssetNotReadyError(str(error)) from error
    regions_ok = (
        regions_class_order is None
        or dataset.get("regions_class_order") == list(regions_class_order)
    )
    if (
        dataset.get("name") != dataset_name or plans.get("dataset_name") != dataset_name
        or dataset.get("channel_names") != dict(channel_names)
        or dataset.get("labels") != dict(labels)
        or not regions_ok
    ):
        raise AssetNotReadyError(
            f"{model_id} requires the {dataset_name} model folder with its original "
            f"channels {dict(channel_names)} and labels {dict(labels)}.",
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

    def _folder(self, weights_path: PathLike | None) -> Path:
        return _validate_hub_folder(
            model_id=self.model_id,
            dataset_name=self.dataset,
            channel_names={"0": self.channel},
            labels=_expected_labels(self.foreground, self.dataset_labels, self.ignore_label),
            regions_class_order=self.regions_class_order,
            weights_path=weights_path,
        )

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
            weights_path=lambda: self._folder(weights_path), configuration="3d_fullres",
            folds=["all"], use_mirroring=use_mirroring, image_paths=[image_path],
            output_dir=output_dir, overwrite=overwrite, grid_of="image_path",
        )

    def load_model(
        self, *, weights_path: PathLike | None = None, use_mirroring: bool = True,
    ) -> SingleImageModel:
        """Load the same checkpoint once for a series of individual scans."""
        return SingleImageModel(medmlx.load_model(
            weights_path=lambda: self._folder(weights_path), configuration="3d_fullres",
            folds=["all"], use_mirroring=use_mirroring,
        ))


@dataclass(frozen=True, slots=True)
class MultiChannelHubModel:
    """Bind one multi-channel dataset's channel order and classes to its fold_all model."""

    model_id: str
    dataset: str
    # (caller argument key, dataset.json channel name) in network channel order.
    channels: tuple[tuple[str, str], ...]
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

    def _folder(self, weights_path: PathLike | None) -> Path:
        return _validate_hub_folder(
            model_id=self.model_id,
            dataset_name=self.dataset,
            channel_names={str(i): name for i, (_, name) in enumerate(self.channels)},
            labels=_expected_labels(self.foreground, self.dataset_labels, self.ignore_label),
            regions_class_order=self.regions_class_order,
            weights_path=weights_path,
        )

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
            weights_path=lambda: self._folder(weights_path), configuration="3d_fullres",
            folds=["all"], use_mirroring=use_mirroring, image_paths=list(ordered.values()),
            output_dir=output_dir, overwrite=overwrite,
            grid_of=f"image_paths.{self.channel_keys[0]}",
        )

    def load_model(
        self, *, weights_path: PathLike | None = None, use_mirroring: bool = True,
    ) -> MultiImageModel:
        """Load the same checkpoint once for a series of co-registered multi-channel cases."""
        return MultiImageModel(medmlx.load_model(
            weights_path=lambda: self._folder(weights_path), configuration="3d_fullres",
            folds=["all"], use_mirroring=use_mirroring,
        ), self.channel_keys)
