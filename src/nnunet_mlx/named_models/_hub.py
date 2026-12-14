"""Single-volume models from the DKFZ nnU-Net Model Hub."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from medmlx_core.declarations import ImageInput, ModelDeclaration
from medmlx_core.errors import AssetNotReadyError
from medmlx_core.files import PathLike
from medmlx_core.weights import model_folder

from nnunet_mlx import medmlx
from nnunet_mlx.contracts import parse_mapping
from nnunet_mlx.errors import ContractError
from nnunet_mlx.medmlx_types import RunResult
from nnunet_mlx.named_models import READINESS
from nnunet_mlx.named_models._cohort import SingleImageModel
from nnunet_mlx.plans import read_json_object
from nnunet_mlx.storage.radnn_checkpoint import read_radnn_checkpoint_metadata


@dataclass(frozen=True, slots=True)
class HubModel:
    """Bind one dataset's channel and class order to its full-training-set model."""

    model_id: str
    dataset: str
    channel: str
    # Publisher keys and searchable anatomical names, in voxel-value order.
    foreground: tuple[tuple[str, str], ...]

    def declaration(
        self, module: str, *, label: str, summary: str, image: ImageInput, example: str,
        peak_memory_gb: float,
    ) -> ModelDeclaration:
        """Expose identical single-case and cohort settings through MedMLX."""
        return {
            "id": self.model_id, "label": label, "task": "segmentation",
            "readiness": READINESS, "run": f"{module}:run", "cohort": f"{module}:load_model",
            "input_requirements": [{"images": {"image_path": image}}],
            "summary": summary, "peak_memory_gb": peak_memory_gb,
            "labels": {str(i): name for i, (_, name) in enumerate(self.foreground, 1)},
            "example_arguments": {"image_path": example, "output_dir": f"{self.model_id}_out"},
        }

    def _folder(self, weights_path: PathLike | None) -> Path:
        """Reject a swapped local model even when the networks have the same output count."""
        folder = model_folder(self.model_id, weights_path)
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
        labels = {"background": 0, **{key: i for i, (key, _) in enumerate(self.foreground, 1)}}
        if (
            dataset.get("name") != self.dataset or plans.get("dataset_name") != self.dataset
            or dataset.get("channel_names") != {"0": self.channel}
            or dataset.get("labels") != labels
        ):
            raise AssetNotReadyError(
                f"{self.model_id} requires the {self.dataset} model folder with its original "
                f"{self.channel} channel and labels {labels}.",
                hint="Omit weights_path to download the matching checkpoint.",
            )
        return folder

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
