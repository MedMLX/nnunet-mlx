"""Local nnU-Net model-folder segmentation, MedMLX model ``nnunet``."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, cast

from medmlx_core.declarations import ModelDeclaration
from medmlx_core.errors import InvalidInputError
from medmlx_core.files import PathLike

from nnunet_mlx import medmlx
from nnunet_mlx.medmlx_types import RunResult
from nnunet_mlx.named_models import READINESS
from nnunet_mlx.training.medmlx import train_folder

train = train_folder

MODEL: ModelDeclaration = {
    "id": "nnunet",
    "label": "nnU-Net (local model folder)",
    "task": "segmentation",
    "readiness": READINESS,
    "run": "nnunet_mlx.named_models.folder:run",
    "validate_arguments": "nnunet_mlx.named_models.folder:validate_arguments",
    "cohort": "nnunet_mlx.named_models.folder:load_model",
    "train": "nnunet_mlx.training.medmlx:train_folder",
    "requires_weights": True,
    "setup_supported": False,
    "summary": (
        "Segment a single- or multi-channel volume using a local native MLX or v1 "
        "SafeTensors nnU-Net model folder, or train a new model on Apple Silicon."
    ),
    "example_arguments": {
        "image_path": "scan.nii.gz",
        "weights_path": "nnunet_model",
        "output_dir": "nnunet_out",
    },
}


def _resolve_images(
    image_path: PathLike | None, image_paths: Sequence[PathLike] | None
) -> tuple[Sequence[PathLike], str]:
    if image_path is not None and image_paths is None:
        return [image_path], "image_path"
    if image_paths is not None and image_path is None:
        if (
            not isinstance(cast(object, image_paths), Sequence)
            or isinstance(image_paths, (str, bytes))
            or not image_paths
        ):
            raise InvalidInputError("image_paths must be a non-empty sequence of paths")
        return image_paths, "image_paths.0"
    raise InvalidInputError("Give exactly one of image_path and image_paths")


def validate_arguments(
    *, image_path: PathLike | None, image_paths: Sequence[PathLike] | None,
    folds: Sequence[int | str] | None = None, checkpoint_name: object = "checkpoint_final",
    precision: Literal["fast-fp32", "fast-fp16", "source-fp32"] = "fast-fp32",
    step_fraction: float = 0.5, use_mirroring: bool = True,
    overwrite: bool = False, save_probabilities: bool = False, **_: object,
) -> None:
    """Check the channel input choice and predictor options before weights or images are opened."""
    _resolve_images(image_path, image_paths)
    medmlx.validate_arguments(
        folds=folds, checkpoint_name=checkpoint_name, precision=precision,
        step_fraction=step_fraction, use_mirroring=use_mirroring, overwrite=overwrite,
        save_probabilities=save_probabilities,
    )


def run(
    *,
    weights_path: PathLike,
    output_dir: PathLike,
    image_path: PathLike | None = None,
    image_paths: Sequence[PathLike] | None = None,
    configuration: str | None = None,
    folds: Sequence[int | str] | None = None,
    checkpoint_name: str = "checkpoint_final",
    precision: Literal["fast-fp32", "fast-fp16", "source-fp32"] = "fast-fp32",
    step_fraction: float = 0.5,
    use_mirroring: bool = True,
    save_probabilities: bool = False,
    overwrite: bool = False,
) -> RunResult:
    """Segment one case with a local nnU-Net model folder on Apple Silicon.

    Args:
        weights_path: Local native MLX or v1 SafeTensors nnU-Net model folder.
        output_dir: Folder for ``mask.nii.gz`` (or ``mask.nii``); created if missing.
        image_path: Single-channel input NIfTI volume. Give exactly one of
            ``image_path`` and ``image_paths``.
        image_paths: Input NIfTI volumes in ``dataset.json`` channel order for
            single- or multi-channel models.
        configuration: Plans configuration to run; omitted detects the configuration
            recorded in the first selected fold's checkpoint.
        folds: Folds to ensemble; omitted selects every numeric fold with the
            checkpoint, or ``["all"]`` when only ``fold_all`` is present.
        checkpoint_name: Checkpoint directory or SafeTensors stem inside each fold.
        precision: ``fast-fp32`` (default), ``fast-fp16``, or ``source-fp32``.
        step_fraction: Sliding-window step as a fraction of the patch, in (0, 1].
        use_mirroring: Average the checkpoint's test-time flips.
        save_probabilities: Also write class probabilities and their properties.
        overwrite: Replace existing outputs; input/output aliases are refused.
    """
    images, grid_of = _resolve_images(image_path, image_paths)
    return medmlx.segment_case(
        weights_path=weights_path,
        image_paths=images,
        output_dir=output_dir,
        overwrite=overwrite,
        configuration=configuration,
        folds=folds,
        checkpoint_name=checkpoint_name,
        precision=precision,
        step_fraction=step_fraction,
        use_mirroring=use_mirroring,
        save_probabilities=save_probabilities,
        grid_of=grid_of,
    )


class FolderModel:
    """One loaded local nnU-Net model folder reused across serial cases."""

    def __init__(self, model: medmlx.NnUNetModel) -> None:
        """Own ``model``, released by :meth:`close`."""
        self._model = model

    def run(
        self,
        *,
        output_dir: PathLike,
        image_path: PathLike | None = None,
        image_paths: Sequence[PathLike] | None = None,
        overwrite: bool = False,
        save_probabilities: bool = False,
    ) -> RunResult:
        """Segment one case with the loaded model folder."""
        images, grid_of = _resolve_images(image_path, image_paths)
        return self._model.segment_case(
            image_paths=images,
            output_dir=output_dir,
            overwrite=overwrite,
            save_probabilities=save_probabilities,
            grid_of=grid_of,
        )

    def close(self) -> None:
        """Release the loaded model."""
        self._model.close()

    def __enter__(self) -> FolderModel:
        """Return this model for a ``with`` block that closes it on exit."""
        return self

    def __exit__(self, *args: object) -> None:
        """Close the model."""
        self.close()


def load_model(
    *,
    weights_path: PathLike,
    configuration: str | None = None,
    folds: Sequence[int | str] | None = None,
    checkpoint_name: str = "checkpoint_final",
    precision: Literal["fast-fp32", "fast-fp16", "source-fp32"] = "fast-fp32",
    step_fraction: float = 0.5,
    use_mirroring: bool = True,
) -> FolderModel:
    """Load a local nnU-Net model folder once to segment several cases."""
    return FolderModel(
        medmlx.load_model(
            weights_path=weights_path,
            configuration=configuration,
            folds=folds,
            checkpoint_name=checkpoint_name,
            precision=precision,
            step_fraction=step_fraction,
            use_mirroring=use_mirroring,
        )
    )
