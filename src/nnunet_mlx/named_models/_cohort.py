"""Per-case inputs for named models sharing a loaded nnU-Net predictor."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Self

from medmlx_core.files import PathLike, input_channels

from nnunet_mlx import medmlx
from nnunet_mlx.medmlx_types import RunResult

if TYPE_CHECKING:
    from nnunet_mlx.named_models._hub import NamedModel


class _LoadedModel:
    """Own the predictor for one batch. Case inputs and outputs live only in run."""

    def __init__(
        self, model: medmlx.NnUNetModel, *, named_model: NamedModel | None = None,
    ) -> None:
        self._model = model
        self._named_model = named_model

    def close(self) -> None:
        """Release the predictor and its weights."""
        self._model.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


class SingleImageModel(_LoadedModel):
    """Segment individual volumes on their source grids."""

    def __init__(
        self, model: medmlx.NnUNetModel, *, named_model: NamedModel | None = None,
        trained_axes: str | None = None,
    ) -> None:
        super().__init__(model, named_model=named_model)
        self._trained_axes = trained_axes

    def run(
        self, *, image_path: PathLike, output_dir: PathLike, overwrite: bool = False,
    ) -> RunResult:
        """Segment one CT or MRI with the loaded model."""
        def predict(image: PathLike, destination: PathLike, replace: bool) -> RunResult:
            return self._model.segment_case(
                named_model=self._named_model,
                image_paths=[image], output_dir=destination, overwrite=replace,
                grid_of="image_path",
            )

        if self._named_model is None or self._trained_axes is None:
            return predict(image_path, output_dir, overwrite)
        from nnunet_mlx.named_models._orientation import segment_in_axes

        (source,), _ = medmlx.check_request(
            [image_path], output_dir=output_dir, overwrite=overwrite,
        )
        return segment_in_axes(
            source, Path(output_dir).expanduser(), axes=self._trained_axes,
            name=self._named_model.model_id, overwrite=overwrite, predict=predict,
        )


class MultiImageModel(_LoadedModel):
    """Keep the checkpoint's channel order fixed across cases."""

    def __init__(
        self, model: medmlx.NnUNetModel, channels: tuple[str, ...], *,
        named_model: NamedModel | None = None,
    ) -> None:
        super().__init__(model, named_model=named_model)
        self._channels = channels

    def run(
        self, *, image_paths: Mapping[str, PathLike], output_dir: PathLike,
        overwrite: bool = False,
    ) -> RunResult:
        """Validate and order the named modalities before segmentation."""
        channels = input_channels(image_paths, self._channels)
        return self._model.segment_case(
            named_model=self._named_model,
            image_paths=list(channels.values()), output_dir=output_dir, overwrite=overwrite,
            grid_of=f"image_paths.{self._channels[0]}",
        )
