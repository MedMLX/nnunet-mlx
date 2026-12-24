"""Reference helpers for direct upstream model comparisons in tests."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, TypedDict

if TYPE_CHECKING:
    from torch import device as Device
    from torch.nn import Module as TorchModule

import numpy as np
import numpy.typing as npt

from nnunet_reference.arrays import NumericArray

type FloatArray = npt.NDArray[np.float32]
type Properties = dict[str, object]
type Slicer = tuple[slice, ...]



class Architecture(TypedDict):
    network_class_name: str
    arch_kwargs: dict[str, object]
    _kw_requires_import: list[str]


class ConfigurationPayload(TypedDict):
    architecture: Architecture


class SourceReader(Protocol):
    def read_images(self, image_fnames: list[str]) -> tuple[FloatArray, Properties]:
        """Read source image channels and their spatial properties."""
        ...
    def write_seg(self, seg: NumericArray, output_fname: str, properties: Properties) -> None:
        """Write a source segmentation with its spatial properties."""
        ...


class SourcePreprocessor(Protocol):
    def run_case_npy(
        self,
        data: FloatArray,
        seg: None,
        properties: Properties,
        plans_manager: SourcePlans,
        configuration_manager: SourceConfiguration,
        dataset_json: Properties,
    ) -> tuple[FloatArray, NumericArray | None, Properties]:
        """Preprocess source image arrays with plans and dataset metadata."""
        ...


class PreprocessorFactory(Protocol):
    def __call__(self, *, verbose: bool) -> SourcePreprocessor:
        """Construct the source preprocessor."""
        ...


class SourceConfiguration(Protocol):
    configuration: ConfigurationPayload
    patch_size: list[int]
    preprocessor_class: PreprocessorFactory


class SourceLabels(Protocol):
    num_segmentation_heads: int


class SourcePlans(Protocol):
    def get_configuration(self, configuration_name: str) -> SourceConfiguration:
        """Resolve a named source plans configuration."""
        ...
    def get_label_manager(self, dataset_json: Properties) -> SourceLabels:
        """Create source label semantics from dataset metadata."""
        ...
    def image_reader_writer_class(self) -> SourceReader:
        """Construct the plans-selected image reader and writer."""
        ...


class PlansModule(Protocol):
    def PlansManager(self, plans_file_or_dict: Properties) -> SourcePlans:
        """Construct an upstream plans manager."""
        ...


class SourcePredictor(Protocol):
    def manual_initialization(
        self,
        network: TorchModule,
        plans_manager: SourcePlans,
        configuration_manager: SourceConfiguration,
        parameters: None,
        dataset_json: Properties,
        trainer_name: str,
        inference_allowed_mirroring_axes: tuple[int, ...] | list[int] | None,
    ) -> None:
        """Initialize a source predictor with a network and fold parameters."""
        ...


class PredictionModule(Protocol):
    def nnUNetPredictor(
        self,
        *,
        tile_step_size: float,
        use_gaussian: bool,
        use_mirroring: bool,
        perform_everything_on_device: bool,
        device: Device,
        verbose: bool,
        verbose_preprocessing: bool,
        allow_tqdm: bool,
    ) -> SourcePredictor:
        """Construct the upstream sliding-window predictor."""
        ...
