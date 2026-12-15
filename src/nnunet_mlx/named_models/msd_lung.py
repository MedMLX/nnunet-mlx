"""MSD Lung segments non-small cell lung cancer tumors (1) on chest CT."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-msd-lung", "Dataset006_Lung", "CT",
    (("cancer", "lung tumor"),),
)
MODEL: ModelDeclaration = _model.declaration(
    __name__, label="nnU-Net MSD Lung",
    summary="Non-small cell lung cancer tumor segmentation on chest CT.",
    image={"modality": "CT", "units": "HU"},
    example="chest_ct.nii.gz", peak_memory_gb=2.03,
)
run = _model.run
load_model = _model.load_model
