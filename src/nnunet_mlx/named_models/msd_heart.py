"""MSD Heart segments the left atrium on cardiac MRI."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-msd-heart",
    "Dataset002_Heart",
    "MRI",
    (("left atrium", "left atrium"),),
    asset_note="Left atrium segmentation on cardiac MRI. Weights use CC BY-SA 4.0.",
    channel_label="Cardiac MRI",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__,
    label="nnU-Net MSD Heart left atrium MRI",
    summary="Left atrium segmentation on cardiac MRI.",
    image={"modality": "MRI"},
    example="cardiac_mri.nii.gz",
    peak_memory_gb=2.13,
)
run = _model.run
load_model = _model.load_model
