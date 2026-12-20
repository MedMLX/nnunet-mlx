"""Duke Liver segments the liver across clinical abdominal MRI series."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-duke-liver",
    "Dataset025_DukeLiverDatasetv2",
    "MRI",
    (("liver", "liver"),),
    asset_note="Liver segmentation across abdominal MRI contrasts. Weights use CC BY-NC 4.0.",
    checkpoint_label="Duke Liver abdominal MRI",
    channel_label="Abdominal MRI",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__,
    label="nnU-Net Duke Liver MRI",
    summary="Liver segmentation across clinical abdominal MRI series.",
    image={"modality": "MRI"},
    example="liver_mri.nii.gz",
    peak_memory_gb=6.04,
)
run = _model.run
load_model = _model.load_model
