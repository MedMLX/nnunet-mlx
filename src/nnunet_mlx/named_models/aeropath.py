"""AeroPath segments lungs (1) and airways (2) on chest CT."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-aeropath", "Dataset026_AeroPath", "CT",
    (("lungs", "lungs"), ("ariways", "airways")),
    asset_note="Lungs and airways on chest CT. Weights use CC BY 4.0.",
    checkpoint_label="AeroPath lungs and airways",
    channel_label="Chest CT (HU)",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__, label="nnU-Net AeroPath",
    summary="Lungs and pulmonary airway tree segmentation on chest CT.",
    image={"modality": "CT", "units": "HU"},
    example="chest_ct.nii.gz", peak_memory_gb=2.79,
)
run = _model.run
load_model = _model.load_model
