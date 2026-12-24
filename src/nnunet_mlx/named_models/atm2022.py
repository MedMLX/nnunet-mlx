"""ATM22 segments the pulmonary airway tree (1) on chest CT."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-atm2022", "Dataset095_ATM2022", "CT",
    (("airway tree", "airway tree"),),
    asset_note="Pulmonary airway tree. Weights use CC BY-NC 4.0.",
    checkpoint_label="ATM22 airway tree",
    channel_label="Chest CT (HU)",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__, label="nnU-Net ATM22 airways",
    summary="Pulmonary airway tree segmentation on chest CT.",
    image={"modality": "CT", "units": "HU"},
    example="chest_ct.nii.gz", peak_memory_gb=3.46,
)
run = _model.run
load_model = _model.load_model
