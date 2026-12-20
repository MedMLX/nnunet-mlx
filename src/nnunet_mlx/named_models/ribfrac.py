"""RibFrac segments rib fractures (1) on chest CT."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-ribfrac", "Dataset015_RibFrac", "CT",
    (("rib fracture", "rib fracture"),),
    asset_note="Rib fracture segmentation. Weights use CC BY-NC 4.0.",
    channel_label="Chest CT (HU)",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__, label="nnU-Net RibFrac rib fractures",
    summary="Rib fracture segmentation on chest CT.",
    image={"modality": "CT", "units": "HU"},
    example="chest_ct.nii.gz", peak_memory_gb=3.24,
)
run = _model.run
load_model = _model.load_model
