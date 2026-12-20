"""MSD HepaticVessel segments hepatic vessels (1) and tumors (2) on portal venous CT."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-hepaticvessel", "Dataset008_HepaticVessel", "CT",
    (("Vessel", "hepatic vessel"), ("Tumour", "liver tumor")),
    asset_note="Hepatic vessels share one label. Weights use CC BY-SA 4.0.",
    channel_label="Portal venous CT (HU)",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__, label="nnU-Net MSD HepaticVessel",
    summary="Hepatic vessels (one combined class) and liver tumors on portal venous CT.",
    image={"modality": "CT", "units": "HU", "phase": "portal_venous", "contrast": "enhanced"},
    example="portal_venous.nii.gz", peak_memory_gb=3.31,
)
run = _model.run
load_model = _model.load_model
