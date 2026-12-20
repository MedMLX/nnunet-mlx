"""VEELA segments liver (1), hepatic veins (2) and portal veins (3) on portal venous CT."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-veela", "Dataset164_VEELA2025", "CT",
    (("liver", "liver"), ("hepatic vessels", "hepatic vein"), ("portal vessels", "portal vein")),
    asset_note="Separate hepatic and portal veins. Weights use CC BY-NC-SA 4.0.",
    checkpoint_label="VEELA 2025",
    channel_label="Portal venous CT (HU)",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__, label="nnU-Net VEELA",
    summary="Liver, hepatic veins and portal veins as separate labels on portal venous CT.",
    image={"modality": "CT", "units": "HU", "phase": "portal_venous", "contrast": "enhanced"},
    example="portal_venous.nii.gz", peak_memory_gb=3.35,
)
run = _model.run
load_model = _model.load_model
