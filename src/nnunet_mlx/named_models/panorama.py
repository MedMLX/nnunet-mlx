"""PANORAMA segments PDAC, peripancreatic vessels, pancreas and ducts on contrast CT."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-panorama", "Dataset147_PANORAMA", "CT",
    (
        ("PDAC lesion", "pancreatic ductal adenocarcinoma"),
        ("Veins", "peripancreatic veins"),
        ("Arteries", "peripancreatic arteries"),
        ("Pancreas parenchyma", "pancreas"),
        ("Pancreatic duct", "pancreatic duct"),
        ("Common bile duct", "common bile duct"),
    ),
    asset_note=(
        "PDAC, veins, arteries, pancreas parenchyma, pancreatic duct and common bile duct. "
        "Weights use CC BY-NC-SA 4.0."
    ),
    checkpoint_label="PANORAMA pancreatic cancer, ducts and vessels",
    channel_label="Contrast-enhanced abdominal CT (HU)",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__, label="nnU-Net PANORAMA",
    summary="PDAC lesion, peripancreatic veins and arteries, pancreas and ducts on contrast CT.",
    image={"modality": "CT", "units": "HU", "contrast": "enhanced"},
    example="abdomen_ct.nii.gz", peak_memory_gb=2.66,
)
run = _model.run
load_model = _model.load_model
