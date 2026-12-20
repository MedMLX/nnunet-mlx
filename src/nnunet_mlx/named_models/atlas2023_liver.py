"""ATLAS 2023 segments liver (1) and tumor (2) on contrast-enhanced T1-weighted MRI."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-atlas2023-liver", "Dataset097_atlas_bourgogne", "T1w",
    (("liver", "liver"), ("tumour", "liver tumor")),
    asset_note="Weights use CC BY-NC-SA 4.0.",
    checkpoint_label="ATLAS 2023 liver and tumor",
    channel_label="Contrast-enhanced T1-weighted liver MRI",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__, label="nnU-Net ATLAS 2023 liver MRI",
    summary="Liver and tumor masks on contrast-enhanced T1 MRI in hepatocellular carcinoma (HCC).",
    image={"modality": "MRI", "sequence": "t1ce", "contrast": "enhanced"},
    example="liver_t1ce.nii.gz", peak_memory_gb=3.16,
)
run = _model.run
load_model = _model.load_model
