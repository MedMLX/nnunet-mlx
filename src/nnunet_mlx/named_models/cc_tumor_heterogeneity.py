"""CC-Tumor-Heterogeneity segments cervix (1) and cervical tumor (2) on pelvic MRI."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-cc-tumor-heterogeneity", "Dataset098_cc_tumor_heterogeneity", "MRI",
    (("cervix", "cervix"), ("tumor", "cervical tumor")),
    asset_note="Cervix and cervical tumor on MRI. Weights use CC BY 4.0.",
    checkpoint_label="Cervical cancer MRI",
    channel_label="Pelvic MRI",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__, label="nnU-Net cervical cancer MRI",
    summary="Cervix and cervical tumor segmentation on pelvic MRI.",
    image={"modality": "MRI"},
    example="pelvis_mri.nii.gz", peak_memory_gb=1.54,
)
run = _model.run
load_model = _model.load_model
