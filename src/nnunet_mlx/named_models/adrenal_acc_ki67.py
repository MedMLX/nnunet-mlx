"""Adrenal-ACC-Ki67-Seg segments adrenocortical carcinoma (1) on abdominal CT."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-adrenal-acc-ki67", "Dataset138_Adrenal-ACC-Ki67-Seg", "CT",
    (("lesion", "adrenocortical carcinoma"),),
    asset_note="Adrenocortical carcinoma on CT. Weights use CC BY 4.0.",
    checkpoint_label="Adrenal ACC-Ki67 carcinoma CT",
    channel_label="Abdominal CT (HU)",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__, label="nnU-Net Adrenal ACC-Ki67",
    summary="Adrenocortical carcinoma segmentation on abdominal CT.",
    image={"modality": "CT", "units": "HU"},
    example="adrenal_ct.nii.gz", peak_memory_gb=3.66,
)
run = _model.run
load_model = _model.load_model
