"""Soft-tissue sarcoma segments peritumoral edema (1) and tumor mass (2) on MRI."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-soft-tissue-sarcoma", "Dataset115_soft-tissue-sarcoma-mr", "MR",
    (("edema", "peritumoral edema"), ("mass", "soft-tissue sarcoma mass")),
)
MODEL: ModelDeclaration = _model.declaration(
    __name__, label="nnU-Net soft-tissue sarcoma MRI",
    summary="Extremity soft-tissue sarcoma mass and peritumoral edema on MRI.",
    image={"modality": "MRI"},
    example="extremity_mri.nii.gz", peak_memory_gb=1.39,
)
run = _model.run
load_model = _model.load_model
