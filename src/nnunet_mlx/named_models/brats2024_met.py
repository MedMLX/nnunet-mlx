"""BraTS 2024 MET segments brain metastasis subregions on four-sequence brain MRI."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import MultiChannelHubModel

_model = MultiChannelHubModel(
    "nnunet-brats2024-met", "Dataset087_BraTS2024_Task04_BrainMetastases",
    (("t1", "T1"), ("t1ce", "T1ce"), ("t2", "T2"), ("flair", "FLAIR")),
    (
        ("necrosis/non-enhancing TC", "non-enhancing tumor core"),
        ("edema", "peritumoral edema"),
        ("enhancing tumor", "enhancing tumor"),
    ),
    asset_note=(
        "Brain metastasis subregions on four co-registered MRI sequences. Weights use CC "
        "BY-NC 4.0 (research/educational only; cite UCSF-BMSR)."
    ),
    checkpoint_label="BraTS 2024 brain metastases MRI",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__, label="nnU-Net BraTS 2024 brain metastases",
    summary="Brain metastasis necrosis, edema and enhancing tumor on four-sequence brain MRI.",
    images={
        "t1": {"modality": "MRI", "sequence": "t1"},
        "t1ce": {"modality": "MRI", "sequence": "t1ce", "contrast": "enhanced"},
        "t2": {"modality": "MRI", "sequence": "t2"},
        "flair": {"modality": "MRI", "sequence": "flair"},
    },
    examples={
        "t1": "t1.nii.gz", "t1ce": "t1ce.nii.gz", "t2": "t2.nii.gz", "flair": "flair.nii.gz",
    },
    peak_memory_gb=1.96,
)
run = _model.run
load_model = _model.load_model
