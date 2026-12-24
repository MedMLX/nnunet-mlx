"""UPENN-GBM segments glioblastoma subregions on four-sequence unstripped MRI."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import MultiChannelHubModel

_model = MultiChannelHubModel(
    "nnunet-upenn-gbm",
    "Dataset122_UPENN-GBM_unstripped",
    (("flair", "FLAIR"), ("t1", "T1"), ("t1ce", "T1GD"), ("t2", "T2")),
    (
        ("necrotic_tumor", "necrotic tumor"),
        ("edema", "edema"),
        ("enhancing_tumor", "enhancing tumor"),
    ),
    asset_note=(
        "Glioblastoma necrotic, edema and enhancing subregions on unstripped MRI. Weights "
        "use CC BY 4.0."
    ),
)
MODEL: ModelDeclaration = _model.declaration(
    __name__,
    label="nnU-Net UPENN-GBM glioblastoma MRI",
    summary="Glioblastoma necrotic, edema and enhancing tumor subregions on four-sequence MRI.",
    images={
        "flair": {"modality": "MRI", "sequence": "flair"},
        "t1": {"modality": "MRI", "sequence": "t1"},
        "t1ce": {"modality": "MRI", "sequence": "t1ce", "contrast": "enhanced"},
        "t2": {"modality": "MRI", "sequence": "t2"},
    },
    examples={"flair": "flair.nii.gz", "t1": "t1.nii.gz", "t1ce": "t1ce.nii.gz", "t2": "t2.nii.gz"},
    peak_memory_gb=1.71,
)
run = _model.run
load_model = _model.load_model
