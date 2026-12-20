"""MSD BrainTumour segments edema, non-enhancing and enhancing tumor on brain MRI."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import MultiChannelHubModel

_model = MultiChannelHubModel(
    "nnunet-msd-braintumour",
    "Dataset001_BrainTumour",
    (("flair", "FLAIR"), ("t1", "T1w"), ("t1ce", "t1gd"), ("t2", "T2w")),
    (
        ("edema", "edema"),
        ("non-enhancing tumor", "non-enhancing tumor"),
        ("enhancing tumour", "enhancing tumor"),
    ),
    asset_note=(
        "Edema, non-enhancing and enhancing brain tumor on four-sequence MRI. Weights use "
        "CC BY-SA 4.0."
    ),
    channel_labels={
        "t1": "T1",
        "t1ce": "T1ce",
        "t2": "T2",
    },
)
MODEL: ModelDeclaration = _model.declaration(
    __name__,
    label="nnU-Net MSD BrainTumour MRI",
    summary="Brain tumor edema, non-enhancing and enhancing tumor on four-sequence MRI.",
    images={
        "flair": {"modality": "MRI", "sequence": "flair"},
        "t1": {"modality": "MRI", "sequence": "t1"},
        "t1ce": {"modality": "MRI", "sequence": "t1ce", "contrast": "enhanced"},
        "t2": {"modality": "MRI", "sequence": "t2"},
    },
    examples={"flair": "flair.nii.gz", "t1": "t1.nii.gz", "t1ce": "t1ce.nii.gz", "t2": "t2.nii.gz"},
    peak_memory_gb=2.56,
)
run = _model.run
load_model = _model.load_model
