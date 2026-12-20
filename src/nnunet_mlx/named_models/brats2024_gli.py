"""BraTS 2024 GLI segments post-treatment glioma subregions and resection cavity."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import MultiChannelHubModel

_model = MultiChannelHubModel(
    "nnunet-brats2024-gli", "Dataset226_BraTS2024-BraTS-GLI",
    (("t1", "T1"), ("t1ce", "T1C"), ("t2", "T2W"), ("flair", "T2F")),
    (
        ("NETC", "non-enhancing tumor core"),
        ("SNFH", "surrounding non-enhancing FLAIR hyperintensity"),
        ("ET", "enhancing tumor"),
        ("RC", "resection cavity"),
    ),
    asset_note=(
        "Post-treatment glioma NETC, SNFH, ET and resection cavity on four co-registered "
        "MRI sequences. Weights use CC BY-NC 4.0."
    ),
    checkpoint_label="BraTS 2024 post-treatment glioma MRI",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__, label="nnU-Net BraTS 2024 post-treatment glioma",
    summary="Post-treatment glioma subregions and resection cavity on four-sequence brain MRI.",
    images={
        "t1": {"modality": "MRI", "sequence": "t1"},
        "t1ce": {"modality": "MRI", "sequence": "t1ce", "contrast": "enhanced"},
        "t2": {"modality": "MRI", "sequence": "t2"},
        "flair": {"modality": "MRI", "sequence": "flair"},
    },
    examples={
        "t1": "t1.nii.gz", "t1ce": "t1ce.nii.gz", "t2": "t2.nii.gz", "flair": "flair.nii.gz",
    },
    peak_memory_gb=2.76,
)
run = _model.run
load_model = _model.load_model
