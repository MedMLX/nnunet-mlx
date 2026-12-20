"""BraTS 2024 PED segments pediatric brain tumor subregions on four-sequence MRI."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import MultiChannelHubModel

_model = MultiChannelHubModel(
    "nnunet-brats2024-ped",
    "Dataset088_BraTS2024_Task05_Pediatric",
    (("t1", "T1"), ("t1ce", "T1ce"), ("t2", "T2"), ("flair", "FLAIR")),
    (
        ("enhancing tumor", "enhancing tumor"),
        ("non-enhancing tumor", "non-enhancing tumor"),
        ("cystic component", "cystic component"),
        ("edema", "edema"),
    ),
    asset_note=(
        "Pediatric brain tumor enhancing, non-enhancing, cystic and edema regions on MRI. "
        "Weights use CC BY-NC 4.0."
    ),
    checkpoint_label="BraTS 2024 pediatric brain tumors MRI",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__,
    label="nnU-Net BraTS 2024 pediatric brain tumors",
    summary="Pediatric brain tumor enhancing, non-enhancing, cystic and edema subregions on MRI.",
    images={
        "t1": {"modality": "MRI", "sequence": "t1"},
        "t1ce": {"modality": "MRI", "sequence": "t1ce", "contrast": "enhanced"},
        "t2": {"modality": "MRI", "sequence": "t2"},
        "flair": {"modality": "MRI", "sequence": "flair"},
    },
    examples={"t1": "t1.nii.gz", "t1ce": "t1ce.nii.gz", "t2": "t2.nii.gz", "flair": "flair.nii.gz"},
    peak_memory_gb=2.96,
)
run = _model.run
load_model = _model.load_model
