"""BraTS 2024 GoAT segments brain tumor subregions across tumor types on MRI."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import MultiChannelHubModel

_model = MultiChannelHubModel(
    "nnunet-brats2024-goat",
    "Dataset089_BraTS2024_Task06_Generalizability",
    (("t1", "T1"), ("t1ce", "T1ce"), ("t2", "T2"), ("flair", "FLAIR")),
    (
        ("necrosis", "necrosis"),
        ("edema", "edema"),
        ("enhancing tumor", "enhancing tumor"),
    ),
    asset_note=(
        "Generalizable brain tumor subregions on four-sequence MRI. Weights use CC BY-NC "
        "4.0."
    ),
    checkpoint_label="BraTS 2024 GoAT brain tumors MRI",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__,
    label="nnU-Net BraTS 2024 GoAT brain tumors",
    summary="Generalizable brain tumor necrosis, edema and enhancing core on four-sequence MRI.",
    images={
        "t1": {"modality": "MRI", "sequence": "t1"},
        "t1ce": {"modality": "MRI", "sequence": "t1ce", "contrast": "enhanced"},
        "t2": {"modality": "MRI", "sequence": "t2"},
        "flair": {"modality": "MRI", "sequence": "flair"},
    },
    examples={"t1": "t1.nii.gz", "t1ce": "t1ce.nii.gz", "t2": "t2.nii.gz", "flair": "flair.nii.gz"},
    peak_memory_gb=3.21,
)
run = _model.run
load_model = _model.load_model
