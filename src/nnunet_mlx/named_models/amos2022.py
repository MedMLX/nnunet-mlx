"""AMOS 2022 segments 15 abdominal organs on CT or MRI."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-amos2022",
    "Dataset223_AMOS2022postChallenge",
    "nonCT",
    (
        ("spleen", "spleen"),
        ("right kidney", "right kidney"),
        ("left kidney", "left kidney"),
        ("gall bladder", "gallbladder"),
        ("esophagus", "esophagus"),
        ("liver", "liver"),
        ("stomach", "stomach"),
        ("aorta", "aorta"),
        ("inferior vena cava", "inferior vena cava"),
        ("pancreas", "pancreas"),
        ("right adrenal gland", "right adrenal gland"),
        ("left adrenal gland", "left adrenal gland"),
        ("duodenum", "duodenum"),
        ("bladder", "bladder"),
        ("prostate/uterus", "prostate/uterus"),
    ),
    asset_note=(
        "15 abdominal organs on CT or MRI (SimpleITKIOWithReorient). Weights use CC BY 4.0."
    ),
    checkpoint_label="AMOS 2022 abdominal organs CT/MRI",
    channel_label="Abdominal CT (HU) or MRI",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__,
    label="nnU-Net AMOS 2022 abdominal CT/MRI",
    summary="15 abdominal organs on CT or MRI.",
    image={"modality": "CT", "units": "HU"},
    extra_images=({"modality": "MRI"},),
    example="abdomen.nii.gz",
    peak_memory_gb=4.21,
)
run = _model.run
load_model = _model.load_model
