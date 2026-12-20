"""BTCV segments 13 abdominal organs and major vessels on portal venous CT."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-btcv",
    "Dataset017_AbdominalOrganSegmentation",
    "CT",
    (
        ("spleen", "spleen"),
        ("right kidney", "right kidney"),
        ("left kidney", "left kidney"),
        ("gallbladder", "gallbladder"),
        ("esophagus", "esophagus"),
        ("liver", "liver"),
        ("stomach", "stomach"),
        ("aorta", "aorta"),
        ("inferior vena cava", "inferior vena cava"),
        ("portal and splenic vein", "portal and splenic vein"),
        ("pancreas", "pancreas"),
        ("right adrenal gland", "right adrenal gland"),
        ("left adrenal gland", "left adrenal gland"),
    ),
    asset_note="13 abdominal organs and vessels on CT. Weights use CC BY-NC 4.0.",
    checkpoint_label="BTCV abdominal organs CT",
    channel_label="Abdominal CT (HU)",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__,
    label="nnU-Net BTCV abdominal CT",
    summary="13 abdominal organs and major vessels on abdominal CT.",
    image={"modality": "CT", "units": "HU"},
    example="abdomen_ct.nii.gz",
    peak_memory_gb=3.15,
)
run = _model.run
load_model = _model.load_model
