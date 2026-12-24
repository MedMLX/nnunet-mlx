"""FLARE 2022 segments 13 abdominal organs on CT."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-flare2022",
    "Dataset650_FLARE2022",
    "CT",
    (
        ("liver", "liver"),
        ("right kidney", "right kidney"),
        ("spleen", "spleen"),
        ("pancreas", "pancreas"),
        ("aorta", "aorta"),
        ("inferior vena cava", "inferior vena cava"),
        ("right adrenal gland", "right adrenal gland"),
        ("left adrenal gland", "left adrenal gland"),
        ("gallbladder", "gallbladder"),
        ("esophagus", "esophagus"),
        ("stomach", "stomach"),
        ("duodenum", "duodenum"),
        ("left kidney", "left kidney"),
    ),
    asset_note="13 abdominal organs on CT. Weights use CC BY-NC-SA 4.0.",
    checkpoint_label="FLARE 2022 abdominal organs CT",
    channel_label="Abdominal CT (HU)",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__,
    label="nnU-Net FLARE 2022 abdominal CT",
    summary="13 abdominal organs and major vessels on abdominal CT.",
    image={"modality": "CT", "units": "HU"},
    example="abdomen_ct.nii.gz",
    peak_memory_gb=4.2,
)
run = _model.run
load_model = _model.load_model
