"""WORD segments 16 abdominal and pelvic organs on CT."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-word",
    "Dataset654_word",
    "CT",
    (
        ("liver", "liver"),
        ("spleen", "spleen"),
        ("left_kidney", "left kidney"),
        ("right_kidney", "right kidney"),
        ("stomach", "stomach"),
        ("gallbladder", "gallbladder"),
        ("esophagus", "esophagus"),
        ("pancreas", "pancreas"),
        ("duodenum", "duodenum"),
        ("colon", "colon"),
        ("intestine", "intestine"),
        ("adrenal", "adrenal"),
        ("rectum", "rectum"),
        ("bladder", "bladder"),
        ("Head_of_femur_L", "left femoral head"),
        ("Head_of_femur_R", "right femoral head"),
    ),
    asset_note="16 abdominal and pelvic organs on CT. Weights use CC BY-NC 4.0.",
    checkpoint_label="WORD abdominal organs CT",
    channel_label="Abdominal CT (HU)",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__,
    label="nnU-Net WORD abdominal CT",
    summary="16 abdominal and pelvic organs including rectum and femoral heads on CT.",
    image={"modality": "CT", "units": "HU"},
    example="abdomen_ct.nii.gz",
    peak_memory_gb=4.07,
)
run = _model.run
load_model = _model.load_model
