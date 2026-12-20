"""SegTHOR segments esophagus, heart, trachea and aorta on thoracic CT."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-segthor",
    "Dataset055_SegTHOR",
    "CT",
    (
        ("esophagus", "esophagus"),
        ("heart", "heart"),
        ("trachea", "trachea"),
        ("aorta", "aorta"),
    ),
    asset_note=(
        "Esophagus, heart, trachea and aorta organs at risk on chest CT. Weights use CC "
        "BY-NC 4.0."
    ),
    channel_label="Chest CT (HU)",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__,
    label="nnU-Net SegTHOR thoracic OARs CT",
    summary="Esophagus, heart, trachea and aorta radiotherapy OARs on chest CT.",
    image={"modality": "CT", "units": "HU"},
    example="chest_ct.nii.gz",
    peak_memory_gb=3.0,
)
run = _model.run
load_model = _model.load_model
