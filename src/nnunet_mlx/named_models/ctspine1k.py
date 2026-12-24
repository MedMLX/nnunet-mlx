"""CTSpine1K segments 25 individual cervical, thoracic and lumbar vertebrae on CT."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-ctspine1k",
    "Dataset210_CTSpine1k",
    "CT",
    (
        ("C1", "vertebra C1"),
        ("C2", "vertebra C2"),
        ("C3", "vertebra C3"),
        ("C4", "vertebra C4"),
        ("C5", "vertebra C5"),
        ("C6", "vertebra C6"),
        ("C7", "vertebra C7"),
        ("T1", "vertebra T1"),
        ("T2", "vertebra T2"),
        ("T3", "vertebra T3"),
        ("T4", "vertebra T4"),
        ("T5", "vertebra T5"),
        ("T6", "vertebra T6"),
        ("T7", "vertebra T7"),
        ("T8", "vertebra T8"),
        ("T9", "vertebra T9"),
        ("T10", "vertebra T10"),
        ("T11", "vertebra T11"),
        ("T12", "vertebra T12"),
        ("L1", "vertebra L1"),
        ("L2", "vertebra L2"),
        ("L3", "vertebra L3"),
        ("L4", "vertebra L4"),
        ("L5", "vertebra L5"),
        ("L6", "vertebra L6"),
    ),
    asset_note=(
        "25 individual cervical, thoracic and lumbar vertebrae on CT. Weights use CC "
        "BY-NC-SA 4.0."
    ),
    channel_label="Spine or trunk CT (HU)",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__,
    label="nnU-Net CTSpine1K vertebrae CT",
    summary="25 individual vertebrae (C1-L6) on spine or trunk CT.",
    image={"modality": "CT", "units": "HU"},
    example="spine_ct.nii.gz",
    peak_memory_gb=4.45,
)
run = _model.run
load_model = _model.load_model
