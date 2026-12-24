"""VerSe 2020 segments 28 vertebrae, sacrum, coccyx and T13 on spine CT."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-verse2020",
    "Dataset079_VerSe2020",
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
        ("sacrum", "sacrum"),
        ("coccyx", "coccyx"),
        ("T13", "vertebra T13"),
    ),
    asset_note="28 vertebrae, sacrum, coccyx and T13 on spine CT. Weights use CC BY-NC-SA 4.0.",
    channel_label="Spine CT (HU)",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__,
    label="nnU-Net VerSe 2020 vertebrae CT",
    summary="28 vertebrae (C1-L6, T13), sacrum and coccyx on spine CT.",
    image={"modality": "CT", "units": "HU"},
    example="spine_ct.nii.gz",
    peak_memory_gb=4.84,
)
run = _model.run
load_model = _model.load_model
