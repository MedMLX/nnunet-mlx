"""CURVAS segments pancreas, kidneys and liver on abdominal CT."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-curvas",
    "Dataset100_CURVAS",
    "CT",
    (
        ("pancreas", "pancreas"),
        ("kidney", "kidney"),
        ("liver", "liver"),
    ),
    asset_note="Pancreas, kidneys and liver on abdominal CT. Weights use CC BY-NC 4.0.",
    checkpoint_label="CURVAS pancreas, kidneys and liver CT",
    channel_label="Abdominal CT (HU)",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__,
    label="nnU-Net CURVAS abdominal CT",
    summary="Pancreas, kidneys and liver on abdominal CT.",
    image={"modality": "CT", "units": "HU"},
    example="abdomen_ct.nii.gz",
    peak_memory_gb=4.01,
)
run = _model.run
load_model = _model.load_model
