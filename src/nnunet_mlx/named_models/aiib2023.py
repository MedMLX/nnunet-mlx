"""AIIB23 segments pulmonary airways in fibrotic lung disease on chest CT."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-aiib2023",
    "Dataset168_AIIB23",
    "CT",
    (("airway", "airway"),),
    asset_note=(
        "Pulmonary airway tree in fibrotic lung disease on chest CT. Weights use CC "
        "BY-NC-ND 4.0."
    ),
    channel_label="Chest CT (HU)",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__,
    label="nnU-Net AIIB23 fibrotic airways CT",
    summary="Pulmonary airway tree in fibrotic lung disease on chest CT.",
    image={"modality": "CT", "units": "HU"},
    example="chest_ct.nii.gz",
    peak_memory_gb=3.67,
)
run = _model.run
load_model = _model.load_model
