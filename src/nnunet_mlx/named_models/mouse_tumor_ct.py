"""MouseTumorCT segments preclinical mouse tumors on micro-CT."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-mouse-tumor-ct",
    "Dataset081_MouseTumorCT",
    "CT",
    (("tumor", "mouse tumor"),),
    asset_note="Preclinical mouse tumor segmentation on micro-CT. Weights use CC BY 4.0.",
    checkpoint_label="MouseTumorCT preclinical micro-CT",
    channel_label="Preclinical micro-CT (HU)",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__,
    label="nnU-Net MouseTumorCT micro-CT",
    summary="Preclinical mouse tumor segmentation on micro-CT.",
    image={"modality": "CT", "units": "HU"},
    example="mouse_microct.nii.gz",
    peak_memory_gb=1.89,
)
run = _model.run
load_model = _model.load_model
