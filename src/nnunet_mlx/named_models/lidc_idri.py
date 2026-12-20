"""LIDC-IDRI segments lung nodules (1) on chest CT."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-lidc-idri", "Dataset237_LIDC", "CT",
    (("nodule", "lung nodule"),),
    ignore_label=2,
    asset_note="Lung nodules (>= 3 mm). Weights use CC BY 3.0.",
    channel_label="Chest CT (HU)",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__, label="nnU-Net LIDC-IDRI lung nodules",
    summary="3D lung nodule segmentation (>= 3 mm) on chest CT.",
    image={"modality": "CT", "units": "HU"},
    example="chest_ct.nii.gz", peak_memory_gb=3.69,
)
run = _model.run
load_model = _model.load_model
