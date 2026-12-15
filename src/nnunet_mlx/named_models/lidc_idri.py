"""LIDC-IDRI segments lung nodules (1) on chest CT."""

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-lidc-idri", "Dataset237_LIDC", "CT",
    (("nodule", "lung nodule"),),
    ignore_label=2,
)
MODEL = _model.declaration(
    __name__, label="nnU-Net LIDC-IDRI lung nodules",
    summary="3D lung nodule segmentation (>= 3 mm) on chest CT.",
    image={"modality": "CT", "units": "HU"},
    example="chest_ct.nii.gz", peak_memory_gb=3.69,
)
run = _model.run
load_model = _model.load_model
