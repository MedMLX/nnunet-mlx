"""TriALS 2025 Task 3 segments liver lesions (1) and liver (2) across CT phases."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-trials2025-task3", "Dataset372_TriALS_Task3_all_phases", "CT",
    (("lesion", "liver lesion"), ("liver", "liver")),
)
MODEL: ModelDeclaration = _model.declaration(
    __name__, label="nnU-Net TriALS 2025 liver lesions CT",
    summary="Liver and liver lesion segmentation across noncontrast and contrast CT phases.",
    image={"modality": "CT", "units": "HU"},
    example="liver_ct.nii.gz", peak_memory_gb=3.07,
)
run = _model.run
load_model = _model.load_model
