"""BraTS 2024 MEN-RT segments meningioma gross tumor volume (1) on T1ce MRI."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-brats2024-men-rt", "Dataset086_BraTS2024_Task03_Meningioma", "T1ce",
    (("gtv", "meningioma gross tumor volume"),),
)
MODEL: ModelDeclaration = _model.declaration(
    __name__, label="nnU-Net BraTS 2024 meningioma RT",
    summary="Meningioma radiotherapy gross tumor volume on contrast-enhanced T1 brain MRI.",
    image={"modality": "MRI", "sequence": "t1ce", "contrast": "enhanced"},
    example="brain_t1ce.nii.gz", peak_memory_gb=3.48,
)
run = _model.run
load_model = _model.load_model
