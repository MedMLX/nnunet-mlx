"""ImageCAS segments coronary arteries (1) on coronary CT angiography."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-imagecas", "Dataset175_ImageCAS", "CTA",
    (("coronary artery", "coronary artery"),),
)
MODEL: ModelDeclaration = _model.declaration(
    __name__, label="nnU-Net ImageCAS coronary CTA",
    summary="Coronary arterial tree segmentation on coronary CT angiography.",
    image={"modality": "CT", "units": "HU", "phase": "arterial", "contrast": "enhanced"},
    example="coronary_cta.nii.gz", peak_memory_gb=3.95,
)
run = _model.run
load_model = _model.load_model
