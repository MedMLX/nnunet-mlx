"""LLD-MMRI segments focal liver lesions (1) on single-phase abdominal MRI."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-lld-mmri", "Dataset167_LLD_MMRI", "MRI",
    (("lesion", "liver lesion"),),
    asset_note="Focal liver lesion segmentation on single-phase MRI. Weights use CC BY-NC 4.0.",
    checkpoint_label="LLD-MMRI focal liver lesions",
    channel_label="Abdominal liver MRI",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__, label="nnU-Net LLD-MMRI liver lesions",
    summary="Focal liver lesion segmentation on single-phase abdominal MRI.",
    image={"modality": "MRI"},
    example="liver_mri.nii.gz", peak_memory_gb=4.35,
)
run = _model.run
load_model = _model.load_model
