"""Brain-Mets-Lung-MRI segments whole tumor (1) and tumor core (2) on T1ce and FLAIR."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import MultiChannelHubModel

_model = MultiChannelHubModel(
    "nnunet-brain-mets-lung-mri", "Dataset326_Brain-Mets-Lung-MRI-Path-Segs",
    (("t1ce", "T1CE"), ("flair", "FLAIR")),
    (("whole tumor", "whole tumor"), ("tumor core", "tumor core")),
    asset_note=(
        "Brain metastasis whole tumor and core on co-registered T1ce and FLAIR MRI. Weights "
        "use CC BY 4.0."
    ),
    checkpoint_label="Brain metastases lung MRI",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__, label="nnU-Net brain metastases MRI",
    summary="Brain metastasis whole tumor and tumor core on co-registered T1ce and FLAIR MRI.",
    images={
        "t1ce": {"modality": "MRI", "sequence": "t1ce", "contrast": "enhanced"},
        "flair": {"modality": "MRI", "sequence": "flair"},
    },
    examples={"t1ce": "t1ce.nii.gz", "flair": "flair.nii.gz"},
    peak_memory_gb=3.55,
)
run = _model.run
load_model = _model.load_model
