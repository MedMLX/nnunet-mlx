"""FedBCa segments bladder tumors (1) on pelvic MRI."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-fedbca", "Dataset277_BladderCancerMRI_semantic", "MRI",
    (("tumor", "bladder tumor"),),
    asset_note="Bladder tumor segmentation on MRI. Weights use CC BY 4.0.",
    channel_label="Pelvic MRI",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__, label="nnU-Net FedBCa bladder tumor MRI",
    summary="Bladder tumor segmentation on pelvic MRI.",
    image={"modality": "MRI"},
    example="bladder_mri.nii.gz", peak_memory_gb=3.49,
)
run = _model.run
load_model = _model.load_model
