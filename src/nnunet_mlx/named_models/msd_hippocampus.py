"""MSD Hippocampus segments anterior (1) and posterior (2) hippocampus on brain MRI."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-msd-hippocampus", "Dataset004_Hippocampus", "MRI",
    (("Anterior", "anterior hippocampus"), ("Posterior", "posterior hippocampus")),
    asset_note="Anterior and posterior hippocampus on brain MRI. Weights use CC BY-SA 4.0.",
    checkpoint_label="MSD Hippocampus MRI",
    channel_label="Brain MRI",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__, label="nnU-Net MSD Hippocampus",
    summary="Anterior and posterior hippocampus segmentation on brain MRI.",
    image={"modality": "MRI"},
    example="hippocampus_mri.nii.gz", peak_memory_gb=0.82,
)
run = _model.run
load_model = _model.load_model
