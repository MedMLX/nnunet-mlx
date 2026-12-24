"""CirrMRI600+ segments the liver (1), including cirrhotic livers, on T1 or T2 MRI."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-cirrmri600", "Dataset197_LiverCirrMRI", "MRI T1 or T2",
    (("liver", "liver"),),
    asset_note="Liver segmentation including cirrhosis on T1 or T2 MRI. Weights use CC BY 4.0.",
    checkpoint_label="CirrMRI600+ cirrhotic liver MRI",
    channel_label="T1 or T2 abdominal MRI",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__, label="nnU-Net CirrMRI600+ liver MRI",
    summary="Liver segmentation including cirrhotic livers on T1- or T2-weighted abdominal MRI.",
    image={"modality": "MRI", "sequence": "t1"},
    extra_images=({"modality": "MRI", "sequence": "t2"},),
    example="liver_mri.nii.gz", peak_memory_gb=3.69,
)
run = _model.run
load_model = _model.load_model
