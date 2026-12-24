"""NIH Pancreas-CT segments the pancreas on contrast-enhanced abdominal CT."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-nih-pancreas-ct",
    "Dataset062_NIHPancreas",
    "CT",
    (("pancreas", "pancreas"),),
    asset_note="Pancreas segmentation on abdominal CT. Weights use CC BY 3.0.",
    channel_label="Abdominal CT (HU)",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__,
    label="nnU-Net NIH Pancreas CT",
    summary="Pancreas segmentation on abdominal CT.",
    image={"modality": "CT", "units": "HU"},
    example="abdomen_ct.nii.gz",
    peak_memory_gb=4.02,
)
run = _model.run
load_model = _model.load_model
