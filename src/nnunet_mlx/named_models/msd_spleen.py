"""MSD Spleen segments the spleen on portal venous abdominal CT."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-msd-spleen",
    "Dataset009_Spleen",
    "CT",
    (("spleen", "spleen"),),
    asset_note="Spleen segmentation on abdominal CT. Weights use CC BY-SA 4.0.",
    channel_label="Abdominal CT (HU)",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__,
    label="nnU-Net MSD Spleen CT",
    summary="Spleen segmentation on abdominal CT.",
    image={"modality": "CT", "units": "HU"},
    example="abdomen_ct.nii.gz",
    peak_memory_gb=4.51,
)
run = _model.run
load_model = _model.load_model
