"""MSD Spleen segments the spleen on portal venous abdominal CT."""

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-msd-spleen",
    "Dataset009_Spleen",
    "CT",
    (("spleen", "spleen"),),
)
MODEL = _model.declaration(
    __name__,
    label="nnU-Net MSD Spleen CT",
    summary="Spleen segmentation on abdominal CT.",
    image={"modality": "CT", "units": "HU"},
    example="abdomen_ct.nii.gz",
    peak_memory_gb=4.51,
)
run = _model.run
load_model = _model.load_model
