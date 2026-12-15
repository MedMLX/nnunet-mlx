"""KiTS19 segments kidneys and renal tumors on contrast-enhanced CT."""

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-kits2019",
    "Dataset064_KiTS_labelsFixed",
    "CT",
    (
        ("Kidney", "kidney"),
        ("Tumor", "tumor"),
    ),
)
MODEL = _model.declaration(
    __name__,
    label="nnU-Net KiTS19 kidney and tumor CT",
    summary="Kidneys and renal tumors on contrast-enhanced abdominal CT.",
    image={"modality": "CT", "units": "HU"},
    example="abdomen_ct.nii.gz",
    peak_memory_gb=3.71,
)
run = _model.run
load_model = _model.load_model
