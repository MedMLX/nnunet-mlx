"""KiTS21 segments kidneys, renal tumors and cysts on contrast-enhanced CT."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-kits2021",
    "Dataset135_KiTS2021",
    "CT",
    (
        ("kidney", "kidney"),
        ("tumor", "kidney tumor"),
        ("cyst", "kidney cyst"),
    ),
    asset_note="Kidneys, renal tumors and cysts on abdominal CT. Weights use CC BY-NC-SA 4.0.",
    checkpoint_label="KiTS21 kidney, tumor and cyst CT",
    channel_label="Contrast abdominal CT (HU)",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__,
    label="nnU-Net KiTS21 renal CT",
    summary="Kidneys, renal tumors and cysts on contrast-enhanced abdominal CT.",
    image={"modality": "CT", "units": "HU"},
    example="abdomen_ct.nii.gz",
    peak_memory_gb=3.74,
)
run = _model.run
load_model = _model.load_model
