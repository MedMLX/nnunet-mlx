"""KiTS23 segments kidney (1), tumor (2) and cyst (3) on contrast-enhanced CT."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-kits2023", "Dataset220_KiTS2023", "CT",
    dataset_labels={"background": 0, "kidney": [1, 2, 3], "masses": [2, 3], "tumor": 2},
    regions_class_order=(1, 3, 2),
    declared_labels=((1, "kidney"), (2, "kidney tumor"), (3, "kidney cyst")),
    asset_note=(
        "Region-based model separating kidney (1), tumor (2) and cyst (3). Weights use CC "
        "BY-NC-SA 4.0."
    ),
    checkpoint_label="KiTS23 kidney, tumor and cyst",
    channel_label="Contrast-enhanced abdominal CT (HU)",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__, label="nnU-Net KiTS23",
    summary="Kidneys, renal tumors and renal cysts on contrast-enhanced abdominal CT.",
    image={"modality": "CT", "units": "HU", "contrast": "enhanced"},
    example="kidney_ct.nii.gz", peak_memory_gb=4.05,
)
run = _model.run
load_model = _model.load_model
