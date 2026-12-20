"""CARE 2025 WHS segments seven whole-heart structures on cardiac CT or MRI."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-care2025-whs",
    "Dataset173_CARE2025_WHS",
    "CT/MR",
    (
        ("Left Ventricular Blood Cavity (LV)", "left ventricle cavity"),
        ("Right Ventricular Blood Cavity (RV)", "right ventricle cavity"),
        ("Left Atrial Blood Cavity (LA)", "left atrium cavity"),
        ("Right Atrial Blood Cavity (RA)", "right atrium cavity"),
        ("Myocardium of the Left Ventricle (Myo)", "left ventricle myocardium"),
        ("Ascending Aorta (AO)", "ascending aorta"),
        ("Pulmonary Artery (PA)", "pulmonary artery"),
    ),
    asset_note=(
        "Seven whole-heart structures (LV, RV, LA, RA, myocardium, aorta, PA) on CT or MRI. "
        "Weights use CC BY-NC-ND 4.0."
    ),
    channel_label="Cardiac CT (HU) or MRI",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__,
    label="nnU-Net CARE 2025 whole-heart CT/MRI",
    summary="Seven whole-heart chambers, myocardium, aorta and pulmonary artery on CT or MRI.",
    image={"modality": "CT", "units": "HU"},
    extra_images=({"modality": "MRI"},),
    example="cardiac.nii.gz",
    peak_memory_gb=2.96,
)
run = _model.run
load_model = _model.load_model
