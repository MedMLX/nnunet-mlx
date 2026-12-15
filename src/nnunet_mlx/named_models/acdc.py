"""ACDC segments right ventricle, myocardium and left ventricle on cine cardiac MRI."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-acdc",
    "Dataset027_ACDC",
    "MRI",
    (
        ("RV", "right ventricle"),
        ("MLV", "left ventricle myocardium"),
        ("LVC", "left ventricle cavity"),
    ),
)
MODEL: ModelDeclaration = _model.declaration(
    __name__,
    label="nnU-Net ACDC cardiac MRI",
    summary="Right ventricle, left ventricle myocardium and cavity on short-axis cine MRI.",
    image={"modality": "MRI"},
    example="cardiac_cine.nii.gz",
    peak_memory_gb=1.71,
)
run = _model.run
load_model = _model.load_model
