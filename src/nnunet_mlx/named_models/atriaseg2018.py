"""AtriaSeg 2018 segments the left atrial cavity and wall on LGE cardiac MRI."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-atriaseg2018",
    "Dataset068_AtriaSeg2018",
    "MRI",
    (
        ("LA endo", "left atrium cavity"),
        ("LA wall", "left atrium wall"),
    ),
    asset_note="Left atrial endocardium and wall on cardiac LGE MRI. Weights use CC BY-NC 4.0.",
    channel_label="Cardiac LGE MRI",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__,
    label="nnU-Net AtriaSeg 2018 left atrium MRI",
    summary="Left atrial cavity and wall on late gadolinium enhancement MRI.",
    image={"modality": "MRI"},
    example="cardiac_lge.nii.gz",
    peak_memory_gb=3.17,
)
run = _model.run
load_model = _model.load_model
