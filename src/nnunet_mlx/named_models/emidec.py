"""EMIDEC segments LV cavity (1), myocardium (2), infarction (3) and no-reflow (4)."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-emidec", "Dataset102_emidec", "MRI",
    dataset_labels={
        "background": 0,
        "cavity": 1,
        "myocardium": [2, 3, 4],
        "myocardial infarction": 3,
        "noReflow": 4,
    },
    regions_class_order=(1, 2, 3, 4),
    declared_labels=(
        (1, "left ventricular cavity"),
        (2, "myocardium"),
        (3, "myocardial infarction"),
        (4, "no-reflow"),
    ),
    asset_note=(
        "Region-based cavity (1), myocardium (2), myocardial infarction (3) and no-reflow "
        "(4). Weights use CC BY-NC-SA 4.0."
    ),
    checkpoint_label="EMIDEC myocardial infarction LGE MRI",
    channel_label="Late gadolinium enhancement cardiac MRI",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__, label="nnU-Net EMIDEC cardiac LGE MRI",
    summary="Left ventricle, myocardium, myocardial infarction and no-reflow on LGE MRI.",
    image={"modality": "MRI", "contrast": "enhanced"},
    example="cardiac_lge.nii.gz", peak_memory_gb=2.06,
)
run = _model.run
load_model = _model.load_model
