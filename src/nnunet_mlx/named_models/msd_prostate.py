"""MSD Prostate segments peripheral (1) and transition (2) zones on T2 and ADC MRI."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import MultiChannelHubModel

_model = MultiChannelHubModel(
    "nnunet-msd-prostate", "Dataset005_Prostate",
    (("t2", "T2"), ("adc", "ADC")),
    (("PZ", "prostate peripheral zone"), ("TZ", "prostate transition zone")),
    asset_note=(
        "Peripheral and transition zones on co-registered T2 and ADC MRI. Weights use CC "
        "BY-SA 4.0."
    ),
    checkpoint_label="MSD Prostate zones T2+ADC MRI",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__, label="nnU-Net MSD Prostate",
    summary="Prostate peripheral and transition zones on co-registered T2 and ADC MRI.",
    images={
        "t2": {"modality": "MRI", "sequence": "t2"},
        "adc": {"modality": "MRI", "sequence": "adc"},
    },
    examples={"t2": "t2.nii.gz", "adc": "adc.nii.gz"},
    peak_memory_gb=3.05,
)
run = _model.run
load_model = _model.load_model
