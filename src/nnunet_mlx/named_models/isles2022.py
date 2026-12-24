"""ISLES 2022 segments acute ischemic stroke lesions (1) on co-registered ADC and DWI."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import MultiChannelHubModel

_model = MultiChannelHubModel(
    "nnunet-isles2022", "Dataset059_ISLES2022",
    (("adc", "ADC"), ("dwi", "DWI")),
    (("lesion", "ischemic stroke lesion"),),
    asset_note="Co-registered ADC and DWI brain MRI. Weights use CC BY 4.0.",
    checkpoint_label="ISLES 2022 ischemic stroke MRI",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__, label="nnU-Net ISLES 2022 stroke MRI",
    summary="Ischemic stroke lesion segmentation on co-registered ADC and DWI brain MRI.",
    images={
        "adc": {"modality": "MRI", "sequence": "adc"},
        "dwi": {"modality": "MRI", "sequence": "diffusion"},
    },
    examples={"adc": "adc.nii.gz", "dwi": "dwi.nii.gz"},
    peak_memory_gb=2.39,
)
run = _model.run
load_model = _model.load_model
