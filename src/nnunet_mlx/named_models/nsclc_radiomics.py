"""NSCLC-Radiomics segments non-small cell lung cancer gross tumor volume on CT."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-nsclc-radiomics",
    "Dataset874_NSCLC_Radiomics",
    "CT",
    (("non-small cell lung cancer", "non-small cell lung cancer"),),
    asset_note=(
        "Non-small cell lung cancer tumor segmentation on chest CT. Weights use CC BY-NC "
        "4.0."
    ),
    channel_label="Chest CT (HU)",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__,
    label="nnU-Net NSCLC-Radiomics lung cancer CT",
    summary="Non-small cell lung cancer gross tumor volume on chest CT.",
    image={"modality": "CT", "units": "HU"},
    example="chest_ct.nii.gz",
    peak_memory_gb=3.72,
)
run = _model.run
load_model = _model.load_model
