"""ATLAS 2022 segments chronic ischemic stroke lesions on T1-weighted brain MRI."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-atlas2022-stroke",
    "Dataset207_Atlas22",
    "T1",
    (("lesion", "chronic stroke lesion"),),
)
MODEL: ModelDeclaration = _model.declaration(
    __name__,
    label="nnU-Net ATLAS 2022 stroke MRI",
    summary="Chronic ischemic stroke lesions on T1-weighted brain MRI.",
    image={"modality": "MRI", "sequence": "t1"},
    example="brain_t1.nii.gz",
    peak_memory_gb=3.03,
)
run = _model.run
load_model = _model.load_model
