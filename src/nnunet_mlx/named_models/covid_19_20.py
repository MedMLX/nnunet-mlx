"""COVID-19-20 segments pulmonary ground-glass and consolidation lesions on chest CT."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-covid-19-20",
    "Dataset054_Covid-19-20_v2",
    "CT",
    (("covid", "COVID-19 pulmonary abnormality"),),
    asset_note="COVID-19 pulmonary abnormalities on chest CT. Weights use CC BY 4.0.",
    checkpoint_label="COVID-19-20 pulmonary abnormalities CT",
    channel_label="Chest CT (HU)",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__,
    label="nnU-Net COVID-19-20 chest CT",
    summary="Pulmonary COVID-19 parenchymal abnormalities on chest CT.",
    image={"modality": "CT", "units": "HU"},
    example="chest_ct.nii.gz",
    peak_memory_gb=3.11,
)
run = _model.run
load_model = _model.load_model
