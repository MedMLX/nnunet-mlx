"""PARSE22 segments pulmonary arteries (1) on CT pulmonary angiography."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-parse2022", "Dataset110_Parse22", "CT",
    (("pulmonary artery", "pulmonary artery"),),
    asset_note="Pulmonary arterial tree. Weights use CC BY-NC 4.0.",
    checkpoint_label="PARSE22 pulmonary arteries",
    channel_label="CT pulmonary angiography (HU)",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__, label="nnU-Net PARSE22",
    summary="Pulmonary arterial tree segmentation on CT pulmonary angiography.",
    image={"modality": "CT", "units": "HU", "phase": "arterial", "contrast": "enhanced"},
    example="ctpa.nii.gz", peak_memory_gb=2.24,
)
run = _model.run
load_model = _model.load_model
