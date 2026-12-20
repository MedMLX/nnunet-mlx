"""MSD Colon segments primary colon cancer (1) on abdominal CT."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-msd-colon", "Dataset010_Colon", "CT",
    (("colon cancer primaries", "primary colon cancer"),),
    asset_note="Primary colon cancer segmentation. Weights use CC BY-SA 4.0.",
    checkpoint_label="MSD Colon primary tumor",
    channel_label="Abdominal CT (HU)",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__, label="nnU-Net MSD Colon",
    summary="Primary colon cancer segmentation on abdominal CT.",
    image={"modality": "CT", "units": "HU"},
    example="abdomen_ct.nii.gz", peak_memory_gb=4.31,
)
run = _model.run
load_model = _model.load_model
