"""CHAOS MRI segments liver, right kidney, left kidney and spleen on abdominal MRI."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-chaos-mri",
    "Dataset047_CHAOS_Task_3_5_Variant2_new",
    "MR",
    (
        ("liver", "liver"),
        ("right kidney", "right kidney"),
        ("left kidney", "left kidney"),
        ("spleen", "spleen"),
    ),
    asset_note="Liver, kidneys and spleen on abdominal MRI. Weights use CC BY-NC-SA 4.0.",
    checkpoint_label="CHAOS abdominal organs MRI",
    channel_label="Abdominal MRI",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__,
    label="nnU-Net CHAOS abdominal MRI",
    summary="Liver, left and right kidneys and spleen on abdominal MRI.",
    image={"modality": "MRI"},
    example="abdomen_mri.nii.gz",
    peak_memory_gb=2.13,
)
run = _model.run
load_model = _model.load_model
