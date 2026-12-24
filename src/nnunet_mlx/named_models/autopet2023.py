"""AutoPET II 2023 segments FDG-avid tumors on co-registered CT and PET."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import MultiChannelHubModel

_model = MultiChannelHubModel(
    "nnunet-autopet2023",
    "Dataset221_AutoPETII_2023",
    (("ct", "CT"), ("pet", "PET")),
    (("tumor", "FDG-avid tumor"),),
    asset_note=(
        "FDG-avid tumors on co-registered CT and PET using ResEnc-L. Weights use CC BY-NC "
        "4.0."
    ),
    checkpoint_label="AutoPET II 2023 FDG PET/CT",
    channel_labels={
        "ct": "CT (HU)",
        "pet": "FDG PET (SUV)",
    },
)
MODEL: ModelDeclaration = _model.declaration(
    __name__,
    label="nnU-Net AutoPET II 2023 PET/CT",
    summary="FDG-avid tumor segmentation on co-registered CT and SUV PET (ResEnc-L).",
    images={
        "ct": {"modality": "CT", "units": "HU"},
        "pet": {"modality": "PET", "tracer": "FDG", "units": "SUV"},
    },
    examples={"ct": "ct.nii.gz", "pet": "pet_suv.nii.gz"},
    peak_memory_gb=3.51,
)
run = _model.run
load_model = _model.load_model
