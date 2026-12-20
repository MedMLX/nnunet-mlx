"""MRBrainS18 segments 10 brain tissue and pathology classes on three-sequence MRI."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import MultiChannelHubModel

_model = MultiChannelHubModel(
    "nnunet-mrbrains2018",
    "Dataset105_mrbrains18",
    (("flair", "FLAIR"), ("ir", "reg_IR"), ("t1", "reg_T1")),
    (
        ("cortical_gray_matter", "cortical gray matter"),
        ("basal_ganglia", "basal ganglia"),
        ("white_matter", "white matter"),
        ("white_matter_lesions", "white matter lesions"),
        ("cerebrospinal_fluid", "cerebrospinal fluid"),
        ("ventricles", "ventricles"),
        ("cerebellum", "cerebellum"),
        ("brain_stem", "brain stem"),
        ("infarction", "infarction"),
        ("other", "other"),
    ),
    asset_note=(
        "10 brain tissue, white matter lesion and infarction classes on MRI. Weights use CC "
        "BY-NC 4.0."
    ),
    channel_labels={
        "ir": "IR",
        "t1": "T1",
    },
)
MODEL: ModelDeclaration = _model.declaration(
    __name__,
    label="nnU-Net MRBrainS18 brain tissue MRI",
    summary="10 brain tissue, CSF, white matter lesion and infarction classes on MRI.",
    images={
        "flair": {"modality": "MRI", "sequence": "flair"},
        "ir": {"modality": "MRI"},
        "t1": {"modality": "MRI", "sequence": "t1"},
    },
    examples={"flair": "flair.nii.gz", "ir": "ir.nii.gz", "t1": "t1.nii.gz"},
    peak_memory_gb=3.91,
)
run = _model.run
load_model = _model.load_model
