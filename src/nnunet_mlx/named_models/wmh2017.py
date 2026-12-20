"""WMH 2017 segments white matter hyperintensities (1) and other pathologies (2)."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import MultiChannelHubModel

_model = MultiChannelHubModel(
    "nnunet-wmh2017", "Dataset080_WMHSegChallenge",
    (("t1", "T1"), ("flair", "FLAIR")),
    (
        ("white matter hyperintensities", "white matter hyperintensities"),
        ("other pathologies", "other pathologies"),
    ),
    asset_note=(
        "White matter hyperintensities on co-registered T1 and FLAIR brain MRI. Weights use "
        "CC BY-NC 4.0."
    ),
    checkpoint_label="WMH 2017 white matter hyperintensities MRI",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__, label="nnU-Net WMH 2017 white matter hyperintensities",
    summary="White matter hyperintensities and other pathologies on T1 and FLAIR brain MRI.",
    images={
        "t1": {"modality": "MRI", "sequence": "t1"},
        "flair": {"modality": "MRI", "sequence": "flair"},
    },
    examples={"t1": "t1.nii.gz", "flair": "flair.nii.gz"},
    peak_memory_gb=2.78,
)
run = _model.run
load_model = _model.load_model
