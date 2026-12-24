"""MAMA-MIA segments breast tumors (1) on three-phase breast DCE-MRI."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import MultiChannelHubModel

_model = MultiChannelHubModel(
    "nnunet-mama-mia", "Dataset094_MAMA_MIA",
    (("baseline", "MRI baseline"), ("post1", "MRI after CE"), ("post2", "MRI after CE 2")),
    (("lesion", "breast tumor"),),
    asset_note="Three co-registered breast DCE-MRI phases. Weights use CC BY-NC 4.0.",
    checkpoint_label="MAMA-MIA breast DCE-MRI tumor",
    channel_labels={
        "baseline": "Pre-contrast T1",
        "post1": "Post-contrast T1 phase 1",
        "post2": "Post-contrast T1 phase 2",
    },
)
MODEL: ModelDeclaration = _model.declaration(
    __name__, label="nnU-Net MAMA-MIA breast DCE-MRI",
    summary="Breast tumor segmentation on co-registered pre- and post-contrast DCE-MRI phases.",
    images={
        "baseline": {"modality": "MRI", "sequence": "t1", "contrast": "noncontrast"},
        "post1": {"modality": "MRI", "sequence": "t1ce", "contrast": "enhanced"},
        "post2": {"modality": "MRI", "sequence": "t1ce", "contrast": "enhanced"},
    },
    examples={"baseline": "pre.nii.gz", "post1": "post1.nii.gz", "post2": "post2.nii.gz"},
    peak_memory_gb=4.71,
)
run = _model.run
load_model = _model.load_model
