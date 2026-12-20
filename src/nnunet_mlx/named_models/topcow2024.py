"""TopCoW24 segments 13 Circle of Willis vessel labels on brain CTA or MRA."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-topcow2024", "Dataset244_TopCoW24", "MRA/CTA",
    (
        ("BA", "basilar artery"),
        ("R-PCA", "right posterior cerebral artery"),
        ("L-PCA", "left posterior cerebral artery"),
        ("R-ICA", "right internal carotid artery"),
        ("R-MCA", "right middle cerebral artery"),
        ("L-ICA", "left internal carotid artery"),
        ("L-MCA", "left middle cerebral artery"),
        ("R-Pcom", "right posterior communicating artery"),
        ("L-Pcom", "left posterior communicating artery"),
        ("Acom", "anterior communicating artery"),
        ("R-ACA", "right anterior cerebral artery"),
        ("L-ACA", "left anterior cerebral artery"),
        ("3rd-A2", "third A2 segment"),
    ),
    ignore_label=14,
    asset_note="13 Circle of Willis vessel labels. Weights use CC BY-NC 4.0.",
    checkpoint_label="TopCoW24 Circle of Willis vessels",
    channel_label="Brain CTA or MRA",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__, label="nnU-Net TopCoW24",
    summary="13 Circle of Willis cerebral artery segments on brain CTA or MRA.",
    image={"modality": "CT", "units": "HU", "phase": "arterial", "contrast": "enhanced"},
    extra_images=({"modality": "MRI"},),
    example="brain_cta.nii.gz", peak_memory_gb=3.18,
)
run = _model.run
load_model = _model.load_model
