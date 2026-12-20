"""NCI-ISBI 2013 segments prostate peripheral zone (1) and central gland (2) on T2 MRI."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-nci-isbi2013", "Dataset083_NCI-ISBI_prostate", "T2",
    (("peripheral zone", "prostate peripheral zone"), ("central gland", "prostate central gland")),
    asset_note="Peripheral zone and central gland on T2 MRI. Weights use CC BY 3.0.",
    checkpoint_label="NCI-ISBI 2013 prostate zones T2 MRI",
    channel_label="T2-weighted prostate MRI",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__, label="nnU-Net NCI-ISBI prostate MRI",
    summary="Prostate peripheral zone and central gland segmentation on T2-weighted MRI.",
    image={"modality": "MRI", "sequence": "t2"},
    example="prostate_t2.nii.gz", peak_memory_gb=3.44,
)
run = _model.run
load_model = _model.load_model
