"""PROMISE12 segments the prostate gland on T2-weighted pelvic MRI."""

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-promise12",
    "Dataset024_Promise",
    "MRI",
    (("prostate", "prostate"),),
)
MODEL = _model.declaration(
    __name__,
    label="nnU-Net PROMISE12 prostate MRI",
    summary="Whole prostate gland segmentation on T2-weighted pelvic MRI.",
    image={"modality": "MRI", "sequence": "t2"},
    example="prostate_t2.nii.gz",
    peak_memory_gb=4.26,
)
run = _model.run
load_model = _model.load_model
