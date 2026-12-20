"""SPIDER segments lumbar vertebrae (1-9), spinal canal (10) and discs (11-19) on MRI."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-spider", "Dataset116_spider", "MR",
    (
        ("vertebra_1", "vertebra 1"),
        ("vertebra_2", "vertebra 2"),
        ("vertebra_3", "vertebra 3"),
        ("vertebra_4", "vertebra 4"),
        ("vertebra_5", "vertebra 5"),
        ("vertebra_6", "vertebra 6"),
        ("vertebra_7", "vertebra 7"),
        ("vertebra_8", "vertebra 8"),
        ("vertebra_9", "vertebra 9"),
        ("spinal_canal", "spinal canal"),
        ("disc_1", "intervertebral disc 1"),
        ("disc_2", "intervertebral disc 2"),
        ("disc_3", "intervertebral disc 3"),
        ("disc_4", "intervertebral disc 4"),
        ("disc_5", "intervertebral disc 5"),
        ("disc_6", "intervertebral disc 6"),
        ("disc_7", "intervertebral disc 7"),
        ("disc_8", "intervertebral disc 8"),
        ("disc_9", "intervertebral disc 9"),
    ),
    asset_note="Lumbar vertebrae, spinal canal and intervertebral discs. Weights use CC BY 4.0.",
    channel_label="Sagittal lumbar spine MRI",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__, label="nnU-Net SPIDER lumbar spine MRI",
    summary="Lumbar vertebrae, intervertebral discs and spinal canal on sagittal spine MRI.",
    image={"modality": "MRI"},
    example="lumbar_mri.nii.gz", peak_memory_gb=4.80,
)
run = _model.run
load_model = _model.load_model
