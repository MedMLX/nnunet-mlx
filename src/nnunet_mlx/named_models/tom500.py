"""TOM500 segments nine orbital structures on T2-weighted MRI."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-tom500", "Dataset152_TOM500", "T2w",
    (
        ("superior rectus", "superior rectus muscle"),
        ("lateral rectus", "lateral rectus muscle"),
        ("medial rectus", "medial rectus muscle"),
        ("inferior rectus", "inferior rectus muscle"),
        ("optic nerve", "optic nerve"),
        ("orbital fat", "orbital fat"),
        ("lacrimal gland", "lacrimal gland"),
        ("superior oblique", "superior oblique muscle"),
        ("eyeball", "eyeball"),
    ),
    asset_note="Nine orbital structures on T2w MRI. Weights use CC0 1.0.",
    channel_label="T2-weighted orbital MRI",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__, label="nnU-Net TOM500 orbital MRI",
    summary="Nine orbital muscles, optic nerve, fat, lacrimal gland and eyeball on T2w MRI.",
    image={"modality": "MRI", "sequence": "t2"},
    example="orbit_t2.nii.gz", peak_memory_gb=2.89,
)
run = _model.run
load_model = _model.load_model
