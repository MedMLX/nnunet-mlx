"""PDDCA segments nine head and neck radiotherapy organs at risk on CT."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-pddca", "Dataset111_PDDCA", "CT",
    (
        ("BrainStem", "brainstem"),
        ("Chiasm", "optic chiasm"),
        ("Mandible", "mandible"),
        ("OpticNerve_L", "left optic nerve"),
        ("OpticNerve_R", "right optic nerve"),
        ("Parotid_L", "left parotid gland"),
        ("Parotid_R", "right parotid gland"),
        ("Submandibular_L", "left submandibular gland"),
        ("Submandibular_R", "right submandibular gland"),
    ),
    asset_note="Nine head and neck radiotherapy organs at risk on CT. Weights use CC BY-NC 4.0.",
    checkpoint_label="PDDCA head and neck OARs CT",
    channel_label="Head and neck CT (HU)",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__, label="nnU-Net PDDCA head and neck OARs",
    summary="Nine head and neck radiotherapy organs at risk on CT.",
    image={"modality": "CT", "units": "HU"},
    example="head_neck_ct.nii.gz", peak_memory_gb=2.84,
)
run = _model.run
load_model = _model.load_model
