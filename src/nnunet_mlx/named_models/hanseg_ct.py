"""HaN-Seg CT segments 30 head and neck radiotherapy organs at risk on CT."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-hanseg-ct",
    "Dataset702_HanSeg_ct",
    "CT",
    (
        ("A_Carotid_L", "left carotid artery"),
        ("A_Carotid_R", "right carotid artery"),
        ("Arytenoid", "arytenoid"),
        ("Bone_Mandible", "mandible"),
        ("Brainstem", "brainstem"),
        ("BuccalMucosa", "buccal mucosa"),
        ("Cavity_Oral", "oral cavity"),
        ("Cochlea_L", "left cochlea"),
        ("Cochlea_R", "right cochlea"),
        ("Cricopharyngeus", "cricopharyngeus"),
        ("Esophagus_S", "cervical esophagus"),
        ("Eye_AL", "left anterior eye"),
        ("Eye_AR", "right anterior eye"),
        ("Eye_PL", "left posterior eye"),
        ("Eye_PR", "right posterior eye"),
        ("Glnd_Lacrimal_L", "left lacrimal gland"),
        ("Glnd_Lacrimal_R", "right lacrimal gland"),
        ("Glnd_Submand_L", "left submandibular gland"),
        ("Glnd_Submand_R", "right submandibular gland"),
        ("Glnd_Thyroid", "thyroid gland"),
        ("Glottis", "glottis"),
        ("Larynx_SG", "supraglottic larynx"),
        ("Lips", "lips"),
        ("OpticChiasm", "optic chiasm"),
        ("OpticNrv_L", "left optic nerve"),
        ("OpticNrv_R", "right optic nerve"),
        ("Parotid_L", "left parotid gland"),
        ("Parotid_R", "right parotid gland"),
        ("Pituitary", "pituitary gland"),
        ("SpinalCord", "spinal cord"),
    ),
    asset_note="30 head and neck organs at risk on CT. Weights use CC BY-NC 4.0.",
    channel_label="Head and neck CT (HU)",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__,
    label="nnU-Net HaN-Seg head and neck OARs CT",
    summary="30 head and neck radiotherapy organs at risk on CT.",
    image={"modality": "CT", "units": "HU"},
    example="head_neck_ct.nii.gz",
    peak_memory_gb=2.3,
)
run = _model.run
load_model = _model.load_model
