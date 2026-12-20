"""ToothFairy2 segments 42 dental and maxillofacial structures on cone-beam CT."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-toothfairy2", "Dataset119_ToothFairy2_All", "CT",
    (
        ("Lower Jawbone", "lower jawbone"),
        ("Upper Jawbone", "upper jawbone"),
        ("Left Inferior Alveolar Canal", "left inferior alveolar canal"),
        ("Right Inferior Alveolar Canal", "right inferior alveolar canal"),
        ("Left Maxillary Sinus", "left maxillary sinus"),
        ("Right Maxillary Sinus", "right maxillary sinus"),
        ("Pharynx", "pharynx"),
        ("Bridge", "dental bridge"),
        ("Crown", "dental crown"),
        ("Implant", "dental implant"),
        ("Upper Right Central Incisor", "upper right central incisor"),
        ("Upper Right Lateral Incisor", "upper right lateral incisor"),
        ("Upper Right Canine", "upper right canine"),
        ("Upper Right First Premolar", "upper right first premolar"),
        ("Upper Right Second Premolar", "upper right second premolar"),
        ("Upper Right First Molar", "upper right first molar"),
        ("Upper Right Second Molar", "upper right second molar"),
        ("Upper Right Third Molar (Wisdom Tooth)", "upper right third molar"),
        ("Upper Left Central Incisor", "upper left central incisor"),
        ("Upper Left Lateral Incisor", "upper left lateral incisor"),
        ("Upper Left Canine", "upper left canine"),
        ("Upper Left First Premolar", "upper left first premolar"),
        ("Upper Left Second Premolar", "upper left second premolar"),
        ("Upper Left First Molar", "upper left first molar"),
        ("Upper Left Second Molar", "upper left second molar"),
        ("Upper Left Third Molar (Wisdom Tooth)", "upper left third molar"),
        ("Lower Left Central Incisor", "lower left central incisor"),
        ("Lower Left Lateral Incisor", "lower left lateral incisor"),
        ("Lower Left Canine", "lower left canine"),
        ("Lower Left First Premolar", "lower left first premolar"),
        ("Lower Left Second Premolar", "lower left second premolar"),
        ("Lower Left First Molar", "lower left first molar"),
        ("Lower Left Second Molar", "lower left second molar"),
        ("Lower Left Third Molar (Wisdom Tooth)", "lower left third molar"),
        ("Lower Right Central Incisor", "lower right central incisor"),
        ("Lower Right Lateral Incisor", "lower right lateral incisor"),
        ("Lower Right Canine", "lower right canine"),
        ("Lower Right First Premolar", "lower right first premolar"),
        ("Lower Right Second Premolar", "lower right second premolar"),
        ("Lower Right First Molar", "lower right first molar"),
        ("Lower Right Second Molar", "lower right second molar"),
        ("Lower Right Third Molar (Wisdom Tooth)", "lower right third molar"),
    ),
    asset_note="42 dental and maxillofacial structures on CBCT. Weights use CC BY-SA 4.0.",
    channel_label="Dental cone-beam CT (HU)",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__, label="nnU-Net ToothFairy2 dental CBCT",
    summary="42 jaw, sinus, alveolar canal, restoration and tooth structures on CBCT.",
    image={"modality": "CT", "units": "HU"},
    example="dental_cbct.nii.gz", peak_memory_gb=4.77,
)
run = _model.run
load_model = _model.load_model
