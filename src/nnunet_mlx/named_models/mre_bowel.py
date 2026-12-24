"""MRE-Bowel segments 10 gastrointestinal tract structures on MR enterography."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-mre-bowel", "Dataset146_MRE_Bowel", "MRE",
    (
        ("stomach", "stomach"),
        ("duodenum", "duodenum"),
        ("small_intestine", "small intestine"),
        ("appendix", "appendix"),
        ("cecum", "cecum"),
        ("ascending_colon", "ascending colon"),
        ("transverse_colon", "transverse colon"),
        ("descending_colon", "descending colon"),
        ("sigmoid_colon", "sigmoid colon"),
        ("rectum", "rectum"),
    ),
    asset_note="10 gastrointestinal tract structures on MR enterography. Weights use CC BY 4.0.",
    checkpoint_label="MRE Bowel GI tract MRI",
    channel_label="MR enterography",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__, label="nnU-Net MRE Bowel",
    summary="10 gastrointestinal tract structures on MR enterography.",
    image={"modality": "MRI"},
    example="mre.nii.gz", peak_memory_gb=3.09,
)
run = _model.run
load_model = _model.load_model
