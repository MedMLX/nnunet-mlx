"""crossMoDA 2022 segments vestibular schwannoma (1) and cochlea (2) on ceT1 MRI."""

from medmlx_core.declarations import ModelDeclaration

from nnunet_mlx.named_models._hub import HubModel

_model = HubModel(
    "nnunet-crossmoda2022-cet1", "Dataset206_crossmoda22_sourceseq", "ceT1",
    (("vestibular schwannoma", "vestibular schwannoma"), ("cochlea", "cochlea")),
    asset_note="Vestibular schwannoma and cochlea on ceT1 MRI. Weights use CC BY-NC-SA 4.0.",
    checkpoint_label="crossMoDA 2022 vestibular schwannoma MRI",
    channel_label="Contrast-enhanced T1 MRI",
)
MODEL: ModelDeclaration = _model.declaration(
    __name__, label="nnU-Net crossMoDA 2022 vestibular schwannoma",
    summary="Vestibular schwannoma and cochlea segmentation on contrast-enhanced T1 MRI.",
    image={"modality": "MRI", "sequence": "t1ce", "contrast": "enhanced"},
    example="brain_t1ce.nii.gz", peak_memory_gb=4.21,
)
run = _model.run
load_model = _model.load_model
