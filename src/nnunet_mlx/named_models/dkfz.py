"""The declaration-only DKFZ nnU-Net Model Hub checkpoints, one entry per model.

Each entry is registered under ``medmlx.models`` as ``<name>.declaration``, where
``<name>`` is the model ID without ``nnunet-`` and with ``_`` for ``-``. Its
``run`` returns the label map as ``outputs["mask"]`` on the input grid.
"""

from nnunet_mlx.named_models._hub import HubModel, MultiChannelHubModel

# ACDC segments right ventricle, myocardium and left ventricle on cine cardiac MRI.
acdc = HubModel(
    "nnunet-acdc", "Dataset027_ACDC", "MRI",
    foreground=(
        ("RV", "right ventricle"),
        ("MLV", "left ventricle myocardium"),
        ("LVC", "left ventricle cavity"),
    ),
    asset_note=(
        "Right ventricle, left ventricle myocardium and cavity on cine MRI. Weights use CC "
        "BY-NC-SA 4.0."
    ),
    checkpoint_label="ACDC cine cardiac MRI",
    channel_label="Short-axis cine cardiac MRI",
    label="nnU-Net ACDC cardiac MRI",
    summary="Right ventricle, left ventricle myocardium and cavity on short-axis cine MRI.",
    image={"modality": "MRI"},
    example="cardiac_cine.nii.gz", peak_memory_gb=1.71,
)

# Adrenal-ACC-Ki67-Seg segments adrenocortical carcinoma (1) on abdominal CT.
adrenal_acc_ki67 = HubModel(
    "nnunet-adrenal-acc-ki67", "Dataset138_Adrenal-ACC-Ki67-Seg", "CT",
    foreground=(("lesion", "adrenocortical carcinoma"),),
    asset_note="Adrenocortical carcinoma on CT. Weights use CC BY 4.0.",
    checkpoint_label="Adrenal ACC-Ki67 carcinoma CT",
    channel_label="Abdominal CT (HU)",
    label="nnU-Net Adrenal ACC-Ki67",
    summary="Adrenocortical carcinoma segmentation on abdominal CT.",
    image={"modality": "CT", "units": "HU"},
    example="adrenal_ct.nii.gz", peak_memory_gb=3.66,
)

# AeroPath segments lungs (1) and airways (2) on chest CT.
aeropath = HubModel(
    "nnunet-aeropath", "Dataset026_AeroPath", "CT",
    foreground=(("lungs", "lungs"), ("ariways", "airways")),
    asset_note="Lungs and airways on chest CT. Weights use CC BY 4.0.",
    checkpoint_label="AeroPath lungs and airways",
    channel_label="Chest CT (HU)",
    label="nnU-Net AeroPath",
    summary="Lungs and pulmonary airway tree segmentation on chest CT.",
    image={"modality": "CT", "units": "HU"},
    example="chest_ct.nii.gz", peak_memory_gb=2.79,
)

# AIIB23 segments pulmonary airways in fibrotic lung disease on chest CT.
aiib2023 = HubModel(
    "nnunet-aiib2023", "Dataset168_AIIB23", "CT",
    foreground=(("airway", "airway"),),
    asset_note=(
        "Pulmonary airway tree in fibrotic lung disease on chest CT. Weights use CC "
        "BY-NC-ND 4.0."
    ),
    channel_label="Chest CT (HU)",
    label="nnU-Net AIIB23 fibrotic airways CT",
    summary="Pulmonary airway tree in fibrotic lung disease on chest CT.",
    image={"modality": "CT", "units": "HU"},
    example="chest_ct.nii.gz", peak_memory_gb=3.67,
)

# AMOS 2022 segments 15 abdominal organs on CT or MRI.
amos2022 = HubModel(
    "nnunet-amos2022", "Dataset223_AMOS2022postChallenge", "nonCT",
    foreground=(
        ("spleen", "spleen"),
        ("right kidney", "right kidney"),
        ("left kidney", "left kidney"),
        ("gall bladder", "gallbladder"),
        ("esophagus", "esophagus"),
        ("liver", "liver"),
        ("stomach", "stomach"),
        ("aorta", "aorta"),
        ("inferior vena cava", "inferior vena cava"),
        ("pancreas", "pancreas"),
        ("right adrenal gland", "right adrenal gland"),
        ("left adrenal gland", "left adrenal gland"),
        ("duodenum", "duodenum"),
        ("bladder", "bladder"),
        ("prostate/uterus", "prostate/uterus"),
    ),
    asset_note=(
        "15 abdominal organs on CT or MRI (SimpleITKIOWithReorient). Weights use CC BY 4.0."
    ),
    checkpoint_label="AMOS 2022 abdominal organs CT/MRI",
    channel_label="Abdominal CT (HU) or MRI",
    label="nnU-Net AMOS 2022 abdominal CT/MRI",
    summary="15 abdominal organs on CT or MRI.",
    image={"modality": "CT", "units": "HU"},
    extra_images=({"modality": "MRI"},),
    example="abdomen.nii.gz", peak_memory_gb=4.21,
)

# ATLAS 2022 segments chronic ischemic stroke lesions on T1-weighted brain MRI.
atlas2022_stroke = HubModel(
    "nnunet-atlas2022-stroke", "Dataset207_Atlas22", "T1",
    foreground=(("lesion", "chronic stroke lesion"),),
    asset_note=(
        "Chronic stroke lesion segmentation on T1-weighted brain MRI. Weights use CC BY-NC "
        "4.0."
    ),
    checkpoint_label="ATLAS 2022 chronic stroke T1 MRI",
    channel_label="T1-weighted brain MRI",
    label="nnU-Net ATLAS 2022 stroke MRI",
    summary="Chronic ischemic stroke lesions on T1-weighted brain MRI.",
    image={"modality": "MRI", "sequence": "t1"},
    example="brain_t1.nii.gz", peak_memory_gb=3.03,
)

# ATLAS 2023 segments liver (1) and tumor (2) on contrast-enhanced T1-weighted MRI.
atlas2023_liver = HubModel(
    "nnunet-atlas2023-liver", "Dataset097_atlas_bourgogne", "T1w",
    foreground=(("liver", "liver"), ("tumour", "liver tumor")),
    asset_note="Weights use CC BY-NC-SA 4.0.",
    checkpoint_label="ATLAS 2023 liver and tumor",
    channel_label="Contrast-enhanced T1-weighted liver MRI",
    label="nnU-Net ATLAS 2023 liver MRI",
    summary="Liver and tumor masks on contrast-enhanced T1 MRI in hepatocellular carcinoma (HCC).",
    image={"modality": "MRI", "sequence": "t1ce", "contrast": "enhanced"},
    example="liver_t1ce.nii.gz", peak_memory_gb=3.16,
)

# ATM22 segments the pulmonary airway tree (1) on chest CT.
atm2022 = HubModel(
    "nnunet-atm2022", "Dataset095_ATM2022", "CT",
    foreground=(("airway tree", "airway tree"),),
    asset_note="Pulmonary airway tree. Weights use CC BY-NC 4.0.",
    checkpoint_label="ATM22 airway tree",
    channel_label="Chest CT (HU)",
    label="nnU-Net ATM22 airways",
    summary="Pulmonary airway tree segmentation on chest CT.",
    image={"modality": "CT", "units": "HU"},
    example="chest_ct.nii.gz", peak_memory_gb=3.46,
)

# AtriaSeg 2018 segments the left atrial cavity and wall on LGE cardiac MRI.
atriaseg2018 = HubModel(
    "nnunet-atriaseg2018", "Dataset068_AtriaSeg2018", "MRI",
    foreground=(
        ("LA endo", "left atrium cavity"),
        ("LA wall", "left atrium wall"),
    ),
    asset_note="Left atrial endocardium and wall on cardiac LGE MRI. Weights use CC BY-NC 4.0.",
    channel_label="Cardiac LGE MRI",
    label="nnU-Net AtriaSeg 2018 left atrium MRI",
    summary="Left atrial cavity and wall on late gadolinium enhancement MRI.",
    image={"modality": "MRI"},
    example="cardiac_lge.nii.gz", peak_memory_gb=3.17,
)

# AutoPET II 2023 segments FDG-avid tumors on co-registered CT and PET.
autopet2023 = MultiChannelHubModel(
    "nnunet-autopet2023", "Dataset221_AutoPETII_2023",
    (("ct", "CT"), ("pet", "PET")),
    foreground=(("tumor", "FDG-avid tumor"),),
    asset_note=(
        "FDG-avid tumors on co-registered CT and PET using ResEnc-L. Weights use CC BY-NC "
        "4.0."
    ),
    checkpoint_label="AutoPET II 2023 FDG PET/CT",
    channel_labels={
        "ct": "CT (HU)",
        "pet": "FDG PET (SUV)",
    },
    label="nnU-Net AutoPET II 2023 PET/CT",
    summary="FDG-avid tumor segmentation on co-registered CT and SUV PET (ResEnc-L).",
    images={
        "ct": {"modality": "CT", "units": "HU"},
        "pet": {"modality": "PET", "tracer": "FDG", "units": "SUV"},
    },
    examples={"ct": "ct.nii.gz", "pet": "pet_suv.nii.gz"}, peak_memory_gb=3.51,
)

# Brain-Mets-Lung-MRI segments whole tumor (1) and tumor core (2) on T1ce and FLAIR.
brain_mets_lung_mri = MultiChannelHubModel(
    "nnunet-brain-mets-lung-mri", "Dataset326_Brain-Mets-Lung-MRI-Path-Segs",
    (("t1ce", "T1CE"), ("flair", "FLAIR")),
    foreground=(("whole tumor", "whole tumor"), ("tumor core", "tumor core")),
    asset_note=(
        "Brain metastasis whole tumor and core on co-registered T1ce and FLAIR MRI. Weights "
        "use CC BY 4.0."
    ),
    checkpoint_label="Brain metastases lung MRI",
    label="nnU-Net brain metastases MRI",
    summary="Brain metastasis whole tumor and tumor core on co-registered T1ce and FLAIR MRI.",
    images={
        "t1ce": {"modality": "MRI", "sequence": "t1ce", "contrast": "enhanced"},
        "flair": {"modality": "MRI", "sequence": "flair"},
    },
    examples={"t1ce": "t1ce.nii.gz", "flair": "flair.nii.gz"}, peak_memory_gb=3.55,
)

# BraTS 2024 Africa segments adult glioma subregions on four-sequence brain MRI.
brats2024_africa = MultiChannelHubModel(
    "nnunet-brats2024-africa", "Dataset085_BraTS2024_Task02_Africa",
    (("t1", "T1"), ("t1ce", "T1ce"), ("t2", "T2"), ("flair", "FLAIR")),
    foreground=(
        ("necrosis", "necrosis"),
        ("edema", "edema"),
        ("enhancing tumor", "enhancing tumor"),
    ),
    asset_note=(
        "Glioma necrosis, edema and enhancing tumor on four-sequence brain MRI. Weights use "
        "CC BY-NC 4.0."
    ),
    checkpoint_label="BraTS 2024 Africa glioma MRI",
    label="nnU-Net BraTS 2024 Africa glioma",
    summary="Glioma necrosis, edema and enhancing tumor on four-sequence brain MRI.",
    images={
        "t1": {"modality": "MRI", "sequence": "t1"},
        "t1ce": {"modality": "MRI", "sequence": "t1ce", "contrast": "enhanced"},
        "t2": {"modality": "MRI", "sequence": "t2"},
        "flair": {"modality": "MRI", "sequence": "flair"},
    },
    examples={"t1": "t1.nii.gz", "t1ce": "t1ce.nii.gz", "t2": "t2.nii.gz", "flair": "flair.nii.gz"},
    peak_memory_gb=1.88,
)

# BraTS 2024 GLI segments post-treatment glioma subregions and resection cavity.
brats2024_gli = MultiChannelHubModel(
    "nnunet-brats2024-gli", "Dataset226_BraTS2024-BraTS-GLI",
    (("t1", "T1"), ("t1ce", "T1C"), ("t2", "T2W"), ("flair", "T2F")),
    foreground=(
        ("NETC", "non-enhancing tumor core"),
        ("SNFH", "surrounding non-enhancing FLAIR hyperintensity"),
        ("ET", "enhancing tumor"),
        ("RC", "resection cavity"),
    ),
    asset_note=(
        "Post-treatment glioma NETC, SNFH, ET and resection cavity on four co-registered "
        "MRI sequences. Weights use CC BY-NC 4.0."
    ),
    checkpoint_label="BraTS 2024 post-treatment glioma MRI",
    label="nnU-Net BraTS 2024 post-treatment glioma",
    summary="Post-treatment glioma subregions and resection cavity on four-sequence brain MRI.",
    images={
        "t1": {"modality": "MRI", "sequence": "t1"},
        "t1ce": {"modality": "MRI", "sequence": "t1ce", "contrast": "enhanced"},
        "t2": {"modality": "MRI", "sequence": "t2"},
        "flair": {"modality": "MRI", "sequence": "flair"},
    },
    examples={
        "t1": "t1.nii.gz", "t1ce": "t1ce.nii.gz", "t2": "t2.nii.gz", "flair": "flair.nii.gz",
    },
    peak_memory_gb=2.76,
)

# BraTS 2024 GoAT segments brain tumor subregions across tumor types on MRI.
brats2024_goat = MultiChannelHubModel(
    "nnunet-brats2024-goat", "Dataset089_BraTS2024_Task06_Generalizability",
    (("t1", "T1"), ("t1ce", "T1ce"), ("t2", "T2"), ("flair", "FLAIR")),
    foreground=(
        ("necrosis", "necrosis"),
        ("edema", "edema"),
        ("enhancing tumor", "enhancing tumor"),
    ),
    asset_note=(
        "Generalizable brain tumor subregions on four-sequence MRI. Weights use CC BY-NC "
        "4.0."
    ),
    checkpoint_label="BraTS 2024 GoAT brain tumors MRI",
    label="nnU-Net BraTS 2024 GoAT brain tumors",
    summary="Generalizable brain tumor necrosis, edema and enhancing core on four-sequence MRI.",
    images={
        "t1": {"modality": "MRI", "sequence": "t1"},
        "t1ce": {"modality": "MRI", "sequence": "t1ce", "contrast": "enhanced"},
        "t2": {"modality": "MRI", "sequence": "t2"},
        "flair": {"modality": "MRI", "sequence": "flair"},
    },
    examples={"t1": "t1.nii.gz", "t1ce": "t1ce.nii.gz", "t2": "t2.nii.gz", "flair": "flair.nii.gz"},
    peak_memory_gb=3.21,
)

# BraTS 2024 MEN-RT segments meningioma gross tumor volume (1) on T1ce MRI.
brats2024_men_rt = HubModel(
    "nnunet-brats2024-men-rt", "Dataset086_BraTS2024_Task03_Meningioma", "T1ce",
    foreground=(("gtv", "meningioma gross tumor volume"),),
    asset_note="Meningioma gross tumor volume on T1ce MRI. Weights use CC BY-NC 4.0.",
    checkpoint_label="BraTS 2024 meningioma radiotherapy MRI",
    channel_label="T1ce brain MRI",
    label="nnU-Net BraTS 2024 meningioma RT",
    summary="Meningioma radiotherapy gross tumor volume on contrast-enhanced T1 brain MRI.",
    image={"modality": "MRI", "sequence": "t1ce", "contrast": "enhanced"},
    example="brain_t1ce.nii.gz", peak_memory_gb=3.48,
)

# BraTS 2024 MET segments brain metastasis subregions on four-sequence brain MRI.
brats2024_met = MultiChannelHubModel(
    "nnunet-brats2024-met", "Dataset087_BraTS2024_Task04_BrainMetastases",
    (("t1", "T1"), ("t1ce", "T1ce"), ("t2", "T2"), ("flair", "FLAIR")),
    foreground=(
        ("necrosis/non-enhancing TC", "non-enhancing tumor core"),
        ("edema", "peritumoral edema"),
        ("enhancing tumor", "enhancing tumor"),
    ),
    asset_note=(
        "Brain metastasis subregions on four co-registered MRI sequences. Weights use CC "
        "BY-NC 4.0 (research/educational only; cite UCSF-BMSR)."
    ),
    checkpoint_label="BraTS 2024 brain metastases MRI",
    label="nnU-Net BraTS 2024 brain metastases",
    summary="Brain metastasis necrosis, edema and enhancing tumor on four-sequence brain MRI.",
    images={
        "t1": {"modality": "MRI", "sequence": "t1"},
        "t1ce": {"modality": "MRI", "sequence": "t1ce", "contrast": "enhanced"},
        "t2": {"modality": "MRI", "sequence": "t2"},
        "flair": {"modality": "MRI", "sequence": "flair"},
    },
    examples={
        "t1": "t1.nii.gz", "t1ce": "t1ce.nii.gz", "t2": "t2.nii.gz", "flair": "flair.nii.gz",
    },
    peak_memory_gb=1.96,
)

# BraTS 2024 PED segments pediatric brain tumor subregions on four-sequence MRI.
brats2024_ped = MultiChannelHubModel(
    "nnunet-brats2024-ped", "Dataset088_BraTS2024_Task05_Pediatric",
    (("t1", "T1"), ("t1ce", "T1ce"), ("t2", "T2"), ("flair", "FLAIR")),
    foreground=(
        ("enhancing tumor", "enhancing tumor"),
        ("non-enhancing tumor", "non-enhancing tumor"),
        ("cystic component", "cystic component"),
        ("edema", "edema"),
    ),
    asset_note=(
        "Pediatric brain tumor enhancing, non-enhancing, cystic and edema regions on MRI. "
        "Weights use CC BY-NC 4.0."
    ),
    checkpoint_label="BraTS 2024 pediatric brain tumors MRI",
    label="nnU-Net BraTS 2024 pediatric brain tumors",
    summary="Pediatric brain tumor enhancing, non-enhancing, cystic and edema subregions on MRI.",
    images={
        "t1": {"modality": "MRI", "sequence": "t1"},
        "t1ce": {"modality": "MRI", "sequence": "t1ce", "contrast": "enhanced"},
        "t2": {"modality": "MRI", "sequence": "t2"},
        "flair": {"modality": "MRI", "sequence": "flair"},
    },
    examples={"t1": "t1.nii.gz", "t1ce": "t1ce.nii.gz", "t2": "t2.nii.gz", "flair": "flair.nii.gz"},
    peak_memory_gb=2.96,
)

# BTCV segments 13 abdominal organs and major vessels on portal venous CT.
btcv = HubModel(
    "nnunet-btcv", "Dataset017_AbdominalOrganSegmentation", "CT",
    foreground=(
        ("spleen", "spleen"),
        ("right kidney", "right kidney"),
        ("left kidney", "left kidney"),
        ("gallbladder", "gallbladder"),
        ("esophagus", "esophagus"),
        ("liver", "liver"),
        ("stomach", "stomach"),
        ("aorta", "aorta"),
        ("inferior vena cava", "inferior vena cava"),
        ("portal and splenic vein", "portal and splenic vein"),
        ("pancreas", "pancreas"),
        ("right adrenal gland", "right adrenal gland"),
        ("left adrenal gland", "left adrenal gland"),
    ),
    asset_note="13 abdominal organs and vessels on CT. Weights use CC BY-NC 4.0.",
    checkpoint_label="BTCV abdominal organs CT",
    channel_label="Abdominal CT (HU)",
    label="nnU-Net BTCV abdominal CT",
    summary="13 abdominal organs and major vessels on abdominal CT.",
    image={"modality": "CT", "units": "HU"},
    example="abdomen_ct.nii.gz", peak_memory_gb=3.15,
)

# CARE 2025 WHS segments seven whole-heart structures on cardiac CT or MRI.
care2025_whs = HubModel(
    "nnunet-care2025-whs", "Dataset173_CARE2025_WHS", "CT/MR",
    foreground=(
        ("Left Ventricular Blood Cavity (LV)", "left ventricle cavity"),
        ("Right Ventricular Blood Cavity (RV)", "right ventricle cavity"),
        ("Left Atrial Blood Cavity (LA)", "left atrium cavity"),
        ("Right Atrial Blood Cavity (RA)", "right atrium cavity"),
        ("Myocardium of the Left Ventricle (Myo)", "left ventricle myocardium"),
        ("Ascending Aorta (AO)", "ascending aorta"),
        ("Pulmonary Artery (PA)", "pulmonary artery"),
    ),
    asset_note=(
        "Seven whole-heart structures (LV, RV, LA, RA, myocardium, aorta, PA) on CT or MRI. "
        "Weights use CC BY-NC-ND 4.0."
    ),
    channel_label="Cardiac CT (HU) or MRI",
    label="nnU-Net CARE 2025 whole-heart CT/MRI",
    summary="Seven whole-heart chambers, myocardium, aorta and pulmonary artery on CT or MRI.",
    image={"modality": "CT", "units": "HU"},
    extra_images=({"modality": "MRI"},),
    example="cardiac.nii.gz", peak_memory_gb=2.96,
)

# CC-Tumor-Heterogeneity segments cervix (1) and cervical tumor (2) on pelvic MRI.
cc_tumor_heterogeneity = HubModel(
    "nnunet-cc-tumor-heterogeneity", "Dataset098_cc_tumor_heterogeneity", "MRI",
    foreground=(("cervix", "cervix"), ("tumor", "cervical tumor")),
    asset_note="Cervix and cervical tumor on MRI. Weights use CC BY 4.0.",
    checkpoint_label="Cervical cancer MRI",
    channel_label="Pelvic MRI",
    label="nnU-Net cervical cancer MRI",
    summary="Cervix and cervical tumor segmentation on pelvic MRI.",
    image={"modality": "MRI"},
    example="pelvis_mri.nii.gz", peak_memory_gb=1.54,
)

# CHAOS MRI segments liver, right kidney, left kidney and spleen on abdominal MRI.
chaos_mri = HubModel(
    "nnunet-chaos-mri", "Dataset047_CHAOS_Task_3_5_Variant2_new", "MR",
    foreground=(
        ("liver", "liver"),
        ("right kidney", "right kidney"),
        ("left kidney", "left kidney"),
        ("spleen", "spleen"),
    ),
    asset_note="Liver, kidneys and spleen on abdominal MRI. Weights use CC BY-NC-SA 4.0.",
    checkpoint_label="CHAOS abdominal organs MRI",
    channel_label="Abdominal MRI",
    label="nnU-Net CHAOS abdominal MRI",
    summary="Liver, left and right kidneys and spleen on abdominal MRI.",
    image={"modality": "MRI"},
    example="abdomen_mri.nii.gz", peak_memory_gb=2.13,
)

# CirrMRI600+ segments the liver (1), including cirrhotic livers, on T1 or T2 MRI.
cirrmri600 = HubModel(
    "nnunet-cirrmri600", "Dataset197_LiverCirrMRI", "MRI T1 or T2",
    foreground=(("liver", "liver"),),
    asset_note="Liver segmentation including cirrhosis on T1 or T2 MRI. Weights use CC BY 4.0.",
    checkpoint_label="CirrMRI600+ cirrhotic liver MRI",
    channel_label="T1 or T2 abdominal MRI",
    label="nnU-Net CirrMRI600+ liver MRI",
    summary="Liver segmentation including cirrhotic livers on T1- or T2-weighted abdominal MRI.",
    image={"modality": "MRI", "sequence": "t1"},
    extra_images=({"modality": "MRI", "sequence": "t2"},),
    example="liver_mri.nii.gz", peak_memory_gb=3.69,
)

# COVID-19-20 segments pulmonary ground-glass and consolidation lesions on chest CT.
covid_19_20 = HubModel(
    "nnunet-covid-19-20", "Dataset054_Covid-19-20_v2", "CT",
    foreground=(("covid", "COVID-19 pulmonary abnormality"),),
    asset_note="COVID-19 pulmonary abnormalities on chest CT. Weights use CC BY 4.0.",
    checkpoint_label="COVID-19-20 pulmonary abnormalities CT",
    channel_label="Chest CT (HU)",
    label="nnU-Net COVID-19-20 chest CT",
    summary="Pulmonary COVID-19 parenchymal abnormalities on chest CT.",
    image={"modality": "CT", "units": "HU"},
    example="chest_ct.nii.gz", peak_memory_gb=3.11,
)

# crossMoDA 2022 segments vestibular schwannoma (1) and cochlea (2) on ceT1 MRI.
crossmoda2022_cet1 = HubModel(
    "nnunet-crossmoda2022-cet1", "Dataset206_crossmoda22_sourceseq", "ceT1",
    foreground=(("vestibular schwannoma", "vestibular schwannoma"), ("cochlea", "cochlea")),
    asset_note="Vestibular schwannoma and cochlea on ceT1 MRI. Weights use CC BY-NC-SA 4.0.",
    checkpoint_label="crossMoDA 2022 vestibular schwannoma MRI",
    channel_label="Contrast-enhanced T1 MRI",
    label="nnU-Net crossMoDA 2022 vestibular schwannoma",
    summary="Vestibular schwannoma and cochlea segmentation on contrast-enhanced T1 MRI.",
    image={"modality": "MRI", "sequence": "t1ce", "contrast": "enhanced"},
    example="brain_t1ce.nii.gz", peak_memory_gb=4.21,
)

# CTSpine1K segments 25 individual cervical, thoracic and lumbar vertebrae on CT.
ctspine1k = HubModel(
    "nnunet-ctspine1k", "Dataset210_CTSpine1k", "CT",
    foreground=(
        ("C1", "vertebra C1"),
        ("C2", "vertebra C2"),
        ("C3", "vertebra C3"),
        ("C4", "vertebra C4"),
        ("C5", "vertebra C5"),
        ("C6", "vertebra C6"),
        ("C7", "vertebra C7"),
        ("T1", "vertebra T1"),
        ("T2", "vertebra T2"),
        ("T3", "vertebra T3"),
        ("T4", "vertebra T4"),
        ("T5", "vertebra T5"),
        ("T6", "vertebra T6"),
        ("T7", "vertebra T7"),
        ("T8", "vertebra T8"),
        ("T9", "vertebra T9"),
        ("T10", "vertebra T10"),
        ("T11", "vertebra T11"),
        ("T12", "vertebra T12"),
        ("L1", "vertebra L1"),
        ("L2", "vertebra L2"),
        ("L3", "vertebra L3"),
        ("L4", "vertebra L4"),
        ("L5", "vertebra L5"),
        ("L6", "vertebra L6"),
    ),
    asset_note=(
        "25 individual cervical, thoracic and lumbar vertebrae on CT. Weights use CC "
        "BY-NC-SA 4.0."
    ),
    channel_label="Spine or trunk CT (HU)",
    label="nnU-Net CTSpine1K vertebrae CT",
    summary="25 individual vertebrae (C1-L6) on spine or trunk CT.",
    image={"modality": "CT", "units": "HU"},
    example="spine_ct.nii.gz", peak_memory_gb=4.45,
)

# CURVAS segments pancreas, kidneys and liver on abdominal CT.
curvas = HubModel(
    "nnunet-curvas", "Dataset100_CURVAS", "CT",
    foreground=(
        ("pancreas", "pancreas"),
        ("kidney", "kidney"),
        ("liver", "liver"),
    ),
    asset_note="Pancreas, kidneys and liver on abdominal CT. Weights use CC BY-NC 4.0.",
    checkpoint_label="CURVAS pancreas, kidneys and liver CT",
    channel_label="Abdominal CT (HU)",
    label="nnU-Net CURVAS abdominal CT",
    summary="Pancreas, kidneys and liver on abdominal CT.",
    image={"modality": "CT", "units": "HU"},
    example="abdomen_ct.nii.gz", peak_memory_gb=4.01,
)

# Duke Liver segments the liver across clinical abdominal MRI series.
duke_liver = HubModel(
    "nnunet-duke-liver", "Dataset025_DukeLiverDatasetv2", "MRI",
    foreground=(("liver", "liver"),),
    asset_note="Liver segmentation across abdominal MRI contrasts. Weights use CC BY-NC 4.0.",
    checkpoint_label="Duke Liver abdominal MRI",
    channel_label="Abdominal MRI",
    label="nnU-Net Duke Liver MRI",
    summary="Liver segmentation across clinical abdominal MRI series.",
    image={"modality": "MRI"},
    example="liver_mri.nii.gz", peak_memory_gb=6.04,
)

# EMIDEC segments LV cavity (1), myocardium (2), infarction (3) and no-reflow (4).
emidec = HubModel(
    "nnunet-emidec", "Dataset102_emidec", "MRI",
    dataset_labels={
        "background": 0,
        "cavity": 1,
        "myocardium": [2, 3, 4],
        "myocardial infarction": 3,
        "noReflow": 4,
    },
    regions_class_order=(1, 2, 3, 4),
    declared_labels=(
        (1, "left ventricular cavity"),
        (2, "myocardium"),
        (3, "myocardial infarction"),
        (4, "no-reflow"),
    ),
    asset_note=(
        "Region-based cavity (1), myocardium (2), myocardial infarction (3) and no-reflow "
        "(4). Weights use CC BY-NC-SA 4.0."
    ),
    checkpoint_label="EMIDEC myocardial infarction LGE MRI",
    channel_label="Late gadolinium enhancement cardiac MRI",
    label="nnU-Net EMIDEC cardiac LGE MRI",
    summary="Left ventricle, myocardium, myocardial infarction and no-reflow on LGE MRI.",
    image={"modality": "MRI", "contrast": "enhanced"},
    example="cardiac_lge.nii.gz", peak_memory_gb=2.06,
)

# Enhance-PET 1.6k CT segments 127 whole-body anatomical structures on CT.
enhance_pet_1_6k_ct = HubModel(
    "nnunet-enhance-pet-1-6k-ct", "Dataset302_Enhance-PET-1_6k_CT", "CT",
    foreground=(
        ("heart_myocardium", "heart myocardium"),
        ("heart_atrium_left", "heart atrium left"),
        ("heart_atrium_right", "heart atrium right"),
        ("heart_ventricle_left", "heart ventricle left"),
        ("heart_ventricle_right", "heart ventricle right"),
        ("aorta", "aorta"),
        ("iliac_artery_left", "iliac artery left"),
        ("iliac_artery_right", "iliac artery right"),
        ("iliac_vena_left", "iliac vena left"),
        ("iliac_vena_right", "iliac vena right"),
        ("inferior_vena_cava", "inferior vena cava"),
        ("portal_splenic_vein", "portal splenic vein"),
        ("pulmonary_artery", "pulmonary artery"),
        ("autochthon_left", "autochthon left"),
        ("autochthon_right", "autochthon right"),
        ("gluteus_maximus_left", "gluteus maximus left"),
        ("gluteus_maximus_right", "gluteus maximus right"),
        ("gluteus_medius_left", "gluteus medius left"),
        ("gluteus_medius_right", "gluteus medius right"),
        ("gluteus_minimus_left", "gluteus minimus left"),
        ("gluteus_minimus_right", "gluteus minimus right"),
        ("iliopsoas_left", "iliopsoas left"),
        ("iliopsoas_right", "iliopsoas right"),
        ("adrenal_gland_left", "adrenal gland left"),
        ("adrenal_gland_right", "adrenal gland right"),
        ("bladder", "bladder"),
        ("gallbladder", "gallbladder"),
        ("kidney_left", "kidney left"),
        ("kidney_right", "kidney right"),
        ("liver", "liver"),
        ("lung_lower_lobe_left", "lung lower lobe left"),
        ("lung_lower_lobe_right", "lung lower lobe right"),
        ("lung_middle_lobe_right", "lung middle lobe right"),
        ("lung_upper_lobe_left", "lung upper lobe left"),
        ("lung_upper_lobe_right", "lung upper lobe right"),
        ("pancreas", "pancreas"),
        ("spleen", "spleen"),
        ("stomach", "stomach"),
        ("thyroid_left", "thyroid left"),
        ("thyroid_right", "thyroid right"),
        ("carpal_left", "carpal left"),
        ("carpal_right", "carpal right"),
        ("clavicle_left", "clavicle left"),
        ("clavicle_right", "clavicle right"),
        ("femur_left", "femur left"),
        ("femur_right", "femur right"),
        ("fibula_left", "fibula left"),
        ("fibula_right", "fibula right"),
        ("fingers_left", "fingers left"),
        ("fingers_right", "fingers right"),
        ("humerus_left", "humerus left"),
        ("humerus_right", "humerus right"),
        ("metacarpal_left", "metacarpal left"),
        ("metacarpal_right", "metacarpal right"),
        ("metatarsal_left", "metatarsal left"),
        ("metatarsal_right", "metatarsal right"),
        ("patella_left", "patella left"),
        ("patella_right", "patella right"),
        ("radius_left", "radius left"),
        ("radius_right", "radius right"),
        ("scapula_left", "scapula left"),
        ("scapula_right", "scapula right"),
        ("tarsal_left", "tarsal left"),
        ("tarsal_right", "tarsal right"),
        ("tibia_left", "tibia left"),
        ("tibia_right", "tibia right"),
        ("toes_left", "toes left"),
        ("toes_right", "toes right"),
        ("ulna_left", "ulna left"),
        ("ulna_right", "ulna right"),
        ("rib_left_1", "rib left 1"),
        ("rib_left_2", "rib left 2"),
        ("rib_left_3", "rib left 3"),
        ("rib_left_4", "rib left 4"),
        ("rib_left_5", "rib left 5"),
        ("rib_left_6", "rib left 6"),
        ("rib_left_7", "rib left 7"),
        ("rib_left_8", "rib left 8"),
        ("rib_left_9", "rib left 9"),
        ("rib_left_10", "rib left 10"),
        ("rib_left_11", "rib left 11"),
        ("rib_left_12", "rib left 12"),
        ("rib_left_13", "rib left 13"),
        ("rib_right_1", "rib right 1"),
        ("rib_right_2", "rib right 2"),
        ("rib_right_3", "rib right 3"),
        ("rib_right_4", "rib right 4"),
        ("rib_right_5", "rib right 5"),
        ("rib_right_6", "rib right 6"),
        ("rib_right_7", "rib right 7"),
        ("rib_right_8", "rib right 8"),
        ("rib_right_9", "rib right 9"),
        ("rib_right_10", "rib right 10"),
        ("rib_right_11", "rib right 11"),
        ("rib_right_12", "rib right 12"),
        ("rib_right_13", "rib right 13"),
        ("sternum", "sternum"),
        ("vertebra_C1", "vertebra C1"),
        ("vertebra_C2", "vertebra C2"),
        ("vertebra_C3", "vertebra C3"),
        ("vertebra_C4", "vertebra C4"),
        ("vertebra_C5", "vertebra C5"),
        ("vertebra_C6", "vertebra C6"),
        ("vertebra_C7", "vertebra C7"),
        ("vertebra_T1", "vertebra T1"),
        ("vertebra_T2", "vertebra T2"),
        ("vertebra_T3", "vertebra T3"),
        ("vertebra_T4", "vertebra T4"),
        ("vertebra_T5", "vertebra T5"),
        ("vertebra_T6", "vertebra T6"),
        ("vertebra_T7", "vertebra T7"),
        ("vertebra_T8", "vertebra T8"),
        ("vertebra_T9", "vertebra T9"),
        ("vertebra_T10", "vertebra T10"),
        ("vertebra_T11", "vertebra T11"),
        ("vertebra_T12", "vertebra T12"),
        ("vertebra_L1", "vertebra L1"),
        ("vertebra_L2", "vertebra L2"),
        ("vertebra_L3", "vertebra L3"),
        ("vertebra_L4", "vertebra L4"),
        ("vertebra_L5", "vertebra L5"),
        ("vertebra_L6", "vertebra L6"),
        ("hip_left", "hip left"),
        ("hip_right", "hip right"),
        ("sacrum", "sacrum"),
        ("brain", "brain"),
        ("skull", "skull"),
    ),
    asset_note=(
        "127 whole-body anatomical structures on CT (SimpleITKIOWithReorient). Weights use "
        "CC BY 4.0."
    ),
    channel_label="Whole-body CT (HU)",
    label="nnU-Net Enhance-PET 1.6k whole-body CT",
    summary="127 whole-body organs, vessels, muscles, ribs and vertebrae on CT.",
    image={"modality": "CT", "units": "HU"},
    example="whole_body_ct.nii.gz", peak_memory_gb=9.22,
)

# FedBCa segments bladder tumors (1) on pelvic MRI.
fedbca = HubModel(
    "nnunet-fedbca", "Dataset277_BladderCancerMRI_semantic", "MRI",
    foreground=(("tumor", "bladder tumor"),),
    asset_note="Bladder tumor segmentation on MRI. Weights use CC BY 4.0.",
    channel_label="Pelvic MRI",
    label="nnU-Net FedBCa bladder tumor MRI",
    summary="Bladder tumor segmentation on pelvic MRI.",
    image={"modality": "MRI"},
    example="bladder_mri.nii.gz", peak_memory_gb=3.49,
)

# FLARE 2022 segments 13 abdominal organs on CT.
flare2022 = HubModel(
    "nnunet-flare2022", "Dataset650_FLARE2022", "CT",
    foreground=(
        ("liver", "liver"),
        ("right kidney", "right kidney"),
        ("spleen", "spleen"),
        ("pancreas", "pancreas"),
        ("aorta", "aorta"),
        ("inferior vena cava", "inferior vena cava"),
        ("right adrenal gland", "right adrenal gland"),
        ("left adrenal gland", "left adrenal gland"),
        ("gallbladder", "gallbladder"),
        ("esophagus", "esophagus"),
        ("stomach", "stomach"),
        ("duodenum", "duodenum"),
        ("left kidney", "left kidney"),
    ),
    asset_note="13 abdominal organs on CT. Weights use CC BY-NC-SA 4.0.",
    checkpoint_label="FLARE 2022 abdominal organs CT",
    channel_label="Abdominal CT (HU)",
    label="nnU-Net FLARE 2022 abdominal CT",
    summary="13 abdominal organs and major vessels on abdominal CT.",
    image={"modality": "CT", "units": "HU"},
    example="abdomen_ct.nii.gz", peak_memory_gb=4.2,
)

# HaN-Seg CT segments 30 head and neck radiotherapy organs at risk on CT.
hanseg_ct = HubModel(
    "nnunet-hanseg-ct", "Dataset702_HanSeg_ct", "CT",
    foreground=(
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
    label="nnU-Net HaN-Seg head and neck OARs CT",
    summary="30 head and neck radiotherapy organs at risk on CT.",
    image={"modality": "CT", "units": "HU"},
    example="head_neck_ct.nii.gz", peak_memory_gb=2.3,
    trained_axes="LPS",
)

# MSD HepaticVessel segments hepatic vessels (1) and tumors (2) on portal venous CT.
hepaticvessel = HubModel(
    "nnunet-hepaticvessel", "Dataset008_HepaticVessel", "CT",
    foreground=(("Vessel", "hepatic vessel"), ("Tumour", "liver tumor")),
    asset_note="Hepatic vessels share one label. Weights use CC BY-SA 4.0.",
    channel_label="Portal venous CT (HU)",
    label="nnU-Net MSD HepaticVessel",
    summary="Hepatic vessels (one combined class) and liver tumors on portal venous CT.",
    image={"modality": "CT", "units": "HU", "phase": "portal_venous", "contrast": "enhanced"},
    example="portal_venous.nii.gz", peak_memory_gb=3.31,
)

# ImageCAS segments coronary arteries (1) on coronary CT angiography.
imagecas = HubModel(
    "nnunet-imagecas", "Dataset175_ImageCAS", "CTA",
    foreground=(("coronary artery", "coronary artery"),),
    asset_note="Coronary arterial tree. Weights use CC BY-NC 4.0.",
    checkpoint_label="ImageCAS coronary arteries",
    channel_label="Coronary CT angiography (HU)",
    label="nnU-Net ImageCAS coronary CTA",
    summary="Coronary arterial tree segmentation on coronary CT angiography.",
    image={"modality": "CT", "units": "HU", "phase": "arterial", "contrast": "enhanced"},
    example="coronary_cta.nii.gz", peak_memory_gb=3.95,
)

# ISLES 2022 segments acute ischemic stroke lesions (1) on co-registered ADC and DWI.
isles2022 = MultiChannelHubModel(
    "nnunet-isles2022", "Dataset059_ISLES2022",
    (("adc", "ADC"), ("dwi", "DWI")),
    foreground=(("lesion", "ischemic stroke lesion"),),
    asset_note="Co-registered ADC and DWI brain MRI. Weights use CC BY 4.0.",
    checkpoint_label="ISLES 2022 ischemic stroke MRI",
    label="nnU-Net ISLES 2022 stroke MRI",
    summary="Ischemic stroke lesion segmentation on co-registered ADC and DWI brain MRI.",
    images={
        "adc": {"modality": "MRI", "sequence": "adc"},
        "dwi": {"modality": "MRI", "sequence": "diffusion"},
    },
    examples={"adc": "adc.nii.gz", "dwi": "dwi.nii.gz"}, peak_memory_gb=2.39,
)

# KiPA22 segments renal vein (1), kidney (2), renal artery (3) and tumor (4) on CTA.
kipa2022 = HubModel(
    "nnunet-kipa2022", "Dataset104_kipa22", "CTA",
    foreground=(
        ("renal vein", "renal vein"),
        ("kidney", "kidney"),
        ("renal artery", "renal artery"),
        ("tumor", "kidney tumor"),
    ),
    asset_note=(
        "Single-phase CTA renal vein, kidney, renal artery and tumor. Weights use CC BY-NC "
        "4.0."
    ),
    checkpoint_label="KiPA22 renal vessels, kidney and tumor",
    channel_label="Renal CT angiography (HU)",
    label="nnU-Net KiPA22",
    summary="Renal veins, kidneys, renal arteries and renal tumors on single-phase CTA.",
    image={"modality": "CT", "units": "HU", "phase": "arterial", "contrast": "enhanced"},
    example="renal_cta.nii.gz", peak_memory_gb=3.14,
)

# KiTS19 segments kidneys and renal tumors on contrast-enhanced CT.
kits2019 = HubModel(
    "nnunet-kits2019", "Dataset064_KiTS_labelsFixed", "CT",
    foreground=(
        ("Kidney", "kidney"),
        ("Tumor", "tumor"),
    ),
    asset_note="Kidneys and renal tumors on abdominal CT. Weights use CC BY-NC-SA 4.0.",
    channel_label="Contrast abdominal CT (HU)",
    label="nnU-Net KiTS19 kidney and tumor CT",
    summary="Kidneys and renal tumors on contrast-enhanced abdominal CT.",
    image={"modality": "CT", "units": "HU"},
    example="abdomen_ct.nii.gz", peak_memory_gb=3.71,
)

# KiTS21 segments kidneys, renal tumors and cysts on contrast-enhanced CT.
kits2021 = HubModel(
    "nnunet-kits2021", "Dataset135_KiTS2021", "CT",
    foreground=(
        ("kidney", "kidney"),
        ("tumor", "kidney tumor"),
        ("cyst", "kidney cyst"),
    ),
    asset_note="Kidneys, renal tumors and cysts on abdominal CT. Weights use CC BY-NC-SA 4.0.",
    checkpoint_label="KiTS21 kidney, tumor and cyst CT",
    channel_label="Contrast abdominal CT (HU)",
    label="nnU-Net KiTS21 renal CT",
    summary="Kidneys, renal tumors and cysts on contrast-enhanced abdominal CT.",
    image={"modality": "CT", "units": "HU"},
    example="abdomen_ct.nii.gz", peak_memory_gb=3.74,
)

# KiTS23 segments kidney (1), tumor (2) and cyst (3) on contrast-enhanced CT.
kits2023 = HubModel(
    "nnunet-kits2023", "Dataset220_KiTS2023", "CT",
    dataset_labels={"background": 0, "kidney": [1, 2, 3], "masses": [2, 3], "tumor": 2},
    regions_class_order=(1, 3, 2),
    declared_labels=((1, "kidney"), (2, "kidney tumor"), (3, "kidney cyst")),
    asset_note=(
        "Region-based model separating kidney (1), tumor (2) and cyst (3). Weights use CC "
        "BY-NC-SA 4.0."
    ),
    checkpoint_label="KiTS23 kidney, tumor and cyst",
    channel_label="Contrast-enhanced abdominal CT (HU)",
    label="nnU-Net KiTS23",
    summary="Kidneys, renal tumors and renal cysts on contrast-enhanced abdominal CT.",
    image={"modality": "CT", "units": "HU", "contrast": "enhanced"},
    example="kidney_ct.nii.gz", peak_memory_gb=4.05,
)

# LIDC-IDRI segments lung nodules (1) on chest CT.
lidc_idri = HubModel(
    "nnunet-lidc-idri", "Dataset237_LIDC", "CT",
    foreground=(("nodule", "lung nodule"),),
    ignore_label=2,
    asset_note="Lung nodules (>= 3 mm). Weights use CC BY 3.0.",
    channel_label="Chest CT (HU)",
    label="nnU-Net LIDC-IDRI lung nodules",
    summary="3D lung nodule segmentation (>= 3 mm) on chest CT.",
    image={"modality": "CT", "units": "HU"},
    example="chest_ct.nii.gz", peak_memory_gb=3.69,
)

# LLD-MMRI segments focal liver lesions (1) on single-phase abdominal MRI.
lld_mmri = HubModel(
    "nnunet-lld-mmri", "Dataset167_LLD_MMRI", "MRI",
    foreground=(("lesion", "liver lesion"),),
    asset_note="Focal liver lesion segmentation on single-phase MRI. Weights use CC BY-NC 4.0.",
    checkpoint_label="LLD-MMRI focal liver lesions",
    channel_label="Abdominal liver MRI",
    label="nnU-Net LLD-MMRI liver lesions",
    summary="Focal liver lesion segmentation on single-phase abdominal MRI.",
    image={"modality": "MRI"},
    example="liver_mri.nii.gz", peak_memory_gb=4.35,
)

# MAMA-MIA segments breast tumors (1) on three-phase breast DCE-MRI.
mama_mia = MultiChannelHubModel(
    "nnunet-mama-mia", "Dataset094_MAMA_MIA",
    (("baseline", "MRI baseline"), ("post1", "MRI after CE"), ("post2", "MRI after CE 2")),
    foreground=(("lesion", "breast tumor"),),
    asset_note="Three co-registered breast DCE-MRI phases. Weights use CC BY-NC 4.0.",
    checkpoint_label="MAMA-MIA breast DCE-MRI tumor",
    channel_labels={
        "baseline": "Pre-contrast T1",
        "post1": "Post-contrast T1 phase 1",
        "post2": "Post-contrast T1 phase 2",
    },
    label="nnU-Net MAMA-MIA breast DCE-MRI",
    summary="Breast tumor segmentation on co-registered pre- and post-contrast DCE-MRI phases.",
    images={
        "baseline": {"modality": "MRI", "sequence": "t1", "contrast": "noncontrast"},
        "post1": {"modality": "MRI", "sequence": "t1ce", "contrast": "enhanced"},
        "post2": {"modality": "MRI", "sequence": "t1ce", "contrast": "enhanced"},
    },
    examples={"baseline": "pre.nii.gz", "post1": "post1.nii.gz", "post2": "post2.nii.gz"},
    peak_memory_gb=4.71,
)

# M&Ms segments LV blood pool (1), LV myocardium (2) and RV (3) on cardiac cine MRI.
mnms = HubModel(
    "nnunet-mnms", "Dataset101_MnMs1_SA", "ssfp",
    foreground=(
        ("LVBP", "left ventricle blood pool"),
        ("LVM", "left ventricle myocardium"),
        ("RV", "right ventricle"),
    ),
    asset_note=(
        "Left ventricle cavity, myocardium and right ventricle. Weights use CC BY-NC 4.0 "
        "(research use only)."
    ),
    checkpoint_label="M&Ms cardiac cine MRI",
    channel_label="Short-axis cine cardiac MRI",
    label="nnU-Net M&Ms cardiac MRI",
    summary="Left ventricle cavity, myocardium and right ventricle on short-axis cine MRI.",
    image={"modality": "MRI"},
    example="cardiac_cine.nii.gz", peak_memory_gb=3.47,
)

# MouseTumorCT segments preclinical mouse tumors on micro-CT.
mouse_tumor_ct = HubModel(
    "nnunet-mouse-tumor-ct", "Dataset081_MouseTumorCT", "CT",
    foreground=(("tumor", "mouse tumor"),),
    asset_note="Preclinical mouse tumor segmentation on micro-CT. Weights use CC BY 4.0.",
    checkpoint_label="MouseTumorCT preclinical micro-CT",
    channel_label="Preclinical micro-CT (HU)",
    label="nnU-Net MouseTumorCT micro-CT",
    summary="Preclinical mouse tumor segmentation on micro-CT.",
    image={"modality": "CT", "units": "HU"},
    example="mouse_microct.nii.gz", peak_memory_gb=1.89,
)

# MRBrainS18 segments 10 brain tissue and pathology classes on three-sequence MRI.
mrbrains2018 = MultiChannelHubModel(
    "nnunet-mrbrains2018", "Dataset105_mrbrains18",
    (("flair", "FLAIR"), ("ir", "reg_IR"), ("t1", "reg_T1")),
    foreground=(
        ("cortical_gray_matter", "cortical gray matter"),
        ("basal_ganglia", "basal ganglia"),
        ("white_matter", "white matter"),
        ("white_matter_lesions", "white matter lesions"),
        ("cerebrospinal_fluid", "cerebrospinal fluid"),
        ("ventricles", "ventricles"),
        ("cerebellum", "cerebellum"),
        ("brain_stem", "brain stem"),
        ("infarction", "infarction"),
        ("other", "other"),
    ),
    asset_note=(
        "10 brain tissue, white matter lesion and infarction classes on MRI. Weights use CC "
        "BY-NC 4.0."
    ),
    channel_labels={
        "ir": "IR",
        "t1": "T1",
    },
    label="nnU-Net MRBrainS18 brain tissue MRI",
    summary="10 brain tissue, CSF, white matter lesion and infarction classes on MRI.",
    images={
        "flair": {"modality": "MRI", "sequence": "flair"},
        "ir": {"modality": "MRI"},
        "t1": {"modality": "MRI", "sequence": "t1"},
    },
    examples={"flair": "flair.nii.gz", "ir": "ir.nii.gz", "t1": "t1.nii.gz"}, peak_memory_gb=3.91,
)

# MRE-Bowel segments 10 gastrointestinal tract structures on MR enterography.
mre_bowel = HubModel(
    "nnunet-mre-bowel", "Dataset146_MRE_Bowel", "MRE",
    foreground=(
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
    label="nnU-Net MRE Bowel",
    summary="10 gastrointestinal tract structures on MR enterography.",
    image={"modality": "MRI"},
    example="mre.nii.gz", peak_memory_gb=3.09,
)

# MSD BrainTumour segments edema, non-enhancing and enhancing tumor on brain MRI.
msd_braintumour = MultiChannelHubModel(
    "nnunet-msd-braintumour", "Dataset001_BrainTumour",
    (("flair", "FLAIR"), ("t1", "T1w"), ("t1ce", "t1gd"), ("t2", "T2w")),
    foreground=(
        ("edema", "edema"),
        ("non-enhancing tumor", "non-enhancing tumor"),
        ("enhancing tumour", "enhancing tumor"),
    ),
    asset_note=(
        "Edema, non-enhancing and enhancing brain tumor on four-sequence MRI. Weights use "
        "CC BY-SA 4.0."
    ),
    channel_labels={
        "t1": "T1",
        "t1ce": "T1ce",
        "t2": "T2",
    },
    label="nnU-Net MSD BrainTumour MRI",
    summary="Brain tumor edema, non-enhancing and enhancing tumor on four-sequence MRI.",
    images={
        "flair": {"modality": "MRI", "sequence": "flair"},
        "t1": {"modality": "MRI", "sequence": "t1"},
        "t1ce": {"modality": "MRI", "sequence": "t1ce", "contrast": "enhanced"},
        "t2": {"modality": "MRI", "sequence": "t2"},
    },
    examples={"flair": "flair.nii.gz", "t1": "t1.nii.gz", "t1ce": "t1ce.nii.gz", "t2": "t2.nii.gz"},
    peak_memory_gb=2.56,
)

# MSD Colon segments primary colon cancer (1) on abdominal CT.
msd_colon = HubModel(
    "nnunet-msd-colon", "Dataset010_Colon", "CT",
    foreground=(("colon cancer primaries", "primary colon cancer"),),
    asset_note="Primary colon cancer segmentation. Weights use CC BY-SA 4.0.",
    checkpoint_label="MSD Colon primary tumor",
    channel_label="Abdominal CT (HU)",
    label="nnU-Net MSD Colon",
    summary="Primary colon cancer segmentation on abdominal CT.",
    image={"modality": "CT", "units": "HU"},
    example="abdomen_ct.nii.gz", peak_memory_gb=4.31,
)

# MSD Heart segments the left atrium on cardiac MRI.
msd_heart = HubModel(
    "nnunet-msd-heart", "Dataset002_Heart", "MRI",
    foreground=(("left atrium", "left atrium"),),
    asset_note="Left atrium segmentation on cardiac MRI. Weights use CC BY-SA 4.0.",
    channel_label="Cardiac MRI",
    label="nnU-Net MSD Heart left atrium MRI",
    summary="Left atrium segmentation on cardiac MRI.",
    image={"modality": "MRI"},
    example="cardiac_mri.nii.gz", peak_memory_gb=2.13,
)

# MSD Hippocampus segments anterior (1) and posterior (2) hippocampus on brain MRI.
msd_hippocampus = HubModel(
    "nnunet-msd-hippocampus", "Dataset004_Hippocampus", "MRI",
    foreground=(("Anterior", "anterior hippocampus"), ("Posterior", "posterior hippocampus")),
    asset_note="Anterior and posterior hippocampus on brain MRI. Weights use CC BY-SA 4.0.",
    checkpoint_label="MSD Hippocampus MRI",
    channel_label="Brain MRI",
    label="nnU-Net MSD Hippocampus",
    summary="Anterior and posterior hippocampus segmentation on brain MRI.",
    image={"modality": "MRI"},
    example="hippocampus_mri.nii.gz", peak_memory_gb=0.82,
)

# MSD Lung segments non-small cell lung cancer tumors (1) on chest CT.
msd_lung = HubModel(
    "nnunet-msd-lung", "Dataset006_Lung", "CT",
    foreground=(("cancer", "lung tumor"),),
    asset_note="Non-small cell lung cancer tumor. Weights use CC BY-SA 4.0.",
    checkpoint_label="MSD Lung NSCLC tumor",
    channel_label="Chest CT (HU)",
    label="nnU-Net MSD Lung",
    summary="Non-small cell lung cancer tumor segmentation on chest CT.",
    image={"modality": "CT", "units": "HU"},
    example="chest_ct.nii.gz", peak_memory_gb=2.03,
)

# MSD Prostate segments peripheral (1) and transition (2) zones on T2 and ADC MRI.
msd_prostate = MultiChannelHubModel(
    "nnunet-msd-prostate", "Dataset005_Prostate",
    (("t2", "T2"), ("adc", "ADC")),
    foreground=(("PZ", "prostate peripheral zone"), ("TZ", "prostate transition zone")),
    asset_note=(
        "Peripheral and transition zones on co-registered T2 and ADC MRI. Weights use CC "
        "BY-SA 4.0."
    ),
    checkpoint_label="MSD Prostate zones T2+ADC MRI",
    label="nnU-Net MSD Prostate",
    summary="Prostate peripheral and transition zones on co-registered T2 and ADC MRI.",
    images={
        "t2": {"modality": "MRI", "sequence": "t2"},
        "adc": {"modality": "MRI", "sequence": "adc"},
    },
    examples={"t2": "t2.nii.gz", "adc": "adc.nii.gz"}, peak_memory_gb=3.05,
)

# MSD Spleen segments the spleen on portal venous abdominal CT.
msd_spleen = HubModel(
    "nnunet-msd-spleen", "Dataset009_Spleen", "CT",
    foreground=(("spleen", "spleen"),),
    asset_note="Spleen segmentation on abdominal CT. Weights use CC BY-SA 4.0.",
    channel_label="Abdominal CT (HU)",
    label="nnU-Net MSD Spleen CT",
    summary="Spleen segmentation on abdominal CT.",
    image={"modality": "CT", "units": "HU"},
    example="abdomen_ct.nii.gz", peak_memory_gb=4.51,
)

# NCI-ISBI 2013 segments prostate peripheral zone (1) and central gland (2) on T2 MRI.
nci_isbi2013 = HubModel(
    "nnunet-nci-isbi2013", "Dataset083_NCI-ISBI_prostate", "T2",
    foreground=(
        ("peripheral zone", "prostate peripheral zone"),
        ("central gland", "prostate central gland"),
    ),
    asset_note="Peripheral zone and central gland on T2 MRI. Weights use CC BY 3.0.",
    checkpoint_label="NCI-ISBI 2013 prostate zones T2 MRI",
    channel_label="T2-weighted prostate MRI",
    label="nnU-Net NCI-ISBI prostate MRI",
    summary="Prostate peripheral zone and central gland segmentation on T2-weighted MRI.",
    image={"modality": "MRI", "sequence": "t2"},
    example="prostate_t2.nii.gz", peak_memory_gb=3.44,
)

# NIH Pancreas-CT segments the pancreas on contrast-enhanced abdominal CT.
nih_pancreas_ct = HubModel(
    "nnunet-nih-pancreas-ct", "Dataset062_NIHPancreas", "CT",
    foreground=(("pancreas", "pancreas"),),
    asset_note="Pancreas segmentation on abdominal CT. Weights use CC BY 3.0.",
    channel_label="Abdominal CT (HU)",
    label="nnU-Net NIH Pancreas CT",
    summary="Pancreas segmentation on abdominal CT.",
    image={"modality": "CT", "units": "HU"},
    example="abdomen_ct.nii.gz", peak_memory_gb=4.02,
)

# NSCLC-Radiomics segments non-small cell lung cancer gross tumor volume on CT.
nsclc_radiomics = HubModel(
    "nnunet-nsclc-radiomics", "Dataset874_NSCLC_Radiomics", "CT",
    foreground=(("non-small cell lung cancer", "non-small cell lung cancer"),),
    asset_note=(
        "Non-small cell lung cancer tumor segmentation on chest CT. Weights use CC BY-NC "
        "4.0."
    ),
    channel_label="Chest CT (HU)",
    label="nnU-Net NSCLC-Radiomics lung cancer CT",
    summary="Non-small cell lung cancer gross tumor volume on chest CT.",
    image={"modality": "CT", "units": "HU"},
    example="chest_ct.nii.gz", peak_memory_gb=3.72,
)

# PANORAMA segments PDAC, peripancreatic vessels, pancreas and ducts on contrast CT.
panorama = HubModel(
    "nnunet-panorama", "Dataset147_PANORAMA", "CT",
    foreground=(
        ("PDAC lesion", "pancreatic ductal adenocarcinoma"),
        ("Veins", "peripancreatic veins"),
        ("Arteries", "peripancreatic arteries"),
        ("Pancreas parenchyma", "pancreas"),
        ("Pancreatic duct", "pancreatic duct"),
        ("Common bile duct", "common bile duct"),
    ),
    asset_note=(
        "PDAC, veins, arteries, pancreas parenchyma, pancreatic duct and common bile duct. "
        "Weights use CC BY-NC-SA 4.0."
    ),
    checkpoint_label="PANORAMA pancreatic cancer, ducts and vessels",
    channel_label="Contrast-enhanced abdominal CT (HU)",
    label="nnU-Net PANORAMA",
    summary="PDAC lesion, peripancreatic veins and arteries, pancreas and ducts on contrast CT.",
    image={"modality": "CT", "units": "HU", "contrast": "enhanced"},
    example="abdomen_ct.nii.gz", peak_memory_gb=2.66,
)

# PARSE22 segments pulmonary arteries (1) on CT pulmonary angiography.
parse2022 = HubModel(
    "nnunet-parse2022", "Dataset110_Parse22", "CT",
    foreground=(("pulmonary artery", "pulmonary artery"),),
    asset_note="Pulmonary arterial tree. Weights use CC BY-NC 4.0.",
    checkpoint_label="PARSE22 pulmonary arteries",
    channel_label="CT pulmonary angiography (HU)",
    label="nnU-Net PARSE22",
    summary="Pulmonary arterial tree segmentation on CT pulmonary angiography.",
    image={"modality": "CT", "units": "HU", "phase": "arterial", "contrast": "enhanced"},
    example="ctpa.nii.gz", peak_memory_gb=2.24,
)

# PDDCA segments nine head and neck radiotherapy organs at risk on CT.
pddca = HubModel(
    "nnunet-pddca", "Dataset111_PDDCA", "CT",
    foreground=(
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
    label="nnU-Net PDDCA head and neck OARs",
    summary="Nine head and neck radiotherapy organs at risk on CT.",
    image={"modality": "CT", "units": "HU"},
    example="head_neck_ct.nii.gz", peak_memory_gb=2.84,
    trained_axes="RAS",
)

# PROMISE12 segments the prostate gland on T2-weighted pelvic MRI.
promise12 = HubModel(
    "nnunet-promise12", "Dataset024_Promise", "MRI",
    foreground=(("prostate", "prostate"),),
    asset_note=(
        "Prostate gland segmentation on T2-weighted pelvic MRI. Weights use CC BY-NC 4.0."
    ),
    checkpoint_label="PROMISE12 prostate T2 MRI",
    channel_label="T2-weighted prostate MRI",
    label="nnU-Net PROMISE12 prostate MRI",
    summary="Whole prostate gland segmentation on T2-weighted pelvic MRI.",
    image={"modality": "MRI", "sequence": "t2"},
    example="prostate_t2.nii.gz", peak_memory_gb=4.26,
)

# RibFrac segments rib fractures (1) on chest CT.
ribfrac = HubModel(
    "nnunet-ribfrac", "Dataset015_RibFrac", "CT",
    foreground=(("rib fracture", "rib fracture"),),
    asset_note="Rib fracture segmentation. Weights use CC BY-NC 4.0.",
    channel_label="Chest CT (HU)",
    label="nnU-Net RibFrac rib fractures",
    summary="Rib fracture segmentation on chest CT.",
    image={"modality": "CT", "units": "HU"},
    example="chest_ct.nii.gz", peak_memory_gb=3.24,
)

# SegTHOR segments esophagus, heart, trachea and aorta on thoracic CT.
segthor = HubModel(
    "nnunet-segthor", "Dataset055_SegTHOR", "CT",
    foreground=(
        ("esophagus", "esophagus"),
        ("heart", "heart"),
        ("trachea", "trachea"),
        ("aorta", "aorta"),
    ),
    asset_note=(
        "Esophagus, heart, trachea and aorta organs at risk on chest CT. Weights use CC "
        "BY-NC 4.0."
    ),
    channel_label="Chest CT (HU)",
    label="nnU-Net SegTHOR thoracic OARs CT",
    summary="Esophagus, heart, trachea and aorta radiotherapy OARs on chest CT.",
    image={"modality": "CT", "units": "HU"},
    example="chest_ct.nii.gz", peak_memory_gb=3.0,
)

# Soft-tissue sarcoma segments peritumoral edema (1) and tumor mass (2) on MRI.
soft_tissue_sarcoma = HubModel(
    "nnunet-soft-tissue-sarcoma", "Dataset115_soft-tissue-sarcoma-mr", "MR",
    foreground=(("edema", "peritumoral edema"), ("mass", "soft-tissue sarcoma mass")),
    asset_note=(
        "Extremity sarcoma peritumoral edema and tumor mass on MRI. Weights use CC BY 3.0."
    ),
    checkpoint_label="Soft-tissue sarcoma MRI",
    channel_label="Extremity MRI",
    label="nnU-Net soft-tissue sarcoma MRI",
    summary="Extremity soft-tissue sarcoma mass and peritumoral edema on MRI.",
    image={"modality": "MRI"},
    example="extremity_mri.nii.gz", peak_memory_gb=1.39,
)

# SPIDER segments lumbar vertebrae (1-9), spinal canal (10) and discs (11-19) on MRI.
spider = HubModel(
    "nnunet-spider", "Dataset116_spider", "MR",
    foreground=(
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
    label="nnU-Net SPIDER lumbar spine MRI",
    summary="Lumbar vertebrae, intervertebral discs and spinal canal on sagittal spine MRI.",
    image={"modality": "MRI"},
    example="lumbar_mri.nii.gz", peak_memory_gb=4.80,
)

# TOM500 segments nine orbital structures on T2-weighted MRI.
tom500 = HubModel(
    "nnunet-tom500", "Dataset152_TOM500", "T2w",
    foreground=(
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
    label="nnU-Net TOM500 orbital MRI",
    summary="Nine orbital muscles, optic nerve, fat, lacrimal gland and eyeball on T2w MRI.",
    image={"modality": "MRI", "sequence": "t2"},
    example="orbit_t2.nii.gz", peak_memory_gb=2.89,
)

# ToothFairy2 segments 42 dental and maxillofacial structures on cone-beam CT.
toothfairy2 = HubModel(
    "nnunet-toothfairy2", "Dataset119_ToothFairy2_All", "CT",
    foreground=(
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
    label="nnU-Net ToothFairy2 dental CBCT",
    summary="42 jaw, sinus, alveolar canal, restoration and tooth structures on CBCT.",
    image={"modality": "CT", "units": "HU"},
    example="dental_cbct.nii.gz", peak_memory_gb=4.77,
    trained_axes="RAS",
)

# ToothFairy3 segments 77 jaw, sinus, canal, tooth and pulp structures on CBCT.
toothfairy3 = HubModel(
    "nnunet-toothfairy3", "Dataset192_ToothFairy3", "CBCT",
    foreground=(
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
        ("Left Mandibular Incisive Canal", "left mandibular incisive canal"),
        ("Right Mandibular Incisive Canal", "right mandibular incisive canal"),
        ("Lingual Canal", "lingual canal"),
        ("Upper Right Central Incisor Pulp", "upper right central incisor pulp"),
        ("Upper Right Lateral Incisor Pulp", "upper right lateral incisor pulp"),
        ("Upper Right Canine Pulp", "upper right canine pulp"),
        ("Upper Right First Premolar Pulp", "upper right first premolar pulp"),
        ("Upper Right Second Premolar Pulp", "upper right second premolar pulp"),
        ("Upper Right First Molar Pulp", "upper right first molar pulp"),
        ("Upper Right Second Molar Pulp", "upper right second molar pulp"),
        ("Upper Right Third Molar (Wisdom Tooth) Pulp", "upper right third molar pulp"),
        ("Upper Left Central Incisor Pulp", "upper left central incisor pulp"),
        ("Upper Left Lateral Incisor Pulp", "upper left lateral incisor pulp"),
        ("Upper Left Canine Pulp", "upper left canine pulp"),
        ("Upper Left First Premolar Pulp", "upper left first premolar pulp"),
        ("Upper Left Second Premolar Pulp", "upper left second premolar pulp"),
        ("Upper Left First Molar Pulp", "upper left first molar pulp"),
        ("Upper Left Second Molar Pulp", "upper left second molar pulp"),
        ("Upper Left Third Molar (Wisdom Tooth) Pulp", "upper left third molar pulp"),
        ("Lower Left Central Incisor Pulp", "lower left central incisor pulp"),
        ("Lower Left Lateral Incisor Pulp", "lower left lateral incisor pulp"),
        ("Lower Left Canine Pulp", "lower left canine pulp"),
        ("Lower Left First Premolar Pulp", "lower left first premolar pulp"),
        ("Lower Left Second Premolar Pulp", "lower left second premolar pulp"),
        ("Lower Left First Molar Pulp", "lower left first molar pulp"),
        ("Lower Left Second Molar Pulp", "lower left second molar pulp"),
        ("Lower Left Third Molar (Wisdom Tooth) Pulp", "lower left third molar pulp"),
        ("Lower Right Central Incisor Pulp", "lower right central incisor pulp"),
        ("Lower Right Lateral Incisor Pulp", "lower right lateral incisor pulp"),
        ("Lower Right Canine Pulp", "lower right canine pulp"),
        ("Lower Right First Premolar Pulp", "lower right first premolar pulp"),
        ("Lower Right Second Premolar Pulp", "lower right second premolar pulp"),
        ("Lower Right First Molar Pulp", "lower right first molar pulp"),
        ("Lower Right Second Molar Pulp", "lower right second molar pulp"),
        ("Lower Right Third Molar (Wisdom Tooth) Pulp", "lower right third molar pulp"),
    ),
    asset_note=(
        "77 maxillofacial, tooth and dental pulp structures on CBCT. Weights use CC "
        "BY-NC-SA 4.0."
    ),
    channel_label="Dental cone-beam CT (HU)",
    label="nnU-Net ToothFairy3 dental CBCT",
    summary="77 jaw, sinus, canal, restoration, tooth and dental pulp structures on CBCT.",
    image={"modality": "CT", "units": "HU"},
    example="dental_cbct.nii.gz", peak_memory_gb=6.96,
    trained_axes="RAS",
)

# TopCoW24 segments 13 Circle of Willis vessel labels on brain CTA or MRA.
topcow2024 = HubModel(
    "nnunet-topcow2024", "Dataset244_TopCoW24", "MRA/CTA",
    foreground=(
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
    label="nnU-Net TopCoW24",
    summary="13 Circle of Willis cerebral artery segments on brain CTA or MRA.",
    image={"modality": "CT", "units": "HU", "phase": "arterial", "contrast": "enhanced"},
    extra_images=({"modality": "MRI"},),
    example="brain_cta.nii.gz", peak_memory_gb=3.18,
    trained_axes="LPS",
)

# TriALS 2025 Task 3 segments liver lesions (1) and liver (2) across CT phases.
trials2025_task3 = HubModel(
    "nnunet-trials2025-task3", "Dataset372_TriALS_Task3_all_phases", "CT",
    foreground=(("lesion", "liver lesion"), ("liver", "liver")),
    asset_note="Liver and liver lesion segmentation across CT phases. Weights use CC BY-NC 4.0.",
    checkpoint_label="TriALS 2025 multi-phase CT liver lesions",
    channel_label="Abdominal CT (HU)",
    label="nnU-Net TriALS 2025 liver lesions CT",
    summary="Liver and liver lesion segmentation across noncontrast and contrast CT phases.",
    image={"modality": "CT", "units": "HU"},
    example="liver_ct.nii.gz", peak_memory_gb=3.07,
)

# UPENN-GBM segments glioblastoma subregions on four-sequence unstripped MRI.
upenn_gbm = MultiChannelHubModel(
    "nnunet-upenn-gbm", "Dataset122_UPENN-GBM_unstripped",
    (("flair", "FLAIR"), ("t1", "T1"), ("t1ce", "T1GD"), ("t2", "T2")),
    foreground=(
        ("necrotic_tumor", "necrotic tumor"),
        ("edema", "edema"),
        ("enhancing_tumor", "enhancing tumor"),
    ),
    asset_note=(
        "Glioblastoma necrotic, edema and enhancing subregions on unstripped MRI. Weights "
        "use CC BY 4.0."
    ),
    label="nnU-Net UPENN-GBM glioblastoma MRI",
    summary="Glioblastoma necrotic, edema and enhancing tumor subregions on four-sequence MRI.",
    images={
        "flair": {"modality": "MRI", "sequence": "flair"},
        "t1": {"modality": "MRI", "sequence": "t1"},
        "t1ce": {"modality": "MRI", "sequence": "t1ce", "contrast": "enhanced"},
        "t2": {"modality": "MRI", "sequence": "t2"},
    },
    examples={"flair": "flair.nii.gz", "t1": "t1.nii.gz", "t1ce": "t1ce.nii.gz", "t2": "t2.nii.gz"},
    peak_memory_gb=1.71,
)

# VEELA segments liver (1), hepatic veins (2) and portal veins (3) on portal venous CT.
veela = HubModel(
    "nnunet-veela", "Dataset164_VEELA2025", "CT",
    foreground=(
        ("liver", "liver"),
        ("hepatic vessels", "hepatic vein"),
        ("portal vessels", "portal vein"),
    ),
    asset_note="Separate hepatic and portal veins. Weights use CC BY-NC-SA 4.0.",
    checkpoint_label="VEELA 2025",
    channel_label="Portal venous CT (HU)",
    label="nnU-Net VEELA",
    summary="Liver, hepatic veins and portal veins as separate labels on portal venous CT.",
    image={"modality": "CT", "units": "HU", "phase": "portal_venous", "contrast": "enhanced"},
    example="portal_venous.nii.gz", peak_memory_gb=3.35,
)

# VerSe 2019 segments 25 individual cervical, thoracic and lumbar vertebrae on CT.
verse2019 = HubModel(
    "nnunet-verse2019", "Dataset078_VerSe2019", "CT",
    foreground=(
        ("C1", "vertebra C1"),
        ("C2", "vertebra C2"),
        ("C3", "vertebra C3"),
        ("C4", "vertebra C4"),
        ("C5", "vertebra C5"),
        ("C6", "vertebra C6"),
        ("C7", "vertebra C7"),
        ("T1", "vertebra T1"),
        ("T2", "vertebra T2"),
        ("T3", "vertebra T3"),
        ("T4", "vertebra T4"),
        ("T5", "vertebra T5"),
        ("T6", "vertebra T6"),
        ("T7", "vertebra T7"),
        ("T8", "vertebra T8"),
        ("T9", "vertebra T9"),
        ("T10", "vertebra T10"),
        ("T11", "vertebra T11"),
        ("T12", "vertebra T12"),
        ("L1", "vertebra L1"),
        ("L2", "vertebra L2"),
        ("L3", "vertebra L3"),
        ("L4", "vertebra L4"),
        ("L5", "vertebra L5"),
        ("L6", "vertebra L6"),
    ),
    asset_note="25 individual vertebrae (C1-L6) on spine CT. Weights use CC BY-SA 4.0.",
    channel_label="Spine CT (HU)",
    label="nnU-Net VerSe 2019 vertebrae CT",
    summary="25 individual vertebrae (C1-L6) on spine CT.",
    image={"modality": "CT", "units": "HU"},
    example="spine_ct.nii.gz", peak_memory_gb=3.92,
)

# VerSe 2020 segments 26 vertebrae (C1-L6, T13), sacrum and coccyx on spine CT.
verse2020 = HubModel(
    "nnunet-verse2020", "Dataset079_VerSe2020", "CT",
    foreground=(
        ("C1", "vertebra C1"),
        ("C2", "vertebra C2"),
        ("C3", "vertebra C3"),
        ("C4", "vertebra C4"),
        ("C5", "vertebra C5"),
        ("C6", "vertebra C6"),
        ("C7", "vertebra C7"),
        ("T1", "vertebra T1"),
        ("T2", "vertebra T2"),
        ("T3", "vertebra T3"),
        ("T4", "vertebra T4"),
        ("T5", "vertebra T5"),
        ("T6", "vertebra T6"),
        ("T7", "vertebra T7"),
        ("T8", "vertebra T8"),
        ("T9", "vertebra T9"),
        ("T10", "vertebra T10"),
        ("T11", "vertebra T11"),
        ("T12", "vertebra T12"),
        ("L1", "vertebra L1"),
        ("L2", "vertebra L2"),
        ("L3", "vertebra L3"),
        ("L4", "vertebra L4"),
        ("L5", "vertebra L5"),
        ("L6", "vertebra L6"),
        ("sacrum", "sacrum"),
        ("coccyx", "coccyx"),
        ("T13", "vertebra T13"),
    ),
    asset_note="26 vertebrae, sacrum and coccyx on spine CT. Weights use CC BY-NC-SA 4.0.",
    channel_label="Spine CT (HU)",
    label="nnU-Net VerSe 2020 vertebrae CT",
    summary="26 vertebrae (C1-L6, T13), sacrum and coccyx on spine CT.",
    image={"modality": "CT", "units": "HU"},
    example="spine_ct.nii.gz", peak_memory_gb=4.84,
)

# WMH 2017 segments white matter hyperintensities (1) and other pathologies (2).
wmh2017 = MultiChannelHubModel(
    "nnunet-wmh2017", "Dataset080_WMHSegChallenge",
    (("t1", "T1"), ("flair", "FLAIR")),
    foreground=(
        ("white matter hyperintensities", "white matter hyperintensities"),
        ("other pathologies", "other pathologies"),
    ),
    asset_note=(
        "White matter hyperintensities on co-registered T1 and FLAIR brain MRI. Weights use "
        "CC BY-NC 4.0."
    ),
    checkpoint_label="WMH 2017 white matter hyperintensities MRI",
    label="nnU-Net WMH 2017 white matter hyperintensities",
    summary="White matter hyperintensities and other pathologies on T1 and FLAIR brain MRI.",
    images={
        "t1": {"modality": "MRI", "sequence": "t1"},
        "flair": {"modality": "MRI", "sequence": "flair"},
    },
    examples={"t1": "t1.nii.gz", "flair": "flair.nii.gz"}, peak_memory_gb=2.78,
)

# WORD segments 16 abdominal and pelvic organs on CT.
word = HubModel(
    "nnunet-word", "Dataset654_word", "CT",
    foreground=(
        ("liver", "liver"),
        ("spleen", "spleen"),
        ("left_kidney", "left kidney"),
        ("right_kidney", "right kidney"),
        ("stomach", "stomach"),
        ("gallbladder", "gallbladder"),
        ("esophagus", "esophagus"),
        ("pancreas", "pancreas"),
        ("duodenum", "duodenum"),
        ("colon", "colon"),
        ("intestine", "intestine"),
        ("adrenal", "adrenal"),
        ("rectum", "rectum"),
        ("bladder", "bladder"),
        ("Head_of_femur_L", "left femoral head"),
        ("Head_of_femur_R", "right femoral head"),
    ),
    asset_note="16 abdominal and pelvic organs on CT. Weights use CC BY-NC 4.0.",
    checkpoint_label="WORD abdominal organs CT",
    channel_label="Abdominal CT (HU)",
    label="nnU-Net WORD abdominal CT",
    summary="16 abdominal and pelvic organs including rectum and femoral heads on CT.",
    image={"modality": "CT", "units": "HU"},
    example="abdomen_ct.nii.gz", peak_memory_gb=4.07,
    trained_axes="LPS",
)
