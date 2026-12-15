<div align="center">

# nnU-Net

Train and run nnU-Net models for 3D medical image segmentation.

[![PyPI](https://img.shields.io/pypi/v/nnunet-mlx)](https://pypi.org/project/nnunet-mlx/)
[![Python](https://img.shields.io/pypi/pyversions/nnunet-mlx)](https://pypi.org/project/nnunet-mlx/)
[![Downloads](https://raw.githubusercontent.com/MedMLX/.github/badges/nnunet-mlx.svg)](https://github.com/MedMLX/.github/blob/badges/README.md)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue)](https://github.com/MedMLX/nnunet-mlx/blob/v0.11.0/LICENSE)
[![Apple Silicon](https://img.shields.io/badge/Apple_Silicon-MLX-black?logo=apple)](https://github.com/ml-explore/mlx)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-weights-yellow)](https://huggingface.co/MedMLX/nnunet-liver-mlx)
[![MedMLX](https://img.shields.io/badge/MedMLX-A51C30)](https://github.com/MedMLX/medmlx)

<a href="https://medmlx.org/models/nnunet-mlx/"><img src="https://raw.githubusercontent.com/MedMLX/nnunet-mlx/main/docs/example.png" alt="nnU-Net segmentations of a liver CT and a brain tumor MRI" width="100%"></a>

<sub>Liver CT from [AMOS22](https://zenodo.org/records/7262581) and brain MRI from the [Medical Segmentation Decathlon](http://medicaldecathlon.com/). Image shared under CC BY-SA 4.0.</sub>

[Model guide](https://medmlx.org/models/nnunet-mlx/) · [Liver model weights](https://huggingface.co/MedMLX/nnunet-liver-mlx) · [Original model](https://github.com/MIC-DKFZ/nnUNet)

</div>

| Input | Output |
| :--- | :--- |
| NIfTI channels | Segmentation and optional probabilities |

| Model | Weights download | Peak MLX memory | Measured on |
| :--- | ---: | ---: | :--- |
| `nnunet-liver` | 125 MB | 5.5 GB | 768×768×101 abdominal CT |
| `nnunet-hepaticvessel` | 204 MB | 3.31 GB | 512×512×46 portal venous CT |
| `nnunet-veela` | 204 MB | 3.35 GB | 512×512×46 portal venous CT |
| `nnunet-atlas2023-liver` | 204 MB | 3.16 GB | 320×260×72 contrast-enhanced T1 MRI |
| `nnunet-aortaseg2024` | 127 MB | 4.43 GB | 512×512×99 abdominal CT |
| `nnunet-panorama` | 63 MB | 2.66 GB | 512×512×99 abdominal CT |
| `nnunet-kits2023` | 205 MB | 4.05 GB | 512×512×99 abdominal CT |
| `nnunet-kipa2022` | 204 MB | 3.14 GB | 256×180×50 renal CTA crop |
| `nnunet-topcow2024` | 205 MB | 3.18 GB | 112×112×72 brain ROI MRI |
| `nnunet-parse2022` | 62 MB | 2.24 GB | 240×200×170 chest CT |
| `nnunet-spider` | 283 MB | 4.80 GB | 200×200×32 lumbar MRI slab |
| `nnunet-mnms` | 281 MB | 3.47 GB | 256×256×24 short-axis MRI |
| `nnunet-imagecas` | 205 MB | 3.95 GB | 112×100×88 cardiac CT |
| `nnunet-isles2022` | 33 MB | 2.39 GB | 240×240×155 two-channel brain MRI |
| `nnunet-mama-mia` | 283 MB | 4.71 GB | 256×200×48 three-channel MRI |
| `nnunet-lidc-idri` | 205 MB | 3.69 GB | 240×200×170 chest CT |
| `nnunet-msd-lung` | 62 MB | 2.03 GB | 240×200×170 chest CT |
| `nnunet-atm2022` | 204 MB | 3.46 GB | 240×200×170 chest CT |
| `nnunet-aeropath` | 204 MB | 2.79 GB | 240×200×170 chest CT |
| `nnunet-ribfrac` | 205 MB | 3.24 GB | 240×200×170 chest CT |
| `nnunet-cirrmri600` | 283 MB | 3.69 GB | 320×260×72 abdominal MRI |
| `nnunet-lld-mmri` | 283 MB | 4.35 GB | 320×260×72 abdominal MRI |
| `nnunet-trials2025-task3` | 205 MB | 3.07 GB | 512×512×99 abdominal CT |
| `nnunet-mre-bowel` | 282 MB | 3.09 GB | 320×260×72 abdominal MRI |
| `nnunet-msd-colon` | 283 MB | 4.31 GB | 512×512×99 abdominal CT |
| `nnunet-nci-isbi2013` | 281 MB | 3.44 GB | 256×256×28 pelvic MRI |
| `nnunet-msd-prostate` | 281 MB | 3.05 GB | 256×256×28 two-channel pelvic MRI |
| `nnunet-fedbca` | 281 MB | 3.49 GB | 256×256×28 pelvic MRI |
| `nnunet-cc-tumor-heterogeneity` | 90 MB | 1.54 GB | 256×256×28 pelvic MRI |
| `nnunet-adrenal-acc-ki67` | 205 MB | 3.66 GB | 512×512×99 abdominal CT |
| `nnunet-brain-mets-lung-mri` | 205 MB | 3.55 GB | 240×240×155 two-channel brain MRI |
| `nnunet-brats2024-men-rt` | 205 MB | 3.48 GB | 240×240×155 brain T1ce MRI |
| `nnunet-brats2024-gli` | 204 MB | 2.76 GB | 240×240×155 four-sequence brain MRI |
| `nnunet-brats2024-met` | 62 MB | 1.96 GB | 240×240×155 four-sequence brain MRI |
| `nnunet-wmh2017` | 204 MB | 2.78 GB | 240×240×155 two-channel brain MRI |
| `nnunet-crossmoda2022-cet1` | 283 MB | 4.21 GB | 240×240×155 brain T1ce MRI |
| `nnunet-tom500` | 88 MB | 2.89 GB | 100×80×48 orbital MRI slab |
| `nnunet-toothfairy2` | 205 MB | 4.77 GB | 40×40×18 jaw CT crop (82×82×54 mm) |
| `nnunet-pddca` | 205 MB | 2.84 GB | 120×120×60 head and neck CT crop |
| `nnunet-emidec` | 60 MB | 2.06 GB | 256×256×16 cardiac MRI slab |
| `nnunet-soft-tissue-sarcoma` | 63 MB | 1.39 GB | 192×160×48 MRI slab |
| `nnunet-msd-hippocampus` | 12 MB | 0.82 GB | 64×64×48 hippocampus MRI crop |
| `nnunet-acdc` | 204 MB | 1.71 GB | 256×256×16 cardiac MRI slab |
| `nnunet-aiib2023` | 205 MB | 3.67 GB | 140×120×100 chest CT crop |
| `nnunet-amos2022` | 205 MB | 4.21 GB | 256×256×99 abdominal CT crop |
| `nnunet-atlas2022-stroke` | 205 MB | 3.03 GB | 192×192×128 brain T1 MRI |
| `nnunet-atriaseg2018` | 282 MB | 3.17 GB | 128×128×20 cardiac MRI crop |
| `nnunet-autopet2023` | 205 MB | 3.51 GB | 160×160×100 PET/CT crop |
| `nnunet-brats2024-africa` | 62 MB | 1.88 GB | 192×192×128 four-sequence brain MRI |
| `nnunet-brats2024-goat` | 204 MB | 3.21 GB | 192×192×128 four-sequence brain MRI |
| `nnunet-brats2024-ped` | 204 MB | 2.96 GB | 192×192×128 four-sequence brain MRI |
| `nnunet-btcv` | 204 MB | 3.15 GB | 256×256×99 abdominal CT crop |
| `nnunet-care2025-whs` | 204 MB | 2.96 GB | 112×100×88 cardiac CT |
| `nnunet-chaos-mri` | 204 MB | 2.13 GB | 256×256×72 abdominal MRI |
| `nnunet-covid-19-20` | 203 MB | 3.11 GB | 160×140×120 chest CT crop |
| `nnunet-ctspine1k` | 206 MB | 4.45 GB | 256×256×99 spine CT crop |
| `nnunet-curvas` | 205 MB | 4.01 GB | 256×256×99 abdominal CT crop |
| `nnunet-duke-liver` | 282 MB | 6.04 GB | 256×256×72 abdominal MRI |
| `nnunet-enhance-pet-1-6k-ct` | 219 MB | 9.22 GB | 128×128×96 torso CT crop |
| `nnunet-flare2022` | 283 MB | 4.20 GB | 256×256×99 abdominal CT crop |
| `nnunet-hanseg-ct` | 62 MB | 2.30 GB | 120×120×60 head and neck CT crop |
| `nnunet-kits2019` | 205 MB | 3.71 GB | 256×256×99 abdominal CT crop |
| `nnunet-kits2021` | 205 MB | 3.74 GB | 256×256×99 abdominal CT crop |
| `nnunet-mouse-tumor-ct` | 62 MB | 1.89 GB | 128×128×96 micro-CT crop (0.21 mm) |
| `nnunet-mrbrains2018` | 283 MB | 3.91 GB | 192×192×128 three-sequence brain MRI |
| `nnunet-msd-braintumour` | 63 MB | 2.56 GB | 192×192×128 four-sequence brain MRI |
| `nnunet-msd-heart` | 204 MB | 2.13 GB | 256×256×16 cardiac MRI slab |
| `nnunet-msd-spleen` | 283 MB | 4.51 GB | 256×256×99 abdominal CT crop |
| `nnunet-nih-pancreas-ct` | 283 MB | 4.02 GB | 256×256×99 abdominal CT crop |
| `nnunet-nsclc-radiomics` | 205 MB | 3.72 GB | 160×140×120 chest CT crop |
| `nnunet-promise12` | 283 MB | 4.26 GB | 256×256×28 pelvic MRI |
| `nnunet-segthor` | 204 MB | 3.00 GB | 160×140×120 chest CT crop |
| `nnunet-toothfairy3` | 206 MB | 6.96 GB | 36×36×16 jaw CT crop (73×73×48 mm) |
| `nnunet-upenn-gbm` | 62 MB | 1.71 GB | 192×192×128 four-sequence brain MRI |
| `nnunet-verse2019` | 206 MB | 3.92 GB | 256×256×99 spine CT crop |
| `nnunet-verse2020` | 206 MB | 4.84 GB | 256×256×99 spine CT crop |
| `nnunet-word` | 205 MB | 4.07 GB | 256×256×99 abdominal CT crop |
| `nnunet-pancreas` | 410 MB | 7.2 GB | 768×768×101 abdominal CT |
| `nnunet-brats2021` | 628 MB | 7.4 GB | 240×240×155 four-sequence brain MRI |
| `nnunet-autopet` | 2.0 GB | 4.8 GB | 400×400×284 whole-body PET/CT |
| `siam-v4` | 0.4–20.4 GB (selective) | 13.6 GB | 192×192×160 full-head T1 (11.9 GB tissue cascade; 13.6 GB with `Head` at 0.5 mm) |

## Install

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install "nnunet-mlx>=0.11.0"
```

The DKFZ Hub models and SIAM v4 require the [development version](https://github.com/MedMLX/nnunet-mlx/tree/dev).

## Run

```python
from nnunet_mlx.named_models.liver import run

result = run(image_path="ct.nii.gz", output_dir="out")
print(result["outputs"]["mask"])
```

Without `weights_path`, `run` downloads `MedMLX/nnunet-liver-mlx` into the shared
MedMLX cache on first use; later runs work offline. `medmlx setup nnunet-liver`
downloads it ahead of time, and a model folder passed as `weights_path` uses your own
copy.

### Named models

Each model in `nnunet_mlx.named_models` provides its own `run` function.

| MedMLX model | Module | Inputs | Weights |
| --- | --- | --- | --- |
| `nnunet-liver` | `liver` | `image_path`: CT | [MedMLX/nnunet-liver-mlx](https://huggingface.co/MedMLX/nnunet-liver-mlx) |
| `nnunet-hepaticvessel` | `hepaticvessel` | Portal venous CT in HU | [MSD HepaticVessel](https://huggingface.co/MIC-DKFZ/nnUNet_msd-hepaticvessel) · CC BY-SA 4.0 |
| `nnunet-veela` | `veela` | Portal venous CT in HU | [VEELA](https://huggingface.co/MIC-DKFZ/nnUNet_veela) · CC BY-NC-SA 4.0 |
| `nnunet-atlas2023-liver` | `atlas2023_liver` | Contrast-enhanced T1 liver MRI | [ATLAS 2023](https://huggingface.co/MIC-DKFZ/nnUNet_atlas2023-liver) · CC BY-NC-SA 4.0 |
| `nnunet-aortaseg2024` | `aortaseg2024` | CTA in HU | [AortaSeg24](https://huggingface.co/MIC-DKFZ/nnUNet_aortaseg2024) · CC BY-NC 4.0 |
| `nnunet-panorama` | `panorama` | Contrast-enhanced abdominal CT in HU | [PANORAMA](https://huggingface.co/MIC-DKFZ/nnUNet_panorama) · CC BY-NC-SA 4.0 |
| `nnunet-kits2023` | `kits2023` | Contrast-enhanced abdominal CT in HU | [KiTS23](https://huggingface.co/MIC-DKFZ/nnUNet_kits2023) · CC BY-NC-SA 4.0 |
| `nnunet-kipa2022` | `kipa2022` | Renal CTA in HU | [KiPA22](https://huggingface.co/MIC-DKFZ/nnUNet_kipa2022) · CC BY-NC 4.0 |
| `nnunet-topcow2024` | `topcow2024` | Brain CTA in HU or MRA | [TopCoW24](https://huggingface.co/MIC-DKFZ/nnUNet_topcow2024) · CC BY-NC 4.0 |
| `nnunet-parse2022` | `parse2022` | CT pulmonary angiography in HU | [PARSE22](https://huggingface.co/MIC-DKFZ/nnUNet_parse2022) · CC BY-NC 4.0 |
| `nnunet-spider` | `spider` | Sagittal lumbar spine MRI | [SPIDER](https://huggingface.co/MIC-DKFZ/nnUNet_spider) · CC BY 4.0 |
| `nnunet-mnms` | `mnms` | Short-axis cine cardiac MRI | [M&Ms](https://huggingface.co/MIC-DKFZ/nnUNet_mnms) · CC BY-NC 4.0 |
| `nnunet-imagecas` | `imagecas` | Coronary CTA in HU | [ImageCAS](https://huggingface.co/MIC-DKFZ/nnUNet_imagecas) · CC BY-NC 4.0 |
| `nnunet-isles2022` | `isles2022` | `image_paths={"adc": ..., "dwi": ...}`: co-registered brain MRI | [ISLES 2022](https://huggingface.co/MIC-DKFZ/nnUNet_isles2022) · CC BY 4.0 |
| `nnunet-mama-mia` | `mama_mia` | `image_paths={"baseline": ..., "post1": ..., "post2": ...}`: co-registered breast DCE-MRI | [MAMA-MIA](https://huggingface.co/MIC-DKFZ/nnUNet_mama-mia) · CC BY-NC 4.0 |
| `nnunet-lidc-idri` | `lidc_idri` | Chest CT in HU | [LIDC-IDRI](https://huggingface.co/MIC-DKFZ/nnUNet_lidc-idri) · CC BY 3.0 |
| `nnunet-msd-lung` | `msd_lung` | Chest CT in HU | [MSD Lung](https://huggingface.co/MIC-DKFZ/nnUNet_msd-lung) · CC BY-SA 4.0 |
| `nnunet-atm2022` | `atm2022` | Chest CT in HU | [ATM22](https://huggingface.co/MIC-DKFZ/nnUNet_atm2022) · CC BY-NC 4.0 |
| `nnunet-aeropath` | `aeropath` | Chest CT in HU | [AeroPath](https://huggingface.co/MIC-DKFZ/nnUNet_aeropath) · CC BY 4.0 |
| `nnunet-ribfrac` | `ribfrac` | Chest CT in HU | [RibFrac](https://huggingface.co/MIC-DKFZ/nnUNet_ribfrac) · CC BY-NC 4.0 |
| `nnunet-cirrmri600` | `cirrmri600` | T1 or T2 abdominal MRI | [CirrMRI600+](https://huggingface.co/MIC-DKFZ/nnUNet_cirrmri600) · CC BY 4.0 |
| `nnunet-lld-mmri` | `lld_mmri` | Abdominal MRI | [LLD-MMRI](https://huggingface.co/MIC-DKFZ/nnUNet_lld-mmri) · CC BY-NC 4.0 |
| `nnunet-trials2025-task3` | `trials2025_task3` | Abdominal CT in HU | [TriALS 2025](https://huggingface.co/MIC-DKFZ/nnUNet_trials2025-task3) · CC BY-NC 4.0 |
| `nnunet-mre-bowel` | `mre_bowel` | MR enterography | [MRE-Bowel](https://huggingface.co/MIC-DKFZ/nnUNet_mre-bowel) · CC BY 4.0 |
| `nnunet-msd-colon` | `msd_colon` | Abdominal CT in HU | [MSD Colon](https://huggingface.co/MIC-DKFZ/nnUNet_msd-colon) · CC BY-SA 4.0 |
| `nnunet-nci-isbi2013` | `nci_isbi2013` | T2-weighted prostate MRI | [NCI-ISBI 2013](https://huggingface.co/MIC-DKFZ/nnUNet_nci-isbi2013) · CC BY 3.0 |
| `nnunet-msd-prostate` | `msd_prostate` | `image_paths={"t2": ..., "adc": ...}`: co-registered prostate MRI | [MSD Prostate](https://huggingface.co/MIC-DKFZ/nnUNet_msd-prostate) · CC BY-SA 4.0 |
| `nnunet-fedbca` | `fedbca` | Pelvic MRI | [FedBCa](https://huggingface.co/MIC-DKFZ/nnUNet_fedbca) · CC BY 4.0 |
| `nnunet-cc-tumor-heterogeneity` | `cc_tumor_heterogeneity` | Pelvic MRI | [CC-Tumor-Heterogeneity](https://huggingface.co/MIC-DKFZ/nnUNet_cc-tumor-heterogeneity) · CC BY 4.0 |
| `nnunet-adrenal-acc-ki67` | `adrenal_acc_ki67` | Abdominal CT in HU | [Adrenal-ACC-Ki67](https://huggingface.co/MIC-DKFZ/nnUNet_adrenal-acc-ki67) · CC BY 4.0 |
| `nnunet-brain-mets-lung-mri` | `brain_mets_lung_mri` | `image_paths={"t1ce": ..., "flair": ...}`: co-registered brain MRI | [Brain-Mets-Lung-MRI](https://huggingface.co/MIC-DKFZ/nnUNet_brain-mets-lung-mri) · CC BY 4.0 |
| `nnunet-brats2024-men-rt` | `brats2024_men_rt` | Contrast-enhanced T1 brain MRI | [BraTS 2024 MEN-RT](https://huggingface.co/MIC-DKFZ/nnUNet_brats2024-men-rt) · CC BY-NC 4.0 |
| `nnunet-brats2024-gli` | `brats2024_gli` | `image_paths={"t1": ..., "t1ce": ..., "t2": ..., "flair": ...}`: co-registered brain MRI | [BraTS 2024 GLI](https://huggingface.co/MIC-DKFZ/nnUNet_brats2024-gli) · CC BY-NC 4.0 |
| `nnunet-brats2024-met` | `brats2024_met` | `image_paths={"t1": ..., "t1ce": ..., "t2": ..., "flair": ...}`: co-registered brain MRI | [BraTS 2024 MET](https://huggingface.co/MIC-DKFZ/nnUNet_brats2024-met) · CC BY-NC 4.0 |
| `nnunet-wmh2017` | `wmh2017` | `image_paths={"t1": ..., "flair": ...}`: co-registered brain MRI | [WMH 2017](https://huggingface.co/MIC-DKFZ/nnUNet_wmh2017) · CC BY-NC 4.0 |
| `nnunet-crossmoda2022-cet1` | `crossmoda2022_cet1` | Contrast-enhanced T1 MRI | [crossMoDA 2022](https://huggingface.co/MIC-DKFZ/nnUNet_crossmoda2022-cet1) · CC BY-NC-SA 4.0 |
| `nnunet-tom500` | `tom500` | T2-weighted orbital MRI | [TOM500](https://huggingface.co/MIC-DKFZ/nnUNet_tom500) · CC0 1.0 |
| `nnunet-toothfairy2` | `toothfairy2` | Dental CBCT in HU | [ToothFairy2](https://huggingface.co/MIC-DKFZ/nnUNet_toothfairy2) · CC BY-SA 4.0 |
| `nnunet-pddca` | `pddca` | Head and neck CT in HU | [PDDCA](https://huggingface.co/MIC-DKFZ/nnUNet_pddca) · CC BY-NC 4.0 |
| `nnunet-emidec` | `emidec` | Late gadolinium enhancement cardiac MRI | [EMIDEC](https://huggingface.co/MIC-DKFZ/nnUNet_emidec) · CC BY-NC-SA 4.0 |
| `nnunet-soft-tissue-sarcoma` | `soft_tissue_sarcoma` | Extremity MRI | [Soft-Tissue-Sarcoma](https://huggingface.co/MIC-DKFZ/nnUNet_soft-tissue-sarcoma) · CC BY 3.0 |
| `nnunet-msd-hippocampus` | `msd_hippocampus` | Brain MRI | [MSD Hippocampus](https://huggingface.co/MIC-DKFZ/nnUNet_msd-hippocampus) · CC BY-SA 4.0 |
| `nnunet-acdc` | `acdc` | Short-axis cine cardiac MRI | [ACDC](https://huggingface.co/MIC-DKFZ/nnUNet_acdc) · CC BY-NC-SA 4.0 |
| `nnunet-aiib2023` | `aiib2023` | Chest CT in HU | [AIIB23](https://huggingface.co/MIC-DKFZ/nnUNet_aiib2023) · CC BY-NC-ND 4.0 |
| `nnunet-amos2022` | `amos2022` | Abdominal CT in HU or MRI | [AMOS 2022](https://huggingface.co/MIC-DKFZ/nnUNet_amos2022) · CC BY 4.0 |
| `nnunet-atlas2022-stroke` | `atlas2022_stroke` | T1-weighted brain MRI | [ATLAS 2022](https://huggingface.co/MIC-DKFZ/nnUNet_atlas2022-stroke) · CC BY-NC 4.0 |
| `nnunet-atriaseg2018` | `atriaseg2018` | Cardiac LGE MRI | [AtriaSeg 2018](https://huggingface.co/MIC-DKFZ/nnUNet_atriaseg2018) · CC BY-NC 4.0 |
| `nnunet-autopet2023` | `autopet2023` | `image_paths={"ct": ..., "pet": ...}`: co-registered CT and SUV PET | [AutoPET II 2023](https://huggingface.co/MIC-DKFZ/nnUNet_autopet2023) · CC BY-NC 4.0 |
| `nnunet-brats2024-africa` | `brats2024_africa` | `image_paths={"t1": ..., "t1ce": ..., "t2": ..., "flair": ...}`: co-registered brain MRI | [BraTS 2024 Africa](https://huggingface.co/MIC-DKFZ/nnUNet_brats2024-africa) · CC BY-NC 4.0 |
| `nnunet-brats2024-goat` | `brats2024_goat` | `image_paths={"t1": ..., "t1ce": ..., "t2": ..., "flair": ...}`: co-registered brain MRI | [BraTS 2024 GoAT](https://huggingface.co/MIC-DKFZ/nnUNet_brats2024-goat) · CC BY-NC 4.0 |
| `nnunet-brats2024-ped` | `brats2024_ped` | `image_paths={"t1": ..., "t1ce": ..., "t2": ..., "flair": ...}`: co-registered brain MRI | [BraTS 2024 PED](https://huggingface.co/MIC-DKFZ/nnUNet_brats2024-ped) · CC BY-NC 4.0 |
| `nnunet-btcv` | `btcv` | Abdominal CT in HU | [BTCV](https://huggingface.co/MIC-DKFZ/nnUNet_btcv) · CC BY-NC 4.0 |
| `nnunet-care2025-whs` | `care2025_whs` | Cardiac CT in HU or MRI | [CARE 2025 WHS](https://huggingface.co/MIC-DKFZ/nnUNet_care2025-whs) · CC BY-NC-ND 4.0 |
| `nnunet-chaos-mri` | `chaos_mri` | Abdominal MRI | [CHAOS MRI](https://huggingface.co/MIC-DKFZ/nnUNet_chaos-mri) · CC BY-NC-SA 4.0 |
| `nnunet-covid-19-20` | `covid_19_20` | Chest CT in HU | [COVID-19-20](https://huggingface.co/MIC-DKFZ/nnUNet_covid-19-20) · CC BY 4.0 |
| `nnunet-ctspine1k` | `ctspine1k` | Spine or trunk CT in HU | [CTSpine1K](https://huggingface.co/MIC-DKFZ/nnUNet_ctspine1k) · CC BY-NC-SA 4.0 |
| `nnunet-curvas` | `curvas` | Abdominal CT in HU | [CURVAS](https://huggingface.co/MIC-DKFZ/nnUNet_curvas) · CC BY-NC 4.0 |
| `nnunet-duke-liver` | `duke_liver` | Abdominal MRI | [Duke Liver](https://huggingface.co/MIC-DKFZ/nnUNet_duke-liver) · CC BY-NC 4.0 |
| `nnunet-enhance-pet-1-6k-ct` | `enhance_pet_1_6k_ct` | Whole-body CT in HU | [Enhance-PET 1.6k CT](https://huggingface.co/MIC-DKFZ/nnUNet_enhance-pet-1-6k-ct) · CC BY 4.0 |
| `nnunet-flare2022` | `flare2022` | Abdominal CT in HU | [FLARE 2022](https://huggingface.co/MIC-DKFZ/nnUNet_flare2022) · CC BY-NC-SA 4.0 |
| `nnunet-hanseg-ct` | `hanseg_ct` | Head and neck CT in HU | [HaN-Seg CT](https://huggingface.co/MIC-DKFZ/nnUNet_hanseg-ct) · CC BY-NC 4.0 |
| `nnunet-kits2019` | `kits2019` | Abdominal CT in HU | [KiTS19](https://huggingface.co/MIC-DKFZ/nnUNet_kits2019) · CC BY-NC-SA 4.0 |
| `nnunet-kits2021` | `kits2021` | Abdominal CT in HU | [KiTS21](https://huggingface.co/MIC-DKFZ/nnUNet_kits2021) · CC BY-NC-SA 4.0 |
| `nnunet-mouse-tumor-ct` | `mouse_tumor_ct` | Preclinical mouse micro-CT in HU | [MouseTumorCT](https://huggingface.co/MIC-DKFZ/nnUNet_mouse-tumor-ct) · CC BY 4.0 |
| `nnunet-mrbrains2018` | `mrbrains2018` | `image_paths={"flair": ..., "ir": ..., "t1": ...}`: co-registered brain MRI | [MRBrainS18](https://huggingface.co/MIC-DKFZ/nnUNet_mrbrains2018) · CC BY-NC 4.0 |
| `nnunet-msd-braintumour` | `msd_braintumour` | `image_paths={"flair": ..., "t1": ..., "t1ce": ..., "t2": ...}`: co-registered brain MRI | [MSD BrainTumour](https://huggingface.co/MIC-DKFZ/nnUNet_msd-braintumour) · CC BY-SA 4.0 |
| `nnunet-msd-heart` | `msd_heart` | Cardiac MRI | [MSD Heart](https://huggingface.co/MIC-DKFZ/nnUNet_msd-heart) · CC BY-SA 4.0 |
| `nnunet-msd-spleen` | `msd_spleen` | Abdominal CT in HU | [MSD Spleen](https://huggingface.co/MIC-DKFZ/nnUNet_msd-spleen) · CC BY-SA 4.0 |
| `nnunet-nih-pancreas-ct` | `nih_pancreas_ct` | Abdominal CT in HU | [NIH Pancreas-CT](https://huggingface.co/MIC-DKFZ/nnUNet_nih-pancreas-ct) · CC BY 3.0 |
| `nnunet-nsclc-radiomics` | `nsclc_radiomics` | Chest CT in HU | [NSCLC-Radiomics](https://huggingface.co/MIC-DKFZ/nnUNet_nsclc-radiomics) · CC BY-NC 4.0 |
| `nnunet-promise12` | `promise12` | T2-weighted prostate MRI | [PROMISE12](https://huggingface.co/MIC-DKFZ/nnUNet_promise12) · CC BY-NC 4.0 |
| `nnunet-segthor` | `segthor` | Chest CT in HU | [SegTHOR](https://huggingface.co/MIC-DKFZ/nnUNet_segthor) · CC BY-NC 4.0 |
| `nnunet-toothfairy3` | `toothfairy3` | Dental CBCT in HU | [ToothFairy3](https://huggingface.co/MIC-DKFZ/nnUNet_toothfairy3) · CC BY-NC-SA 4.0 |
| `nnunet-upenn-gbm` | `upenn_gbm` | `image_paths={"flair": ..., "t1": ..., "t1ce": ..., "t2": ...}`: co-registered brain MRI | [UPENN-GBM](https://huggingface.co/MIC-DKFZ/nnUNet_upenn-gbm) · CC BY 4.0 |
| `nnunet-verse2019` | `verse2019` | Spine CT in HU | [VerSe 2019](https://huggingface.co/MIC-DKFZ/nnUNet_verse2019) · CC BY-SA 4.0 |
| `nnunet-verse2020` | `verse2020` | Spine CT in HU | [VerSe 2020](https://huggingface.co/MIC-DKFZ/nnUNet_verse2020) · CC BY-NC-SA 4.0 |
| `nnunet-word` | `word` | Abdominal CT in HU | [WORD](https://huggingface.co/MIC-DKFZ/nnUNet_word) · CC BY-NC 4.0 |
| `nnunet-autopet` | `autopet` | `image_paths={"ct": ..., "pet": ...}`: co-registered CT and SUV PET | [MedMLX/nnunet-autopet-mlx](https://huggingface.co/MedMLX/nnunet-autopet-mlx) |
| `nnunet-pancreas` | `pancreas` | `image_path`: CT | [MedMLX/nnunet-pancreas-mlx](https://huggingface.co/MedMLX/nnunet-pancreas-mlx) |
| `nnunet-brats2021` | `brats` | `image_paths={"t1": ..., "t1ce": ..., "t2": ..., "flair": ...}`: co-registered MRI | [MedMLX/nnunet-brats-mlx](https://huggingface.co/MedMLX/nnunet-brats-mlx) |
| `siam` | `siam` | `image_path`: one head MRI of any contrast, or CT | [MedMLX/siam](https://huggingface.co/MedMLX/siam) |
| `siam-v4` | `siam_v4` | `image_path`: one head MRI of any contrast, or CT | [RomainValabregue/siam-model-v04](https://huggingface.co/RomainValabregue/siam-model-v04) (selective) |
| `mrsegmentator` | `mrsegmentator` | `image_path`: MRI | Local `weights_path` only |

Every `run` takes `output_dir`, `weights_path` and `overwrite`, and returns the label
map on the input grid as `outputs["mask"]`, with a `label_map` artifact listing its labels.

### DKFZ Hub models

Each DKFZ Hub runner downloads only the pinned `fold_all` checkpoint and its metadata.
Mirrored checkpoints default to the publisher's mirroring axes; pass `use_mirroring=False`
for one view (`nnunet-aortaseg2024` runs without mirroring). `nnunet-kits2023` decodes overlapping regions into kidney (1), tumor (2) and cyst (3),
and `nnunet-emidec` decodes overlapping regions into cavity (1), myocardium (2),
myocardial infarction (3) and no-reflow (4). Multi-channel runners (`nnunet-isles2022`,
`nnunet-mama-mia`, `nnunet-msd-prostate`, `nnunet-brain-mets-lung-mri`,
`nnunet-brats2024-gli`, `nnunet-brats2024-met`, `nnunet-wmh2017`, `nnunet-autopet2023`, `nnunet-brats2024-africa`, `nnunet-brats2024-goat`, `nnunet-brats2024-ped`, `nnunet-mrbrains2018`, `nnunet-msd-braintumour`, `nnunet-upenn-gbm`) accept co-registered
NIfTI maps in `image_paths`. For offline use, run `nnunet-mlx download <model-id>` in
advance or pass its printed folder as `weights_path`.

```python
from nnunet_mlx.named_models import hepaticvessel

result = hepaticvessel.run(image_path="portal_venous.nii.gz", output_dir="vessels")
print(result["outputs"]["mask"])
```

### Run a cohort

All named DKFZ Hub models, liver, pancreas, AutoPET, BraTS, MRSegmentator and SIAM v0.3 support
`medmlx.start_cohort` in Python, `medmlx cohort` on the command line and
`run_cohort` over MCP. Set weights and model options once in `preparation`.
Give each case a unique `case_id`, its own `output_dir` and the input fields
listed above. For SIAM, set `voxel_size` per case if needed.

For a Python loop, call the module's `load_model()` once and pass each scan to
`model.run()`. This example segments two liver CTs.

```python
from nnunet_mlx.named_models.liver import load_model

with load_model() as model:
    for name in ("a", "b"):
        model.run(image_path=f"{name}.nii.gz", output_dir=f"out/{name}")
```

### Model settings

- **Liver** runs its one fold. Liver and AutoPET take `use_mirroring` and
  `step_fraction`: the released setting runs eight mirrored passes per tile at step
  0.5, and `use_mirroring=False` or a larger step does less work but changes the
  prediction.
- **Pancreas** runs one `fold_all` model. Labels: background 0, pancreas 1, cancer 2.
- **AutoPET** averages its five released folds, as upstream does.
- **BraTS** averages five folds; `fold=` selects one. It keeps the original BAMF labels:
  background 0, edema 1, non-enhancing 2, empty 3, enhancing 4.
- **MRSegmentator** averages five folds; `fast=True` uses fold 0 and `fold=` selects
  one. It runs without mirroring, with `source-fp32` precision.

**SIAM** v0.3 is the contrast-agnostic head tissue model by Valabregue et al.
([repository](https://github.com/romainVala/SIAM), [paper](https://arxiv.org/abs/2605.02737)),
trained on synthetic images.

- **Labels:** 17 labels cover gray and white matter, CSF and ventricles, cerebellar gray
  matter, deep nuclei, hippocampus and amygdala, dura, vessels, skull and scalp, plus
  `Anomalies` (17) for pathology.
- **Prediction:** like `siam-pred`, the runner predicts on the volume reoriented to RAS
  without interpolation, averages the five folds without mirroring, and returns labels
  on the input grid. `voxel_size=` reproduces `-voxelsize` for small heads and `fold=`
  selects one fold.
- **Memory:** a typical head MRI needs about 16 GB, more for larger fields of view.

**SIAM v4** (`siam-v4`) ports upstream `siam-pred -m 4`
([commit `0d3e032`](https://github.com/romainVala/SIAM/tree/0d3e032a8bd74ceb56683d9defab696406284abd))
separately from `siam` v0.3, leaving v0.3 weights and defaults unchanged.

- **Modes:** default runs the 1 mm → 0.5 mm tissue cascade (8 foreground tissue
  classes: `GM`, `Thal`, `deep_nuclei`, `WM`, `Cereb`, `CSF`, `Skull`, `Head`).
  `lowres=True` runs the 1 mm tissue model alone and writes `siamV04_res1mm_*`
  outputs isolated from 0.5 mm cache receipts.
- **Sub-regions and regrouping:** `regions=` accepts `"none"`, `"all"`, or a
  subset of `CSF`, `GM_allen`, `GM_AssN`, `WM`, `Cereb`, `deep_nuclei`, `Thal`,
  `Head`, `Skull`, and `Lesion`. `lowres=True` selects the 1 mm `P4` checkpoints
  for `CSF`, `Head`, and `deep_nuclei` while `Lesion` uses its 0.5 mm `P2`
  checkpoint in both modes. `regroup_regions=True` merges only the requested
  sub-regions into `All_lab_Allen_*` or `All_lab_AssN_*` plus `Lobes_*` using
  the pinned upstream CSV tables; merging both `GM_allen` and `GM_AssN` is
  rejected, `Lesion` remains separate, and tissues with fewer than 1,000 voxels
  skip sub-region inference and keep their tissue fallback ID.
- **Options and limits:** supports `nb_fold`, `zoom` (`0`, `>0`, or `-1`
  auto-zoom), `zoom_highres_only`, `save_probabilities`, `save_highres`,
  `continue_existing`, and opt-in `precision="fast-fp16"`. 3D Slicer scene
  export (`slicer_scene=True`) is unsupported and rejected explicitly.
- **Weights:** downloads only the safetensors folds and metadata needed for the
  requested mode and regions from
  [RomainValabregue/siam-model-v04](https://huggingface.co/RomainValabregue/siam-model-v04)
  at pinned revision `e8f482dbae230d2b7276cfd1f9ec5942cb6ab781`; cached plans
  rerun offline with `HF_HUB_OFFLINE=1`. That Hugging Face repository publishes
  no `LICENSE` file or model card; weights are fetched from upstream and not
  redistributed. Parity and benchmark details live in
  [docs/technical.md](https://github.com/MedMLX/nnunet-mlx/blob/main/docs/technical.md#siam-v4).

### Train a model

Put split modalities in `imagesTr/<case>_0000.nii.gz`,
`imagesTr/<case>_0001.nii.gz`, and so on.
Put the matching label map in `labelsTr/<case>.nii.gz`. Declare the modalities,
labels, and file ending in `dataset.json`.

```bash
nnunet-mlx prepare-training Dataset001_Example prepared
nnunet-mlx train prepared mlx-model --epochs 100
nnunet-mlx model predict-folder --model-folder mlx-model \
  --input-folder Dataset001_Example/imagesTs --output-folder predictions
```

Preparation uses the training cases to set voxel spacing and U-Net patch
geometry, and fits foreground intensity statistics for channels named `CT`.
Use `--splits splits_final.json --fold 0` for a predefined split or
`--plans nnUNetPlans.json` for an existing single-stage plain or residual U-Net. Pass
`--configuration 2d` to prepare or predict with a 2-D network.
To train on all cases, pass `--fold all` at preparation and prediction.

`train` uses foreground-aware patch sampling and validates on whole held-out
cases. Class-based training uses Dice and class-weighted cross-entropy.
Overlapping regions use Dice and binary cross-entropy. `metrics.json` records
training loss and foreground Dice. Continue from the last completed epoch with
`nnunet-mlx train prepared mlx-model --resume --epochs 150`.
To start a new run from saved weights, pass
`--initialize-from mlx-model/fold_0/checkpoint_best`. Keep the checkpoint with its
model folder's `plans.json` and `dataset.json`. The prepared dataset must use the
same network topology and output label order.

`--precision bfloat16` and `--recompute` reduce training memory.
Use `--recompute-stages 2` to recompute the two highest-resolution stages in
each path. `--cosine-lr` adds warmup and cosine decay. `--focus-label 2`
prioritizes label 2 in foreground sampling. `--spatial-augment` replaces
mirroring with small in-plane rotations. Pass
`--checkpoint checkpoint_best` to predict with the best epoch from a run with validation.

### Convert a PyTorch-trained model

`nnunet-mlx predict` takes `nnUNetv2_predict`'s options and runs a model you trained
with nnU-Net. Install the `convert` extra once; it adds PyTorch for reading checkpoints,
which inference never uses:

```bash
uv pip install "nnunet-mlx[convert]"
export nnUNet_results=/path/to/nnUNet_results
nnunet-mlx predict -i imagesTs -o predictions -d 3 -c 3d_fullres
```

- **Caching:** the first run converts the PyTorch checkpoints to MLX and caches the
  result in `~/.cache/nnunet-mlx` (`NNUNET_MLX_CACHE`); later runs reuse it until a
  checkpoint changes.
- **Model selection:** `-m` takes a trained model folder instead of `-d`/`-c`/`-tr`/`-p`.
- **Other options:** `-f`, `-chk`, `-step_size`, `--disable_tta`, `--save_probabilities`,
  `--continue_prediction`, `-npp`, `-nps`, `-prev_stage_predictions`, `-num_parts` and
  `-part_id`.
- **Device options** don't apply: everything runs on Metal.

To keep a converted folder, for sharing or for the Python API:

```bash
nnunet-mlx convert nnUNet_results/Dataset003_Liver/nnUNetTrainer__nnUNetPlans__3d_fullres mlx-model
```

Conversion supports `nnUNetTrainer` and the 56 nnU-Net 2.8.1 trainer variants that build
the network from the plans (epoch counts, losses, optimizers, augmentation,
`NoMirroring`), and plans from before nnU-Net 2.4. Trainers that build their own
network, such as `nnUNetTrainerBN`, Primus or custom ones, are rejected.

### Other model folders

`nnunet_mlx.run(weights_path=..., image_paths=[...], output_dir=...)` runs any
converted MLX model folder within the supported configurations below, and
`nnunet_mlx.load_model(weights_path=..., ...)` loads one for several cases; its
`run` takes `image_paths`, `output_dir`, `overwrite` and `save_probabilities`.
Keep the complete layout:

```text
mlx-model/
├── plans.json
├── dataset.json
└── fold_0/
    └── checkpoint_final/
        ├── state.json
        └── weights.safetensors
```

| Argument | Default | Meaning |
| --- | --- | --- |
| `weights_path` | required | Model folder root |
| `image_paths` | required | `.nii` or `.nii.gz` images, one per channel in `dataset.json` channel-index order |
| `output_dir` | required | Output directory; created if missing |
| `overwrite` | `False` | Replace existing outputs instead of refusing |
| `configuration` | `3d_fullres` | Plans configuration |
| `folds` | every numeric fold | Integers to ensemble, or `["all"]` for `fold_all` |
| `checkpoint_name` | `checkpoint_final` | Checkpoint directory in each fold |
| `source_profile` | `nnunet-v2.8.1-default` | Compatibility profile, see below |
| `precision` | `fast-fp32` | Or `source-fp32`, for the profiles that require it |
| `step_fraction` | `0.5` | Sliding-window step, in (0, 1] |
| `use_mirroring` | `True` | Use the checkpoint's mirroring test-time augmentation |
| `save_probabilities` | `False` | Also write probabilities and their nnU-Net properties sidecar |

The result is `{"outputs": {...}, "artifacts": {...}, "details": {...}}`. `outputs["mask"]`
is a label map on the input image's grid. With `save_probabilities`, `probabilities` and
`probability_properties` are on nnU-Net's preprocessed grid.

| Error | Raised when |
| :--- | :--- |
| `InvalidInputError` | An input is bad |
| `AssetNotReadyError` | The model folder is missing or mismatched |
| `ModelExecutionError` | Running fails |

### Command line

```bash
model_folder="$(nnunet-mlx download nnunet-hepaticvessel)"
nnunet-mlx model predict \
  --model-folder "$model_folder" --fold all \
  --input portal_venous.nii.gz \
  --output-prefix predictions/case
```

Pass one `--input` per modality in channel order. Without
`--fold`, every numeric fold is ensembled; `--fold all` selects `fold_all`.
`--previous-stage` supplies a cascade's previous-stage segmentation.

| `nnunet-mlx model` command | Purpose |
| :--- | :--- |
| `predict` | Predicts one case |
| `predict-folder` | Predicts a folder of cases; `--continue-existing` skips finished ones |
| `ensemble` | Averages saved probabilities from several prediction folders |
| `apply-postprocessing` | Applies a released `postprocessing.pkl`, as `nnUNetv2_apply_postprocessing` does |

Every command takes `--help`, and `--json` prints machine-readable results.

### Supported configurations

| Area | Supported |
| --- | --- |
| Platform | macOS arm64 with MLX on Metal, float32, one GPU per run |
| Networks | 2D and 3D `PlainConvUNet`; residual `BasicBlockD` and `BottleneckD` encoders with up to 32 outputs in 3D and 26 in 2D |
| Configurations | `2d`, `3d_lowres`, `3d_fullres` and cascades |
| Inference | Gaussian sliding window, mirroring, fold and configuration ensembles, probability export |
| Plans | nnU-Net v2.8.1 `plans.json` and `dataset.json`, class and region heads |

Anything else fails with an error.

### Compatibility profiles

Models trained with `nnUNetTrainer` or a variant that builds the network from the plans
use the default profile. Released models from other trainers need the profile for their
exact dataset, trainer and configuration, selected with `--source-profile` or
`source_profile=`. Profiles marked `source-fp32` also need
`--precision source-fp32`, or `precision="source-fp32"` in Python. Loading
checks each checkpoint's trainer, configuration and plans against the selected profile. Profiles cover inference only, not training or
segmentation quality.

| Profile | Architecture | Configuration | Notes |
| --- | --- | --- | --- |
| `nnunet-v2.8.1-default` ✓ | `PlainConvUNet`, residual `BasicBlockD` and `BottleneckD` | any | `nnUNetTrainer` and the trainer variants that build the network from the plans |
| `siam-0.3` ✓ | Residual `BasicBlockD` | `3d_fullres` | SIAM v0.3 (`nnUNetTrainerNoDA`); 18 outputs; no mirroring |
| `prostate158-2d-100epochs` ✓ | Residual `BasicBlockD` | `2d` | Prostate158; up to 3 outputs |
| `chronoroot2-arabidopsis-2000epochs` ✓ | Residual `BasicBlockD` | `2d` | ChronoRoot2 plant roots; 7 outputs |
| `cads-oar258-open` ✓ | Residual `BasicBlockD` | `3d_fullres` | CADS OAR258; 30 outputs; fold `all`, no mirroring |
| `smile-abdomenatlasf-2d` ✓ | Residual `BasicBlockD` | `2d` | SMILE AbdomenAtlas; 26 outputs; `source-fp32`, fold `all` |
| `totalsegmentator-v2-ct` ✓ | `PlainConvUNet` | `3d_fullres` | TotalSegmentator v2 Dataset291–295, 297, 298 and the Dataset300 body model; `source-fp32` |
| `mrsegmentator-1.2-base` | `PlainConvUNet` | `3d_fullres_bs8` | MRSegmentator 1.2; `source-fp32` |
| `lion-fdg-1.0.4` | As released | `3d_fullres` | LION FDG tumor model (`nnUNetTrainerDA5`) |
| `lesiontracer-autopet3-2024` | Residual `BasicBlockD`, organ-head variant | `3d_fullres_bs3` | LesionTracer autoPET III; auxiliary organ heads are excluded at conversion |
| `prostate-mrl-no-mirroring` | As released | `3d_fullres` | Prostate MR-Linac (`nnUNetTrainerNoMirroring`) |

✓ marks profiles whose inference was compared with the upstream reference.

### Python API

| Task | CLI | Python |
| --- | --- | --- |
| Prepare raw training cases | `prepare-training` | `prepare_training_data` |
| Train, resume, or initialize from a checkpoint | `train` | `train_model` |
| Predict with a native model folder | `model predict`, `model predict-folder` | `run`, or `load_model` for repeated cases |
| Control file, folder, or in-memory prediction | `model predict`, `model predict-folder` | `ModelFolderPredictor` with `load_model_bundle` |
| Convert an upstream PyTorch model folder | `convert` | `convert_trained_model`, `read_conversion_manifest` |
| Predict and cache upstream model conversion | `predict` | Convert once, then open the native folder |
| Combine predictions or apply postprocessing rules | `model ensemble`, `model apply-postprocessing` | Use the CLI |
| Download registered weights or check Metal | `download`, `runtime info` | Named model runners download their weights |

```python
from nnunet_mlx import prepare_training_data, train_model

prepared = prepare_training_data("Dataset001_Example", "prepared")
checkpoint = train_model(prepared, "mlx-model", epochs=100)
```

`prepare_training_data` returns a `PreparedDataset` with its folder, split, and
selected plans. `train_model` accepts that object or its folder. Pass a
`TrainingOverrides` dictionary as `options` to configure a new run. The return
path points to the final checkpoint inside the model folder.

```python
from nnunet_mlx import ModelFolderPredictor, load_model_bundle

bundle = load_model_bundle("mlx-model", configuration="3d_fullres")
predictor = ModelFolderPredictor(bundle)
result = predictor.predict_case(["case_0000.nii.gz"], "predictions/case")
print(result.metrics)  # synchronized timings, tile counts and processed shapes
```

For a single-channel 3D class model, two methods skip file I/O:

- `predictor.predict_nifti(image)` returns the labels.
- `predictor.predict_nifti_probabilities(image)` returns a `NiftiPrediction`:
  `segmentation` on the source grid, float32 `probabilities` in `(C, Z, Y, X)` reader
  order (canonical axes with the reorienting reader), and the reader's geometry, crop
  and label `properties`. `inputs` is an empty list. With SimpleITK, probability
  geometry needs orthonormal axes and consistent NIfTI qform and sform codes.

`ModelFolderPredictor` defaults to float32 accumulation. Set
`accumulation="nnunet-fp16"` to match the CLI and MedMLX runners.
`ModelBundle` and `NnUNetModel` describe the loaded models. `PlainConvUNetSpec` and
`ResidualEncoderUNetSpec` describe their topology. Invalid input and unsupported
models raise `ContractError` in the native API.

Output files, error types, accumulation and the `.pkl` loader are described in the
[technical notes](https://github.com/MedMLX/nnunet-mlx/blob/main/docs/technical.md).

### Security

Weights load from safetensors, never PyTorch `.pth` checkpoints, and nnU-Net `.pkl`
sidecars go through a restricted loader. Those checks cover structure, not provenance:
use model folders and probability files only from producers you trust. Report
vulnerabilities through the
[MedMLX private reporting form](https://github.com/MedMLX/medmlx/security/advisories/new),
not a public issue.

## Use with MedMLX

Find a model by the structure you need and run it on one scan.

```sh
medmlx models --output-label "portal vein"
medmlx run nnunet-veela image_path=portal_venous.nii.gz output_dir=veins
```

Use the [MedMLX MCP server](https://github.com/MedMLX/medmlx/blob/main/docs/mcp.md) to run the named models from an MCP client.
Published weights download on first use; MRSegmentator needs a local `weights_path`.

```sh
uv tool install --python 3.13 "medmlx[segment,mcp]"
MEDMLX="$(uv tool dir --bin --color never)/medmlx"
mkdir -p "$HOME/medmlx-work"
claude mcp add --scope user medmlx -- "$MEDMLX" serve --root "$HOME/medmlx-work"
```

For Codex, use `codex mcp add medmlx -- "$MEDMLX" serve --root "$HOME/medmlx-work"`. Other MCP clients take the same command and arguments. The same install provides the `medmlx` CLI, for example `medmlx describe nnunet-liver`.

> **For AI agents:** prefer the MedMLX MCP tools (`list_models`, `describe_model`, `model_readiness`, `run_model`, `get_job`) over writing Python against this package.

## License

[Apache-2.0](https://github.com/MedMLX/nnunet-mlx/blob/v0.11.0/LICENSE). See [third-party notices](https://github.com/MedMLX/nnunet-mlx/blob/v0.11.0/THIRD_PARTY_NOTICES.md). Model weights retain their publisher terms.
