# nnU-Net models

The 82 hosted models with their download sizes and peak MLX memory, the settings of
released models, and the import name, inputs, and weights of all 83 named runners (adding
`mrsegmentator` with local weights). Including the generic `nnunet` folder runner and
trainer, `nnunet-mlx` declares 84 `medmlx.models` entry points. The
[README](https://github.com/MedMLX/nnunet-mlx#named-models) shows how to call them.

## Weights and memory

| Model | Weights download | Peak MLX memory | Measured on |
| :--- | ---: | ---: | :--- |
| `nnunet-liver` | 125 MB | 5.6 GB | 768×768×101 abdominal CT |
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
| `nnunet-brats2021` | 628 MB | 7.5 GB | 240×240×155 four-sequence brain MRI |
| `nnunet-autopet` | 2.0 GB | 4.8 GB | 400×400×284 whole-body PET/CT |
| `siam` | 2.83 GB | 8.7 GB | full-head T1 MRI, five folds (40 tiles) |
| `siam-v4` | 0.4–20.4 GB (selective) | 9.9 GB | 192×192×160 T1 MRI, one fold, 0.5 mm `Head_P2` stage |

## Model settings

- **Liver** runs its `fold_all` checkpoint and takes `use_mirroring`, `step_fraction`,
  `patch_size` (cubic voxel edge, multiple of 32 and at least 64), and `precision`
  (`"fast-fp32"` or `"fast-fp16"`). The released setting runs eight mirrored passes per tile
  at step 0.5; changing `use_mirroring=False`, `step_fraction`, or `patch_size` alters work
  and can change the prediction.
- **Pancreas** runs its staged `fold_all` checkpoint (`fold=0` default) with
  `use_mirroring`. Labels: background 0, pancreas 1, cancer 2.
- **AutoPET** averages its five released folds and takes `use_mirroring` and
  `step_fraction`, as upstream does.
- **BraTS** averages five folds; `fold=` selects 0–4 and `use_mirroring` defaults to `True`.
  It keeps the original BAMF labels: background 0, edema 1, non-enhancing 2, empty 3,
  enhancing 4.
- **MRSegmentator** averages five folds; `fast=True` uses fold 0 and `fold=` selects 0–4.
  It runs without mirroring, with `source-fp32` precision, and requires a local
  `weights_path` (`setup_supported=False`).
- **nnU-Net Model Hub** models take `use_mirroring` and `step_fraction`. A larger step runs
  fewer patches and can change the prediction.

### Left and right

nnU-Net reads voxels in the order the file stores them. A model that names left and right
structures and was trained without left-right mirroring learns the sides from that order, so
it swaps them on a scan stored the other way. `nnunet-hanseg-ct`, `nnunet-pddca`,
`nnunet-toothfairy2`, `nnunet-toothfairy3`, `nnunet-topcow2024` and `nnunet-word` therefore
turn the scan to the order of their training scans, predict, and turn the mask back. Voxels
are flipped or reordered, never interpolated, and a scan already in that order is used as it
is.

### SIAM

**SIAM** v0.3 is the contrast-agnostic head tissue model by Valabregue et al.
([repository](https://github.com/romainVala/SIAM), [paper](https://arxiv.org/abs/2605.02737)),
trained on synthetic images.

- **Labels:** 17 labels cover gray and white matter, CSF and ventricles, cerebellar gray
  matter, deep nuclei, hippocampus and amygdala, dura, vessels, skull and scalp, plus
  `Anomalies` (17) for pathology.
- **Prediction:** like `siam-pred`, the runner predicts on the volume reoriented to RAS
  without interpolation, averages the five folds without mirroring, and returns labels
  on the input grid. `voxel_size=` reproduces `-voxelsize` for small heads, `fold=`
  selects one fold, and `precision=` selects `"fast-fp32"` (default) or `"fast-fp16"`.
- **Memory:** a typical head MRI needs about 16 GB, more for larger fields of view.

**SIAM v4** (`siam-v4`) ports upstream `siam-pred -m 4`
([tag `v0.4`](https://github.com/romainVala/SIAM/tree/44c72643424f19cadc41885b7871830929d6bec9))
separately from `siam` v0.3, leaving v0.3 weights and defaults unchanged.

- **Modes:** default runs the 1 mm → 0.5 mm tissue cascade (8 foreground tissue
  classes: `GM`, `Thal`, `deep_nuclei`, `WM`, `Cereb`, `CSF`, `Skull`, `Head`).
  `lowres=True` runs the 1 mm tissue model alone and writes `siamV04_res1mm_*`
  outputs isolated from 0.5 mm cache receipts.
- **Sub-regions:** `regions=` accepts `"none"`, `"all"`, or a subset of `CSF`,
  `GM_allen`, `GM_AssN`, `WM`, `Cereb`, `deep_nuclei`, `Thal`, `Head`, `Skull`, and
  `Lesion`, writing into `reg_*` folders (`reg_GM_Allen`, `reg_GM_AssN`, `reg_Lesion`,
  etc.). Tissues with fewer than 1,000 voxels skip sub-region inference and keep
  their tissue fallback ID.
- **Checkpoints:** `lowres=True` selects the 1 mm `P4` checkpoints for `CSF`, `Head`,
  and `deep_nuclei`. `Lesion` uses its 0.5 mm `P2` checkpoint in both modes.
- **Regrouping:** `regroup_regions=True` merges only the requested tissue sub-regions into
  `All_lab_Allen_*` or `All_lab_AssN_*` plus `Lobes_*` using the pinned upstream CSV
  tables. `Lesion` remains separate; passing `regions="none"`, `regions="Lesion"` alone,
  or both `GM_allen` and `GM_AssN` together is rejected.
- **Options and cohorts:** supports `overwrite`, `nb_fold`, `zoom` (`0`, `>0`, or `-1`
  auto-zoom), `zoom_highres_only`, `save_probabilities` (tissue and selected
  sub-regions), `save_highres` (tissue and matching-resolution sub-regions),
  `slicer_scene=True` (3D Slicer `.mrml` scenes, `.ctbl` colormaps,
  `segment_groups.json`, and `open_scene.py`), `continue_existing`, and
  `precision="fast-fp16"` (`"fast-fp32"` default; `"source-fp32"` is rejected).
  `load_model()` prepares the plan and weights once for cohorts and MedMLX warm sessions
  (keeping single-stage models resident).
- **Weights:** downloads only the safetensors folds and metadata needed for the
  requested mode and regions from
  [RomainValabregue/siam-model-v04](https://huggingface.co/RomainValabregue/siam-model-v04)
  at pinned revision `e8f482dbae230d2b7276cfd1f9ec5942cb6ab781`; cached plans
  rerun offline with `HF_HUB_OFFLINE=1`. That Hugging Face repository publishes
  no `LICENSE` file or model card; weights are fetched from upstream and not
  redistributed. Parity and benchmark details live in
  [docs/technical.md](https://github.com/MedMLX/nnunet-mlx/blob/main/docs/technical.md#siam-v4).

## Named model runners

Each model provides its own `run` and `load_model` functions. The import column is
relative to `nnunet_mlx.named_models`. For example, `liver` is a module and
`dkfz.hepaticvessel` is an entry in the `dkfz` table.

The `dkfz` imports need nnunet-mlx 0.14 or later. When you upgrade from an earlier
version, replace imports such as `from nnunet_mlx.named_models.kits2023 import run`
with `from nnunet_mlx.named_models.dkfz import kits2023`. Call `kits2023.run(...)`
or `kits2023.load_model(...)`. MedMLX model IDs are unchanged.

| MedMLX model | Import | Inputs | Weights |
| --- | --- | --- | --- |
| `nnunet-liver` | `liver` | `image_path`: CT | [MedMLX/nnunet-liver-mlx](https://huggingface.co/MedMLX/nnunet-liver-mlx) |
| `nnunet-hepaticvessel` | `dkfz.hepaticvessel` | Portal venous CT in HU | [MSD HepaticVessel](https://huggingface.co/MIC-DKFZ/nnUNet_msd-hepaticvessel) · CC BY-SA 4.0 |
| `nnunet-veela` | `dkfz.veela` | Portal venous CT in HU | [VEELA](https://huggingface.co/MIC-DKFZ/nnUNet_veela) · CC BY-NC-SA 4.0 |
| `nnunet-atlas2023-liver` | `dkfz.atlas2023_liver` | Contrast-enhanced T1 liver MRI | [ATLAS 2023](https://huggingface.co/MIC-DKFZ/nnUNet_atlas2023-liver) · CC BY-NC-SA 4.0 |
| `nnunet-aortaseg2024` | `aortaseg2024` | CTA in HU | [AortaSeg24](https://huggingface.co/MIC-DKFZ/nnUNet_aortaseg2024) · CC BY-NC 4.0 |
| `nnunet-panorama` | `dkfz.panorama` | Contrast-enhanced abdominal CT in HU | [PANORAMA](https://huggingface.co/MIC-DKFZ/nnUNet_panorama) · CC BY-NC-SA 4.0 |
| `nnunet-kits2023` | `dkfz.kits2023` | Contrast-enhanced abdominal CT in HU | [KiTS23](https://huggingface.co/MIC-DKFZ/nnUNet_kits2023) · CC BY-NC-SA 4.0 |
| `nnunet-kipa2022` | `dkfz.kipa2022` | Renal CTA in HU | [KiPA22](https://huggingface.co/MIC-DKFZ/nnUNet_kipa2022) · CC BY-NC 4.0 |
| `nnunet-topcow2024` | `dkfz.topcow2024` | Brain CTA in HU or MRA | [TopCoW24](https://huggingface.co/MIC-DKFZ/nnUNet_topcow2024) · CC BY-NC 4.0 |
| `nnunet-parse2022` | `dkfz.parse2022` | CT pulmonary angiography in HU | [PARSE22](https://huggingface.co/MIC-DKFZ/nnUNet_parse2022) · CC BY-NC 4.0 |
| `nnunet-spider` | `dkfz.spider` | Sagittal lumbar spine MRI | [SPIDER](https://huggingface.co/MIC-DKFZ/nnUNet_spider) · CC BY 4.0 |
| `nnunet-mnms` | `dkfz.mnms` | Short-axis cine cardiac MRI | [M&Ms](https://huggingface.co/MIC-DKFZ/nnUNet_mnms) · CC BY-NC 4.0 |
| `nnunet-imagecas` | `dkfz.imagecas` | Coronary CTA in HU | [ImageCAS](https://huggingface.co/MIC-DKFZ/nnUNet_imagecas) · CC BY-NC 4.0 |
| `nnunet-isles2022` | `dkfz.isles2022` | `image_paths={"adc": ..., "dwi": ...}`: co-registered brain MRI | [ISLES 2022](https://huggingface.co/MIC-DKFZ/nnUNet_isles2022) · CC BY 4.0 |
| `nnunet-mama-mia` | `dkfz.mama_mia` | `image_paths={"baseline": ..., "post1": ..., "post2": ...}`: co-registered breast DCE-MRI | [MAMA-MIA](https://huggingface.co/MIC-DKFZ/nnUNet_mama-mia) · CC BY-NC 4.0 |
| `nnunet-lidc-idri` | `dkfz.lidc_idri` | Chest CT in HU | [LIDC-IDRI](https://huggingface.co/MIC-DKFZ/nnUNet_lidc-idri) · CC BY 3.0 |
| `nnunet-msd-lung` | `dkfz.msd_lung` | Chest CT in HU | [MSD Lung](https://huggingface.co/MIC-DKFZ/nnUNet_msd-lung) · CC BY-SA 4.0 |
| `nnunet-atm2022` | `dkfz.atm2022` | Chest CT in HU | [ATM22](https://huggingface.co/MIC-DKFZ/nnUNet_atm2022) · CC BY-NC 4.0 |
| `nnunet-aeropath` | `dkfz.aeropath` | Chest CT in HU | [AeroPath](https://huggingface.co/MIC-DKFZ/nnUNet_aeropath) · CC BY 4.0 |
| `nnunet-ribfrac` | `dkfz.ribfrac` | Chest CT in HU | [RibFrac](https://huggingface.co/MIC-DKFZ/nnUNet_ribfrac) · CC BY-NC 4.0 |
| `nnunet-cirrmri600` | `dkfz.cirrmri600` | T1 or T2 abdominal MRI | [CirrMRI600+](https://huggingface.co/MIC-DKFZ/nnUNet_cirrmri600) · CC BY 4.0 |
| `nnunet-lld-mmri` | `dkfz.lld_mmri` | Abdominal MRI | [LLD-MMRI](https://huggingface.co/MIC-DKFZ/nnUNet_lld-mmri) · CC BY-NC 4.0 |
| `nnunet-trials2025-task3` | `dkfz.trials2025_task3` | Abdominal CT in HU | [TriALS 2025](https://huggingface.co/MIC-DKFZ/nnUNet_trials2025-task3) · CC BY-NC 4.0 |
| `nnunet-mre-bowel` | `dkfz.mre_bowel` | MR enterography | [MRE-Bowel](https://huggingface.co/MIC-DKFZ/nnUNet_mre-bowel) · CC BY 4.0 |
| `nnunet-msd-colon` | `dkfz.msd_colon` | Abdominal CT in HU | [MSD Colon](https://huggingface.co/MIC-DKFZ/nnUNet_msd-colon) · CC BY-SA 4.0 |
| `nnunet-nci-isbi2013` | `dkfz.nci_isbi2013` | T2-weighted prostate MRI | [NCI-ISBI 2013](https://huggingface.co/MIC-DKFZ/nnUNet_nci-isbi2013) · CC BY 3.0 |
| `nnunet-msd-prostate` | `dkfz.msd_prostate` | `image_paths={"t2": ..., "adc": ...}`: co-registered prostate MRI | [MSD Prostate](https://huggingface.co/MIC-DKFZ/nnUNet_msd-prostate) · CC BY-SA 4.0 |
| `nnunet-fedbca` | `dkfz.fedbca` | Pelvic MRI | [FedBCa](https://huggingface.co/MIC-DKFZ/nnUNet_fedbca) · CC BY 4.0 |
| `nnunet-cc-tumor-heterogeneity` | `dkfz.cc_tumor_heterogeneity` | Pelvic MRI | [CC-Tumor-Heterogeneity](https://huggingface.co/MIC-DKFZ/nnUNet_cc-tumor-heterogeneity) · CC BY 4.0 |
| `nnunet-adrenal-acc-ki67` | `dkfz.adrenal_acc_ki67` | Abdominal CT in HU | [Adrenal-ACC-Ki67](https://huggingface.co/MIC-DKFZ/nnUNet_adrenal-acc-ki67) · CC BY 4.0 |
| `nnunet-brain-mets-lung-mri` | `dkfz.brain_mets_lung_mri` | `image_paths={"t1ce": ..., "flair": ...}`: co-registered brain MRI | [Brain-Mets-Lung-MRI](https://huggingface.co/MIC-DKFZ/nnUNet_brain-mets-lung-mri) · CC BY 4.0 |
| `nnunet-brats2024-men-rt` | `dkfz.brats2024_men_rt` | Contrast-enhanced T1 brain MRI | [BraTS 2024 MEN-RT](https://huggingface.co/MIC-DKFZ/nnUNet_brats2024-men-rt) · CC BY-NC 4.0 |
| `nnunet-brats2024-gli` | `dkfz.brats2024_gli` | `image_paths={"t1": ..., "t1ce": ..., "t2": ..., "flair": ...}`: co-registered brain MRI | [BraTS 2024 GLI](https://huggingface.co/MIC-DKFZ/nnUNet_brats2024-gli) · CC BY-NC 4.0 |
| `nnunet-brats2024-met` | `dkfz.brats2024_met` | `image_paths={"t1": ..., "t1ce": ..., "t2": ..., "flair": ...}`: co-registered brain MRI | [BraTS 2024 MET](https://huggingface.co/MIC-DKFZ/nnUNet_brats2024-met) · CC BY-NC 4.0 |
| `nnunet-wmh2017` | `dkfz.wmh2017` | `image_paths={"t1": ..., "flair": ...}`: co-registered brain MRI | [WMH 2017](https://huggingface.co/MIC-DKFZ/nnUNet_wmh2017) · CC BY-NC 4.0 |
| `nnunet-crossmoda2022-cet1` | `dkfz.crossmoda2022_cet1` | Contrast-enhanced T1 MRI | [crossMoDA 2022](https://huggingface.co/MIC-DKFZ/nnUNet_crossmoda2022-cet1) · CC BY-NC-SA 4.0 |
| `nnunet-tom500` | `dkfz.tom500` | T2-weighted orbital MRI | [TOM500](https://huggingface.co/MIC-DKFZ/nnUNet_tom500) · CC0 1.0 |
| `nnunet-toothfairy2` | `dkfz.toothfairy2` | Dental CBCT in HU | [ToothFairy2](https://huggingface.co/MIC-DKFZ/nnUNet_toothfairy2) · CC BY-SA 4.0 |
| `nnunet-pddca` | `dkfz.pddca` | Head and neck CT in HU | [PDDCA](https://huggingface.co/MIC-DKFZ/nnUNet_pddca) · CC BY-NC 4.0 |
| `nnunet-emidec` | `dkfz.emidec` | Late gadolinium enhancement cardiac MRI | [EMIDEC](https://huggingface.co/MIC-DKFZ/nnUNet_emidec) · CC BY-NC-SA 4.0 |
| `nnunet-soft-tissue-sarcoma` | `dkfz.soft_tissue_sarcoma` | Extremity MRI | [Soft-Tissue-Sarcoma](https://huggingface.co/MIC-DKFZ/nnUNet_soft-tissue-sarcoma) · CC BY 3.0 |
| `nnunet-msd-hippocampus` | `dkfz.msd_hippocampus` | Brain MRI | [MSD Hippocampus](https://huggingface.co/MIC-DKFZ/nnUNet_msd-hippocampus) · CC BY-SA 4.0 |
| `nnunet-acdc` | `dkfz.acdc` | Short-axis cine cardiac MRI | [ACDC](https://huggingface.co/MIC-DKFZ/nnUNet_acdc) · CC BY-NC-SA 4.0 |
| `nnunet-aiib2023` | `dkfz.aiib2023` | Chest CT in HU | [AIIB23](https://huggingface.co/MIC-DKFZ/nnUNet_aiib2023) · CC BY-NC-ND 4.0 |
| `nnunet-amos2022` | `dkfz.amos2022` | Abdominal CT in HU or MRI | [AMOS 2022](https://huggingface.co/MIC-DKFZ/nnUNet_amos2022) · CC BY 4.0 |
| `nnunet-atlas2022-stroke` | `dkfz.atlas2022_stroke` | T1-weighted brain MRI | [ATLAS 2022](https://huggingface.co/MIC-DKFZ/nnUNet_atlas2022-stroke) · CC BY-NC 4.0 |
| `nnunet-atriaseg2018` | `dkfz.atriaseg2018` | Cardiac LGE MRI | [AtriaSeg 2018](https://huggingface.co/MIC-DKFZ/nnUNet_atriaseg2018) · CC BY-NC 4.0 |
| `nnunet-autopet2023` | `dkfz.autopet2023` | `image_paths={"ct": ..., "pet": ...}`: co-registered CT and SUV PET | [AutoPET II 2023](https://huggingface.co/MIC-DKFZ/nnUNet_autopet2023) · CC BY-NC 4.0 |
| `nnunet-brats2024-africa` | `dkfz.brats2024_africa` | `image_paths={"t1": ..., "t1ce": ..., "t2": ..., "flair": ...}`: co-registered brain MRI | [BraTS 2024 Africa](https://huggingface.co/MIC-DKFZ/nnUNet_brats2024-africa) · CC BY-NC 4.0 |
| `nnunet-brats2024-goat` | `dkfz.brats2024_goat` | `image_paths={"t1": ..., "t1ce": ..., "t2": ..., "flair": ...}`: co-registered brain MRI | [BraTS 2024 GoAT](https://huggingface.co/MIC-DKFZ/nnUNet_brats2024-goat) · CC BY-NC 4.0 |
| `nnunet-brats2024-ped` | `dkfz.brats2024_ped` | `image_paths={"t1": ..., "t1ce": ..., "t2": ..., "flair": ...}`: co-registered brain MRI | [BraTS 2024 PED](https://huggingface.co/MIC-DKFZ/nnUNet_brats2024-ped) · CC BY-NC 4.0 |
| `nnunet-btcv` | `dkfz.btcv` | Abdominal CT in HU | [BTCV](https://huggingface.co/MIC-DKFZ/nnUNet_btcv) · CC BY-NC 4.0 |
| `nnunet-care2025-whs` | `dkfz.care2025_whs` | Cardiac CT in HU or MRI | [CARE 2025 WHS](https://huggingface.co/MIC-DKFZ/nnUNet_care2025-whs) · CC BY-NC-ND 4.0 |
| `nnunet-chaos-mri` | `dkfz.chaos_mri` | Abdominal MRI | [CHAOS MRI](https://huggingface.co/MIC-DKFZ/nnUNet_chaos-mri) · CC BY-NC-SA 4.0 |
| `nnunet-covid-19-20` | `dkfz.covid_19_20` | Chest CT in HU | [COVID-19-20](https://huggingface.co/MIC-DKFZ/nnUNet_covid-19-20) · CC BY 4.0 |
| `nnunet-ctspine1k` | `dkfz.ctspine1k` | Spine or trunk CT in HU | [CTSpine1K](https://huggingface.co/MIC-DKFZ/nnUNet_ctspine1k) · CC BY-NC-SA 4.0 |
| `nnunet-curvas` | `dkfz.curvas` | Abdominal CT in HU | [CURVAS](https://huggingface.co/MIC-DKFZ/nnUNet_curvas) · CC BY-NC 4.0 |
| `nnunet-duke-liver` | `dkfz.duke_liver` | Abdominal MRI | [Duke Liver](https://huggingface.co/MIC-DKFZ/nnUNet_duke-liver) · CC BY-NC 4.0 |
| `nnunet-enhance-pet-1-6k-ct` | `dkfz.enhance_pet_1_6k_ct` | Whole-body CT in HU | [Enhance-PET 1.6k CT](https://huggingface.co/MIC-DKFZ/nnUNet_enhance-pet-1-6k-ct) · CC BY 4.0 |
| `nnunet-flare2022` | `dkfz.flare2022` | Abdominal CT in HU | [FLARE 2022](https://huggingface.co/MIC-DKFZ/nnUNet_flare2022) · CC BY-NC-SA 4.0 |
| `nnunet-hanseg-ct` | `dkfz.hanseg_ct` | Head and neck CT in HU | [HaN-Seg CT](https://huggingface.co/MIC-DKFZ/nnUNet_hanseg-ct) · CC BY-NC 4.0 |
| `nnunet-kits2019` | `dkfz.kits2019` | Abdominal CT in HU | [KiTS19](https://huggingface.co/MIC-DKFZ/nnUNet_kits2019) · CC BY-NC-SA 4.0 |
| `nnunet-kits2021` | `dkfz.kits2021` | Abdominal CT in HU | [KiTS21](https://huggingface.co/MIC-DKFZ/nnUNet_kits2021) · CC BY-NC-SA 4.0 |
| `nnunet-mouse-tumor-ct` | `dkfz.mouse_tumor_ct` | Preclinical mouse micro-CT in HU | [MouseTumorCT](https://huggingface.co/MIC-DKFZ/nnUNet_mouse-tumor-ct) · CC BY 4.0 |
| `nnunet-mrbrains2018` | `dkfz.mrbrains2018` | `image_paths={"flair": ..., "ir": ..., "t1": ...}`: co-registered brain MRI | [MRBrainS18](https://huggingface.co/MIC-DKFZ/nnUNet_mrbrains2018) · CC BY-NC 4.0 |
| `nnunet-msd-braintumour` | `dkfz.msd_braintumour` | `image_paths={"flair": ..., "t1": ..., "t1ce": ..., "t2": ...}`: co-registered brain MRI | [MSD BrainTumour](https://huggingface.co/MIC-DKFZ/nnUNet_msd-braintumour) · CC BY-SA 4.0 |
| `nnunet-msd-heart` | `dkfz.msd_heart` | Cardiac MRI | [MSD Heart](https://huggingface.co/MIC-DKFZ/nnUNet_msd-heart) · CC BY-SA 4.0 |
| `nnunet-msd-spleen` | `dkfz.msd_spleen` | Abdominal CT in HU | [MSD Spleen](https://huggingface.co/MIC-DKFZ/nnUNet_msd-spleen) · CC BY-SA 4.0 |
| `nnunet-nih-pancreas-ct` | `dkfz.nih_pancreas_ct` | Abdominal CT in HU | [NIH Pancreas-CT](https://huggingface.co/MIC-DKFZ/nnUNet_nih-pancreas-ct) · CC BY 3.0 |
| `nnunet-nsclc-radiomics` | `dkfz.nsclc_radiomics` | Chest CT in HU | [NSCLC-Radiomics](https://huggingface.co/MIC-DKFZ/nnUNet_nsclc-radiomics) · CC BY-NC 4.0 |
| `nnunet-promise12` | `dkfz.promise12` | T2-weighted prostate MRI | [PROMISE12](https://huggingface.co/MIC-DKFZ/nnUNet_promise12) · CC BY-NC 4.0 |
| `nnunet-segthor` | `dkfz.segthor` | Chest CT in HU | [SegTHOR](https://huggingface.co/MIC-DKFZ/nnUNet_segthor) · CC BY-NC 4.0 |
| `nnunet-toothfairy3` | `dkfz.toothfairy3` | Dental CBCT in HU | [ToothFairy3](https://huggingface.co/MIC-DKFZ/nnUNet_toothfairy3) · CC BY-NC-SA 4.0 |
| `nnunet-upenn-gbm` | `dkfz.upenn_gbm` | `image_paths={"flair": ..., "t1": ..., "t1ce": ..., "t2": ...}`: co-registered brain MRI | [UPENN-GBM](https://huggingface.co/MIC-DKFZ/nnUNet_upenn-gbm) · CC BY 4.0 |
| `nnunet-verse2019` | `dkfz.verse2019` | Spine CT in HU | [VerSe 2019](https://huggingface.co/MIC-DKFZ/nnUNet_verse2019) · CC BY-SA 4.0 |
| `nnunet-verse2020` | `dkfz.verse2020` | Spine CT in HU | [VerSe 2020](https://huggingface.co/MIC-DKFZ/nnUNet_verse2020) · CC BY-NC-SA 4.0 |
| `nnunet-word` | `dkfz.word` | Abdominal CT in HU | [WORD](https://huggingface.co/MIC-DKFZ/nnUNet_word) · CC BY-NC 4.0 |
| `nnunet-autopet` | `autopet` | `image_paths={"ct": ..., "pet": ...}`: co-registered CT and SUV PET | [MedMLX/nnunet-autopet-mlx](https://huggingface.co/MedMLX/nnunet-autopet-mlx) |
| `nnunet-pancreas` | `pancreas` | `image_path`: CT | [MedMLX/nnunet-pancreas-mlx](https://huggingface.co/MedMLX/nnunet-pancreas-mlx) |
| `nnunet-brats2021` | `brats` | `image_paths={"t1": ..., "t1ce": ..., "t2": ..., "flair": ...}`: co-registered MRI | [MedMLX/nnunet-brats-mlx](https://huggingface.co/MedMLX/nnunet-brats-mlx) |
| `siam` | `siam` | `image_path`: one head MRI of any contrast, or CT | [MedMLX/siam](https://huggingface.co/MedMLX/siam) |
| `siam-v4` | `siam_v4` | `image_path`: one head MRI of any contrast, or CT | [RomainValabregue/siam-model-v04](https://huggingface.co/RomainValabregue/siam-model-v04) (selective) |
| `mrsegmentator` | `mrsegmentator` | `image_path`: MRI | Local `weights_path` only |
