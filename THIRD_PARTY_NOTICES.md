# Third-party notices

This repository implements compatibility with the following upstream projects.
Their licenses apply to upstream code and dependencies; this package's own
license is Apache-2.0 AND MIT (see `LICENSE` and the derived Metal kernel
notices below).

## nnU-Net

- Project: MIC-DKFZ nnU-Net
- Source: <https://github.com/MIC-DKFZ/nnUNet>
- Compatibility pin: v2.8.1,
  `468cf803df9b267150ae2b6c0c59b8ac84f16227`
- License: Apache License 2.0

Selected later changes are adapted for the MLX project without changing that
reference pin: foreground sampling store v1 at
[the September 14 merge](https://github.com/MIC-DKFZ/nnUNet/commit/ded2aa3a4c81a9caae37054224d8ebac2d19a061)
and [float32 resampling intermediates](https://github.com/MIC-DKFZ/nnUNet/commit/54c7480e2a8dc1798856b6463ca8fe11197d7e36).
Safetensors checkpoint import follows the format-v1 inference fields and tensor
references defined by [the upstream checkpoint reader](https://github.com/MIC-DKFZ/nnUNet/blob/17cb295b6258c660b7c6ea84f3bcb67f1c7a1e3f/nnunetv2/utilities/checkpoints.py).
Explicit segmentation tie-breaking follows
[the resampler at the same revision](https://github.com/MIC-DKFZ/nnUNet/blob/17cb295b6258c660b7c6ea84f3bcb67f1c7a1e3f/nnunetv2/preprocessing/resampling/default_resampling.py).

## DKFZ nnU-Net Model Hub

The named DKFZ Hub models load the publisher's full-training-set SafeTensors
checkpoints directly. Each model card lists the dataset citations and weight terms.

| Model | Weight license |
| --- | --- |
| [MSD HepaticVessel](https://huggingface.co/MIC-DKFZ/nnUNet_msd-hepaticvessel/tree/df887f3a3be3b7a3cc396cfc68556658573c2736) | CC BY-SA 4.0 |
| [VEELA](https://huggingface.co/MIC-DKFZ/nnUNet_veela/tree/552934d9fb8b694d1716f46d062b475f30f3f4a0) | CC BY-NC-SA 4.0 |
| [ATLAS 2023](https://huggingface.co/MIC-DKFZ/nnUNet_atlas2023-liver/tree/7710a8f5ceeeabfe5025dfedc9ac6ae97a59996c) | CC BY-NC-SA 4.0 |
| [AortaSeg24](https://huggingface.co/MIC-DKFZ/nnUNet_aortaseg2024/tree/da6e5bf581f58bad6542421597c50d7000facb38) | CC BY-NC 4.0 |
| [PANORAMA](https://huggingface.co/MIC-DKFZ/nnUNet_panorama/tree/d348a65ed375e28cde517514bcfc117fcc41f485) | CC BY-NC-SA 4.0 |
| [KiTS23](https://huggingface.co/MIC-DKFZ/nnUNet_kits2023/tree/85ce6e4caf808257579ffcc7d0b1d28181b53eea) | CC BY-NC-SA 4.0 |
| [KiPA22](https://huggingface.co/MIC-DKFZ/nnUNet_kipa2022/tree/e96713acbe19bc315e7ac682c96a10dcfec1b4b6) | CC BY-NC 4.0 |
| [TopCoW24](https://huggingface.co/MIC-DKFZ/nnUNet_topcow2024/tree/081fab12cb7874103edf10826ecbf3ce318366e9) | CC BY-NC 4.0 (credit USZ Neurology; commercial use requires permission) |
| [PARSE22](https://huggingface.co/MIC-DKFZ/nnUNet_parse2022/tree/1b30394595ec0d37d52631840e2839c4867c4c47) | CC BY-NC 4.0 |
| [SPIDER](https://huggingface.co/MIC-DKFZ/nnUNet_spider/tree/866f0d7f5374b6380e45bdbb04aee13126635989) | CC BY 4.0 |
| [M&Ms](https://huggingface.co/MIC-DKFZ/nnUNet_mnms/tree/56982933db7409484fec52bbfc4acf7627f7b44e) | CC BY-NC 4.0 (research use only; cite Campello et al. 2021) |
| [ImageCAS](https://huggingface.co/MIC-DKFZ/nnUNet_imagecas/tree/de476001c2d4709bf2067826fd75986420788fe6) | CC BY-NC 4.0 |
| [ISLES 2022](https://huggingface.co/MIC-DKFZ/nnUNet_isles2022/tree/3f54edfa81d380830a0e50af999bbb2096e69648) | CC BY 4.0 |
| [MAMA-MIA](https://huggingface.co/MIC-DKFZ/nnUNet_mama-mia/tree/aec34399857bd1d7961ebe840b95179ec9495d31) | CC BY-NC 4.0 |
| [LIDC-IDRI](https://huggingface.co/MIC-DKFZ/nnUNet_lidc-idri/tree/5049c0a96718c3dd897a51a3df9bb03b74721ac7) | CC BY 3.0 |
| [MSD Lung](https://huggingface.co/MIC-DKFZ/nnUNet_msd-lung/tree/583a9ce1f8ca59023671a367c09a83595a075b83) | CC BY-SA 4.0 |
| [ATM22](https://huggingface.co/MIC-DKFZ/nnUNet_atm2022/tree/01db5062f1c7401195c41ef4da04a868a25c2a2e) | CC BY-NC 4.0 |
| [AeroPath](https://huggingface.co/MIC-DKFZ/nnUNet_aeropath/tree/c17104b531ca2d07b6c4a9f1035518137e676f49) | CC BY 4.0 |
| [RibFrac](https://huggingface.co/MIC-DKFZ/nnUNet_ribfrac/tree/326bc0f7edd730b705014c50e1165ae05c5e54ef) | CC BY-NC 4.0 |
| [CirrMRI600+](https://huggingface.co/MIC-DKFZ/nnUNet_cirrmri600/tree/f76ca63ca85b63a783c8251e98f5b280a202dc83) | CC BY 4.0 |
| [LLD-MMRI](https://huggingface.co/MIC-DKFZ/nnUNet_lld-mmri/tree/b28eefddb6ab02bb0e2ed5eca894d52f8fc01c7b) | CC BY-NC 4.0 |
| [TriALS 2025 Task 3](https://huggingface.co/MIC-DKFZ/nnUNet_trials2025-task3/tree/a4f5af61ed889a1400e5dc7632a47433a06a2bbb) | CC BY-NC 4.0 |
| [MRE-Bowel](https://huggingface.co/MIC-DKFZ/nnUNet_mre-bowel/tree/2ecc2a528412d38db795d4a3007ed253305be1bf) | CC BY 4.0 |
| [MSD Colon](https://huggingface.co/MIC-DKFZ/nnUNet_msd-colon/tree/99587ff9d151b943062b6fa783aa494b0f1fdbbd) | CC BY-SA 4.0 |
| [NCI-ISBI 2013](https://huggingface.co/MIC-DKFZ/nnUNet_nci-isbi2013/tree/9bf5989c2c3dd9fa6f173dad3e8561bbc8c99ef1) | CC BY 3.0 |
| [MSD Prostate](https://huggingface.co/MIC-DKFZ/nnUNet_msd-prostate/tree/f7159ca1f3ee756fe75a05c07f4b7731d9ab233c) | CC BY-SA 4.0 |
| [FedBCa](https://huggingface.co/MIC-DKFZ/nnUNet_fedbca/tree/aeb2b6743a636458372a0dc3e59cd167d6581ba3) | CC BY 4.0 |
| [CC-Tumor-Heterogeneity](https://huggingface.co/MIC-DKFZ/nnUNet_cc-tumor-heterogeneity/tree/5bec3e07d0c36fd9af061923977bcb1e0c68d2f3) | CC BY 4.0 |
| [Adrenal-ACC-Ki67-Seg](https://huggingface.co/MIC-DKFZ/nnUNet_adrenal-acc-ki67/tree/04b83e3af6b5a7e3803e0d40ec0fa0be5d7307ca) | CC BY 4.0 |
| [Brain-Mets-Lung-MRI](https://huggingface.co/MIC-DKFZ/nnUNet_brain-mets-lung-mri/tree/260155bdeece787e054b3cc882f50315e84d75b8) | CC BY 4.0 |
| [BraTS 2024 MEN-RT](https://huggingface.co/MIC-DKFZ/nnUNet_brats2024-men-rt/tree/d7d17aa6faec66dcc66246f99e7aa248b1296163) | CC BY-NC 4.0 |
| [BraTS 2024 GLI](https://huggingface.co/MIC-DKFZ/nnUNet_brats2024-gli/tree/cda8fd13175a76a756305dd133caa46c5355ede8) | CC BY-NC 4.0 |
| [BraTS 2024 MET](https://huggingface.co/MIC-DKFZ/nnUNet_brats2024-met/tree/9e94a8a2bf592f597f56e5fe450378081db78b18) | CC BY-NC 4.0 (research and educational use only; cite UCSF-BMSR) |
| [WMH 2017](https://huggingface.co/MIC-DKFZ/nnUNet_wmh2017/tree/39304d450d63fb1269e177edb3ebe322e9f87e3d) | CC BY-NC 4.0 |
| [crossMoDA 2022](https://huggingface.co/MIC-DKFZ/nnUNet_crossmoda2022-cet1/tree/488e1840016a284c44cbaee521e477dbfb968d2a) | CC BY-NC-SA 4.0 |
| [TOM500](https://huggingface.co/MIC-DKFZ/nnUNet_tom500/tree/0fa6af86285442ac7a56bd25d6f0bc15236ef880) | CC0 1.0 |
| [ToothFairy2](https://huggingface.co/MIC-DKFZ/nnUNet_toothfairy2/tree/78415961a2670ca3fd8e9942d50b084994dab6e0) | CC BY-SA 4.0 |
| [PDDCA](https://huggingface.co/MIC-DKFZ/nnUNet_pddca/tree/5ae9d7916a1557bfdec2c67cbbd306a44b28ecfe) | CC BY-NC 4.0 |
| [EMIDEC](https://huggingface.co/MIC-DKFZ/nnUNet_emidec/tree/19dd9f0c1da05220d31bab454a9e85ba45a4c55d) | CC BY-NC-SA 4.0 |
| [Soft-Tissue-Sarcoma](https://huggingface.co/MIC-DKFZ/nnUNet_soft-tissue-sarcoma/tree/8a80a69f4efa242eb8b54886695a589c127bca39) | CC BY 3.0 |
| [MSD Hippocampus](https://huggingface.co/MIC-DKFZ/nnUNet_msd-hippocampus/tree/8ae0a40d04264b3f47acb769506a0a6d7ad4b79b) | CC BY-SA 4.0 |
| [ACDC](https://huggingface.co/MIC-DKFZ/nnUNet_acdc/tree/afeaf6fc5ad480f5e14ef0c5bf53705f804f7644) | CC BY-NC-SA 4.0 |
| [AIIB23](https://huggingface.co/MIC-DKFZ/nnUNet_aiib2023/tree/d6f39ebe4e6c49a783512c770c2f7217e46f4d98) | CC BY-NC-ND 4.0 |
| [AMOS 2022](https://huggingface.co/MIC-DKFZ/nnUNet_amos2022/tree/69ebdbc233d5c6b1208d4a308a1645a661d5884d) | CC BY 4.0 |
| [ATLAS 2022](https://huggingface.co/MIC-DKFZ/nnUNet_atlas2022-stroke/tree/3f17918b842298d913ad174272f0503ff7ef3bac) | CC BY-NC 4.0 |
| [AtriaSeg 2018](https://huggingface.co/MIC-DKFZ/nnUNet_atriaseg2018/tree/5e77dc50e55a6459d605e644935a4d8dfbcf1e19) | CC BY-NC 4.0 |
| [AutoPET II 2023](https://huggingface.co/MIC-DKFZ/nnUNet_autopet2023/tree/7bcc589f7ebf5affa4e728882e76d100b7777dc9) | CC BY-NC 4.0 |
| [BraTS 2024 Africa](https://huggingface.co/MIC-DKFZ/nnUNet_brats2024-africa/tree/2089efec67f01d0cc875fecb5ecd6aca4d7b1e64) | CC BY-NC 4.0 |
| [BraTS 2024 GoAT](https://huggingface.co/MIC-DKFZ/nnUNet_brats2024-goat/tree/7de19c23498fdbda457e45ce2831cef56afb1995) | CC BY-NC 4.0 |
| [BraTS 2024 PED](https://huggingface.co/MIC-DKFZ/nnUNet_brats2024-ped/tree/e32fd4c3d2ba19674dc9143c44b7c917b08e91a1) | CC BY-NC 4.0 |
| [BTCV](https://huggingface.co/MIC-DKFZ/nnUNet_btcv/tree/5b4219bb5ff037b3b1eb4533f417f7a45e1ca99a) | CC BY-NC 4.0 |
| [CARE 2025 WHS](https://huggingface.co/MIC-DKFZ/nnUNet_care2025-whs/tree/ce0d59bf5737878e33e4dc949a90e505e7ed056a) | CC BY-NC-ND 4.0 |
| [CHAOS MRI](https://huggingface.co/MIC-DKFZ/nnUNet_chaos-mri/tree/c151b3377b809ea077258599cc17b58b0ce0302e) | CC BY-NC-SA 4.0 |
| [COVID-19-20](https://huggingface.co/MIC-DKFZ/nnUNet_covid-19-20/tree/ba04c2cfcb80dc6151424516f04a81bf7d6620c2) | CC BY 4.0 |
| [CTSpine1K](https://huggingface.co/MIC-DKFZ/nnUNet_ctspine1k/tree/8ddd0c4737ebca3252eb376a6d98d304deaee9dc) | CC BY-NC-SA 4.0 |
| [CURVAS](https://huggingface.co/MIC-DKFZ/nnUNet_curvas/tree/0582a63f63892877ed48a0d381cbd724d42b150d) | CC BY-NC 4.0 |
| [Duke Liver](https://huggingface.co/MIC-DKFZ/nnUNet_duke-liver/tree/0df9b6f1b6edf12e38e85f73ef9576f508d91f01) | CC BY-NC 4.0 |
| [Enhance-PET 1.6k CT](https://huggingface.co/MIC-DKFZ/nnUNet_enhance-pet-1-6k-ct/tree/dbfd090e9c64b6a7f43e5c2ceaf8419c6e7847eb) | CC BY 4.0 |
| [FLARE 2022](https://huggingface.co/MIC-DKFZ/nnUNet_flare2022/tree/7660aeaa2e7dcdcc42f8d8b8e766d194449161a8) | CC BY-NC-SA 4.0 |
| [HaN-Seg CT](https://huggingface.co/MIC-DKFZ/nnUNet_hanseg-ct/tree/175545f58ebb904e3adff54f8bc18c660ca2f7e3) | CC BY-NC 4.0 |
| [KiTS19](https://huggingface.co/MIC-DKFZ/nnUNet_kits2019/tree/ed32588556da7e6f96e340ded65352f25c266b71) | CC BY-NC-SA 4.0 |
| [KiTS21](https://huggingface.co/MIC-DKFZ/nnUNet_kits2021/tree/f47875527029c2ae1616a89847ccff590204ff41) | CC BY-NC-SA 4.0 |
| [MouseTumorCT](https://huggingface.co/MIC-DKFZ/nnUNet_mouse-tumor-ct/tree/2b801043342c8e265a8b48bdb881977afb1ae793) | CC BY 4.0 |
| [MRBrainS18](https://huggingface.co/MIC-DKFZ/nnUNet_mrbrains2018/tree/7244ee82d840fa8df382624e35ec181a9db90e01) | CC BY-NC 4.0 |
| [MSD BrainTumour](https://huggingface.co/MIC-DKFZ/nnUNet_msd-braintumour/tree/b95a4b294635f2b586e86d2a6d3ed77be26ad363) | CC BY-SA 4.0 |
| [MSD Heart](https://huggingface.co/MIC-DKFZ/nnUNet_msd-heart/tree/d4cbdf8c1b3fea2339b2647673994458ca11ffe5) | CC BY-SA 4.0 |
| [MSD Spleen](https://huggingface.co/MIC-DKFZ/nnUNet_msd-spleen/tree/56074c79848f6ae4b3b4fbacea7acb2f7bf5b23e) | CC BY-SA 4.0 |
| [NIH Pancreas-CT](https://huggingface.co/MIC-DKFZ/nnUNet_nih-pancreas-ct/tree/246acb8c543f46504d7c0acf677e8ab59e84766e) | CC BY 3.0 |
| [NSCLC-Radiomics](https://huggingface.co/MIC-DKFZ/nnUNet_nsclc-radiomics/tree/aa4d4bfa982ba5e5a4b63ddc05143093f84c86c0) | CC BY-NC 4.0 |
| [PROMISE12](https://huggingface.co/MIC-DKFZ/nnUNet_promise12/tree/8e6f9aa59728997acb83f1969b4cb1d3dbd0b061) | CC BY-NC 4.0 |
| [SegTHOR](https://huggingface.co/MIC-DKFZ/nnUNet_segthor/tree/62fe12ada2848bf66b2d67bfa4c01d46f876fd7c) | CC BY-NC 4.0 |
| [ToothFairy3](https://huggingface.co/MIC-DKFZ/nnUNet_toothfairy3/tree/1273774e49babf0779c6c4ca9a0b4a5593052edd) | CC BY-NC-SA 4.0 |
| [UPENN-GBM](https://huggingface.co/MIC-DKFZ/nnUNet_upenn-gbm/tree/1e3613c77b5ec2ba578619891e9f32d8762ec8e1) | CC BY 4.0 |
| [VerSe 2019](https://huggingface.co/MIC-DKFZ/nnUNet_verse2019/tree/11ef6c263c129458965151cceb18017aa1286577) | CC BY-SA 4.0 |
| [VerSe 2020](https://huggingface.co/MIC-DKFZ/nnUNet_verse2020/tree/3103cc739400250f1b047fe5ddb6e562855a4567) | CC BY-NC-SA 4.0 |
| [WORD](https://huggingface.co/MIC-DKFZ/nnUNet_word/tree/e160b9f812e88d8c052678beae7526394f5c33d1) | CC BY-NC 4.0 |

## batchgenerators

- Project: MIC-DKFZ batchgenerators
- Source: <https://github.com/MIC-DKFZ/batchgenerators>
- Label-indicator argmax and tie-breaking reference: 0.25.5
- License: Apache License 2.0

## dynamic-network-architectures

- Project: MIC-DKFZ dynamic-network-architectures
- Source: <https://github.com/MIC-DKFZ/dynamic-network-architectures>
- Reference pin: v0.4.4, `d35f85c7b92cbf3e9443b412fdc7c81f8e2e7b12`
- License: Apache License 2.0

## MLX

- Project: Apple MLX
- Source: <https://github.com/ml-explore/mlx>
- Historical MLX reference recorded for this port: v0.32.3,
  `64ea011cb65f14d9ce2737e60db9a4ae91ed7441`
- Declared runtime dependency: `mlx>=0.32.5,<0.33` (see `pyproject.toml`).
  This runtime version is separate from the historical source reference above.
- Derived kernels retain Apple copyright and MIT terms.
- License: MIT

## SIAM

- Project: SIAM (Segment It All Model)
- Source: <https://github.com/romainVala/SIAM>
- Compatibility pin (v0.4): tag `v0.4`
  (`44c72643424f19cadc41885b7871830929d6bec9`, with upstream nnU-Net v2.9.0
  safetensors checkpoint format at commit
  `9920db74331c3a8a6813357c9ba4fde5e5104998`)
- Code license: Apache License 2.0
- Bundled label tables and Slicer assets:
  `src/nnunet_mlx/siam_v4/labels/All_lab_Allen_remaps.csv`,
  `src/nnunet_mlx/siam_v4/labels/All_lab_AssN_remaps.csv`,
  `src/nnunet_mlx/siam_v4/labels/All_lab_Allen_remaps_colormap1.ctbl`,
  `src/nnunet_mlx/siam_v4/labels/All_lab_AssN_remaps_colormap1.ctbl`,
  `src/nnunet_mlx/siam_v4/labels/tissue_V04_colormap1.ctbl`,
  `src/nnunet_mlx/siam_v4/labels/vascular_Lobes_colormap1.ctbl`, and
  `src/nnunet_mlx/siam_v4/labels/open_scene.py.template` (extracted from
  `SIAMpred/slicer_scene.py`'s `OPEN_SCRIPT`) match upstream SIAM `v0.4`
  (`44c72643424f19cadc41885b7871830929d6bec9`) verbatim under Apache 2.0.
- Pretrained v0.4 weights:
  <https://huggingface.co/RomainValabregue/siam-model-v04> at pinned revision
  `e8f482dbae230d2b7276cfd1f9ec5942cb6ab781`. That Hugging Face repository
  publishes no `LICENSE` file or model card; weights are fetched selectively from
  upstream at runtime and are not redistributed by this repository.

Pretrained nnU-Net weights remain subject to the licenses and terms of their
training datasets and distributors. This repository does not redistribute
weights.

## Project notice

nnU-Net MLX

This product includes software developed by Joseph Sandoval and is licensed
under the Apache License, Version 2.0 (see LICENSE), with derived Metal kernels
in src/nnunet_mlx/kernels/ derived in part from Apple MLX, Copyright 2023 Apple Inc.,
licensed under the MIT License (reproduced below).

See THIRD_PARTY_NOTICES.md for the upstream projects this software is
compatible with.


## Example images

`docs/example.png` is derived from an
[AMOS22](https://zenodo.org/records/7262581) CT and a
[Medical Segmentation Decathlon](http://medicaldecathlon.com/) brain MRI
(CC BY-SA 4.0). The AMOS22 Zenodo record lists CC BY 4.0, while the dataset's
own metadata lists CC BY-SA 4.0. The derived `docs/example.png` is shared
under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) pending
clarification of the AMOS22 terms. These images retain their own terms;
this repository's Apache-2.0 license does not relicense them.

## Full license: MLX-LICENSE

MIT License

Copyright © 2023 Apple Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
