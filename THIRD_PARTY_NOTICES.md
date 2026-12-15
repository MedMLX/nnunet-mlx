# Third-party notices

This repository implements compatibility with the following upstream projects.
Their licenses apply to upstream code and dependencies; the repository's own
license remains in `LICENSE`.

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
- Declared runtime dependency: `mlx==0.32.5` (see `pyproject.toml`).
  This runtime version is separate from the historical source reference above.
- Derived kernels retain Apple copyright and MIT terms.
- License: MIT

## SIAM

- Project: SIAM (Segment It All Model)
- Source: <https://github.com/romainVala/SIAM>
- Compatibility pin (v0.4): commit
  `0d3e032a8bd74ceb56683d9defab696406284abd` (with upstream nnU-Net v2.9.0
  safetensors checkpoint format at commit
  `9920db74331c3a8a6813357c9ba4fde5e5104998`)
- Code license: Apache License 2.0
- Bundled label tables: `src/nnunet_mlx/siam_v4/labels/All_lab_Allen_remaps.csv`
  and `src/nnunet_mlx/siam_v4/labels/All_lab_AssN_remaps.csv` are copied verbatim
  from SIAM commit `0d3e032a8bd74ceb56683d9defab696406284abd` under Apache 2.0.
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
under the Apache License, Version 2.0 (see LICENSE).

Kernels in src/nnunet_mlx/kernels/ are derived in part from Apple MLX,
Copyright 2023 Apple Inc., licensed under the MIT License
(see THIRD_PARTY_NOTICES.md).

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
