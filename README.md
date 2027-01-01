<div align="center">

# nnU-Net

Train and run nnU-Net models for 3D medical image segmentation.

[![PyPI](https://img.shields.io/pypi/v/nnunet-mlx)](https://pypi.org/project/nnunet-mlx/)
[![Python](https://img.shields.io/pypi/pyversions/nnunet-mlx)](https://pypi.org/project/nnunet-mlx/)
[![Downloads](https://raw.githubusercontent.com/MedMLX/.github/badges/nnunet-mlx.svg)](https://github.com/MedMLX/.github/blob/badges/README.md)
[![License](https://img.shields.io/badge/License-Apache_2.0_%26_MIT-blue)](https://github.com/MedMLX/nnunet-mlx/blob/v0.13.1/LICENSE)
[![Apple Silicon](https://img.shields.io/badge/Apple_Silicon-MLX-black?logo=apple)](https://github.com/ml-explore/mlx)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-weights-yellow)](https://huggingface.co/MedMLX/nnunet-liver-mlx)
[![MedMLX](https://img.shields.io/badge/MedMLX-A51C30)](https://github.com/MedMLX/medmlx)

<a href="https://medmlx.org/models/nnunet-mlx/"><img src="https://raw.githubusercontent.com/MedMLX/nnunet-mlx/main/docs/example.png" alt="nnU-Net segmentations of a liver CT and a brain tumor MRI" width="100%"></a>

<sub>Liver CT from [AMOS22](https://zenodo.org/records/7262581) and brain MRI from the [Medical Segmentation Decathlon](http://medicaldecathlon.com/). Image shared under CC BY-SA 4.0.</sub>

[Model guide](https://medmlx.org/models/nnunet-mlx/) · [Get started with MedMLX](https://medmlx.org/get-started/) · [Liver model weights](https://huggingface.co/MedMLX/nnunet-liver-mlx) · [Original model](https://github.com/MIC-DKFZ/nnUNet)

</div>

| Input | Output |
| :--- | :--- |
| NIfTI channels | Segmentation and optional probabilities |

| Task | Section |
| :--- | :--- |
| Segment a scan with a released model | [Named models](https://github.com/MedMLX/nnunet-mlx#named-models) · [DKFZ Hub models](https://github.com/MedMLX/nnunet-mlx#dkfz-hub-models) |
| Segment many scans | [Run a cohort](https://github.com/MedMLX/nnunet-mlx#run-a-cohort) |
| Train on your own data | [Train a model](https://github.com/MedMLX/nnunet-mlx#train-a-model) |
| Run a PyTorch nnU-Net v2 checkpoint on a Mac | [Convert a supported checkpoint](https://github.com/MedMLX/nnunet-mlx#convert-a-pytorch-trained-model) · [Troubleshoot MPS errors](https://medmlx.org/workflows/nnunet-checkpoints/) |
| Run an MLX model folder | [Other model folders](https://github.com/MedMLX/nnunet-mlx#other-model-folders) · [Command line](https://github.com/MedMLX/nnunet-mlx#command-line) · [Python API](https://github.com/MedMLX/nnunet-mlx#python-api) |
| Run models from an MCP client | [Use with MedMLX](https://github.com/MedMLX/nnunet-mlx#use-with-medmlx) |

| Model | Weights download | Peak MLX memory | Measured on |
| :--- | ---: | ---: | :--- |
| `nnunet-liver` | 125 MB | 5.6 GB | 768×768×101 abdominal CT |
| `nnunet-pancreas` | 410 MB | 7.2 GB | 768×768×101 abdominal CT |
| `nnunet-brats2021` | 628 MB | 7.5 GB | 240×240×155 four-sequence brain MRI |
| `nnunet-autopet` | 2.0 GB | 4.8 GB | 400×400×284 whole-body PET/CT |
| `siam` | 2.83 GB | 8.7 GB | full-head T1 MRI, five folds (40 tiles) |
| `siam-v4` | 0.4–20.4 GB (selective) | 9.9 GB | 192×192×160 T1 MRI, one fold, 0.5 mm `Head_P2` stage |

[All 82 hosted models with their memory](https://github.com/MedMLX/nnunet-mlx/blob/main/docs/models.md) (83 named runners including `mrsegmentator`, plus the `nnunet` folder runner for 84 entry points total).

## Install

Use Python 3.13 or 3.14 on an Apple Silicon Mac with Metal. In a fresh project folder,
create a virtual environment with [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install "nnunet-mlx>=0.13.1"
```

The package includes the DKFZ Hub models and SIAM v4.

Version 0.14 is not released yet. It moves the DKFZ Hub runners to
`nnunet_mlx.named_models.dkfz`, as the examples below show. In the published 0.13.1,
import each from `nnunet_mlx.named_models`, as in
`from nnunet_mlx.named_models import hepaticvessel`. To use 0.14 from a checkout of the
`dev` branch, run `uv pip install -e .` in the active environment.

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

### Optional liver validation

You can register one trusted module as the `nnunet-liver` entry point in
`nnunet_mlx.case_adapters`. The module declares `TENSORS` and implements
`predict_case(source, staged_mask, predict)`. Keep the module lightweight
because model discovery imports it.

The adapter calls `predict` once with a NIfTI-1 image, checks the labels and
geometry, saves the staged mask and returns its shape and dtype. Both `run`
and a loaded model publish the mask only after validation succeeds. Without
an adapter, both use the standard file predictor.

### Named models

Each model provides its own `run` function: most are entries in
`nnunet_mlx.named_models.dkfz`, the rest modules in `nnunet_mlx.named_models`. The
[model list](https://github.com/MedMLX/nnunet-mlx/blob/main/docs/models.md#named-model-runners)
gives every import name, its inputs and its weights, and
[model settings](https://github.com/MedMLX/nnunet-mlx/blob/main/docs/models.md#model-settings)
covers folds, labels and options for liver, pancreas, AutoPET, BraTS, MRSegmentator and SIAM.

Every `run` takes `output_dir`, `weights_path` and `overwrite`, and returns the label
map on the input grid as `outputs["mask"]`, with a `label_map` artifact listing its labels.

### DKFZ Hub models

Each DKFZ Hub runner downloads only the pinned `fold_all` checkpoint and its metadata.

- **Mirroring:** mirrored checkpoints default to the publisher's mirroring axes. Pass
  `use_mirroring=False` for one view (`nnunet-aortaseg2024` runs without mirroring).
- **Overlapping regions:** `nnunet-kits2023` decodes kidney (1), tumor (2) and cyst (3).
  `nnunet-emidec` decodes cavity (1), myocardium (2), myocardial infarction (3) and
  no-reflow (4).
- **Multi-channel runners:** `nnunet-isles2022`, `nnunet-mama-mia`, `nnunet-msd-prostate`,
  `nnunet-brain-mets-lung-mri`, `nnunet-brats2024-gli`, `nnunet-brats2024-met`,
  `nnunet-wmh2017`, `nnunet-autopet2023`, `nnunet-brats2024-africa`,
  `nnunet-brats2024-goat`, `nnunet-brats2024-ped`, `nnunet-mrbrains2018`,
  `nnunet-msd-braintumour` and `nnunet-upenn-gbm` accept co-registered NIfTI maps in
  `image_paths`.
- **Offline use:** run `nnunet-mlx download <model-id>` in advance or pass its printed
  folder as `weights_path`.

```python
from nnunet_mlx.named_models.dkfz import hepaticvessel

result = hepaticvessel.run(image_path="portal_venous.nii.gz", output_dir="vessels")
print(result["outputs"]["mask"])
```

### Run a cohort

All named DKFZ Hub models, liver, pancreas, AutoPET, BraTS, MRSegmentator and SIAM (v0.3 and v4)
support `medmlx.start_cohort` in Python, `medmlx cohort` on the command line and
`run_cohort` over MCP. Set weights and model options once in `preparation`.
Give each case a unique `case_id`, its own `output_dir` and the input fields
listed above. For SIAM v0.3, set `voxel_size` per case if needed.

For a Python loop, call the model's `load_model()` once and pass each scan to
`model.run()`. This example segments two liver CTs.

```python
from nnunet_mlx.named_models.liver import load_model

with load_model() as model:
    for name in ("a", "b"):
        model.run(image_path=f"{name}.nii.gz", output_dir=f"out/{name}")
```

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
  checkpoint changes. In 0.13.1, a refresh keeps the old folder beside its
  replacement under a hidden `.previous-` name. From 0.14, a successful refresh
  removes it unless it contains extra files or symbolic links.
- **Model selection:** `-m` takes a trained model folder instead of `-d`/`-c`/`-tr`/`-p`.
- **Other options:** `-f`, `-chk`, `-step_size`, `--disable_tta`, `--save_probabilities`,
  `--continue_prediction`, `-npp`, `-nps`, `-prev_stage_predictions`, `-num_parts`,
  `-part_id`, `--max-inflight-bytes`, and `--json`.
- **Device execution:** inference runs on Metal.

To keep a converted folder, for sharing or for the Python API:

```bash
nnunet-mlx convert nnUNet_results/Dataset003_Liver/nnUNetTrainer__nnUNetPlans__3d_fullres mlx-model
```

Conversion supports `nnUNetTrainer` and the 67 nnU-Net 2.8.1 trainer variants
(68 trainers total) that build the network from the plans (epoch counts, losses,
optimizers, augmentation, `NoMirroring`), and plans from before nnU-Net 2.4. Trainers
that build their own network, such as `nnUNetTrainerBN`, Primus or custom ones, are
rejected.

### Other model folders

Pass `weights_path`, `image_paths` and `output_dir` by keyword to `nnunet_mlx.run`
for a converted model in a [supported configuration](https://github.com/MedMLX/nnunet-mlx/blob/main/docs/reference.md#supported-configurations).
List the input NIfTI files in `dataset.json` channel-index order.

For several cases, open `nnunet_mlx.load_model(weights_path="mlx-model")` as a
context manager. Its `run` takes `image_paths`, `output_dir`, `overwrite=False`
and `save_probabilities=False`. The mask uses the input grid. Saved probabilities
use the image reader's array grid.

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

The [reference](https://github.com/MedMLX/nnunet-mlx/blob/main/docs/reference.md#model-folder-arguments) lists every argument, the result and its
errors. Released models from trainers that build their own network need a
[compatibility profile](https://github.com/MedMLX/nnunet-mlx/blob/main/docs/reference.md#compatibility-profiles).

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

Every command takes `--help`. `download`, `convert`, `predict`, `runtime info`, and the
`model` commands take `--json` for machine-readable results (`prepare-training` and `train`
do not).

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

The [reference](https://github.com/MedMLX/nnunet-mlx/blob/main/docs/reference.md#python-api) covers training from Python, `ModelFolderPredictor`
and in-memory prediction.

### Security

Inference loads weights from safetensors, never PyTorch `.pth` checkpoints. Conversion
(`nnunet-mlx convert` and `nnunet-mlx predict` with `[convert]`) reads `.pth` checkpoints
through restricted `torch.load(weights_only=True)`. nnU-Net `.pkl` sidecars go through a
restricted loader. Those checks cover structure, not provenance: use model folders and
probability files only from producers you trust. Report vulnerabilities through the
[MedMLX private reporting form](https://github.com/MedMLX/medmlx/security/advisories/new),
not a public issue.

## Use with MedMLX

Follow the [MedMLX MCP setup guide](https://github.com/MedMLX/medmlx/blob/main/docs/mcp.md) to run the named models from an MCP client.
Published weights download on first use; MRSegmentator needs a local `weights_path`.

For the CLI and MCP server, install the `segment` group in an isolated tool
environment. Skip the install if you already have `medmlx[all,mcp]`.

```sh
uv tool install --python 3.13 "medmlx[segment,mcp]>=0.17.0"
medmlx doctor nnunet-liver
medmlx describe nnunet-liver
```

Inspect the liver and tumor labels in `outputs/cli-liver/mask.nii.gz` on the source CT.

```sh
medmlx run nnunet-liver image_path=ct.nii.gz output_dir=outputs/cli-liver
```

Find a model by the structure you need and run it on one scan.

```sh
medmlx models --output-label "portal vein"
medmlx run nnunet-veela image_path=portal_venous.nii.gz output_dir=veins
```

## License

[Apache-2.0](https://github.com/MedMLX/nnunet-mlx/blob/v0.13.1/LICENSE) and [MIT](https://github.com/MedMLX/nnunet-mlx/blob/v0.13.1/THIRD_PARTY_NOTICES.md#full-license-mlx-license) (derived Metal kernels). See [third-party notices](https://github.com/MedMLX/nnunet-mlx/blob/v0.13.1/THIRD_PARTY_NOTICES.md). Model weights retain their publisher terms.
