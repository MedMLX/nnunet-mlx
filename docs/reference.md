# nnU-Net reference

Arguments, supported configurations, compatibility profiles and the Python API for running
your own model folders. The [README](https://github.com/MedMLX/nnunet-mlx#other-model-folders)
shows the common workflows.

## Model folder arguments

For a converted single-channel CT model, point `weights_path` at the folder
containing `plans.json` and `dataset.json`. Omit `folds` to use all numeric folds
with the requested checkpoint, falling back to `fold_all` only when no
numeric fold has it.

```python
import nnunet_mlx

result = nnunet_mlx.run(
    weights_path="mlx-model", image_paths=["ct.nii.gz"], output_dir="out"
)
print(result["outputs"]["mask"])
```

The `folds` entries in `conversion.json` are records. To select one fold,
pass its ID, for example `folds=[0]` or `folds=["all"]` for `fold_all`.

To inspect the selection, call `nnunet_mlx.auto_detect_folds("mlx-model")`.
It returns the IDs without reading the weights, and raises
`nnunet_mlx.ContractError` if no checkpoint matches or a selected fold
contains both formats.

When using `run`, catch `AssetNotReadyError` for missing checkpoints and
`InvalidInputError` for malformed fold IDs. Both are in `medmlx_core.errors`.

`nnunet_mlx.run` and `nnunet_mlx.load_model` take these arguments.

| Argument | Default | Meaning |
| --- | --- | --- |
| `weights_path` | required | Model folder root |
| `image_paths` | required | `.nii` or `.nii.gz` images, one per channel in `dataset.json` channel-index order |
| `output_dir` | required | Output directory; created if missing |
| `overwrite` | `False` | Replace existing outputs instead of refusing |
| `configuration` | `None` | Plans configuration; auto-detected from the first selected fold's checkpoint when omitted (`model predict` CLI defaults to `3d_fullres`) |
| `folds` | `None` | Every numeric fold, or `["all"]` when only `fold_all` is present; pass integers or `["all"]` |
| `checkpoint_name` | `checkpoint_final` | Checkpoint directory or v1 SafeTensors stem in each fold |
| `source_profile` | `nnunet-v2.8.1-default` | Compatibility profile, see below |
| `precision` | `fast-fp32` | `fast-fp32`, `fast-fp16`, or `source-fp32` (for supported profiles and 3D `PlainConvUNet` models) |
| `step_fraction` | `0.5` | Sliding-window step, in (0, 1] |
| `use_mirroring` | `True` | Use the checkpoint's mirroring test-time augmentation |
| `save_probabilities` | `False` | Also write probabilities and their nnU-Net properties sidecar |

The result is `{"outputs": {...}, "artifacts": {...}, "details": {...}}`. `outputs["mask"]`
is a label map on the input image's grid. With `save_probabilities`, `probabilities` and
`probability_properties` are on the image reader's array grid.

| Error | Raised when |
| :--- | :--- |
| `InvalidInputError` | An input is bad |
| `AssetNotReadyError` | The model folder is missing or mismatched |
| `ModelExecutionError` | Running fails |

## Supported configurations

| Area | Supported |
| --- | --- |
| Platform | macOS arm64 with MLX on Metal, float32, one GPU per run |
| Networks | 2D and 3D `PlainConvUNet`; residual `BasicBlockD` and `BottleneckD` encoders; up to `uint16` labels (`65,536` outputs). Scoped `fast-fp32` compilation covers `PlainConvUNet` (≤3 outputs) and 3D `BasicBlockD` residual (≤27 outputs); `source-fp32` covers 3D `PlainConvUNet` and the qualified 2D SMILE `BasicBlockD` topology |
| Configurations | `2d`, `3d_lowres`, `3d_fullres` and cascades |
| Inference | Gaussian sliding window, mirroring, fold and configuration ensembles, probability export |
| Plans | nnU-Net v2.8.1 `plans.json` and `dataset.json`, class and region heads |

Anything else fails with an error.

## Compatibility profiles

Models trained with `nnUNetTrainer` or a variant that builds the network from the plans
use the default profile. Released models from other trainers need the profile for their
exact dataset, trainer and configuration, selected with `--source-profile` or
`source_profile=`. `mrsegmentator-1.2-base` and `smile-abdomenatlasf-2d` require
`--precision source-fp32` (`precision="source-fp32"` in Python); `totalsegmentator-v2-ct`
and general 3D `PlainConvUNet` models with biased convolutions and affine instance norm
also accept `source-fp32` alongside `fast-fp32` and `fast-fp16`. Loading checks each
checkpoint's trainer, configuration and plans against the selected profile. Profiles cover
inference only.

| Profile | Architecture | Configuration | Notes |
| --- | --- | --- | --- |
| `nnunet-v2.8.1-default` ✓ | `PlainConvUNet`, residual `BasicBlockD` and `BottleneckD` | any | `nnUNetTrainer` and the trainer variants that build the network from the plans |
| `siam-0.3` ✓ | Residual `BasicBlockD` | `3d_fullres` | SIAM v0.3 (`nnUNetTrainerNoDA`); 18 outputs; `fast-fp32` or `fast-fp16`; no mirroring |
| `siam-0.4` ✓ | Residual `BasicBlockD` | `3d_lowres`, `3d_cascade_fullres`, `3d_fullres` | SIAM v0.4 (`nnUNetTrainerNoDA`); 15 tissue and sub-region models; up to 133 outputs; `fast-fp32` or `fast-fp16`; no mirroring |
| `prostate158-2d-100epochs` ✓ | Residual `BasicBlockD` | `2d` | Prostate158; up to 3 outputs |
| `chronoroot2-arabidopsis-2000epochs` ✓ | Residual `BasicBlockD` | `2d` | ChronoRoot2 plant roots; 7 outputs |
| `cads-oar258-open` ✓ | Residual `BasicBlockD` | `3d_fullres` | CADS OAR258; 30 outputs; fold `all`, no mirroring |
| `smile-abdomenatlasf-2d` ✓ | Residual `BasicBlockD` | `2d` | SMILE AbdomenAtlas; 26 outputs; requires `source-fp32`, fold `all` |
| `totalsegmentator-v2-ct` ✓ | `PlainConvUNet` | `3d_fullres` | TotalSegmentator v2 Dataset291–295, 297, 298 and the Dataset300 body model; accepts `source-fp32`, `fast-fp32`, or `fast-fp16` |
| `mrsegmentator-1.2-base` | `PlainConvUNet` | `3d_fullres_bs8` | MRSegmentator 1.2; requires `source-fp32` |
| `lion-fdg-1.0.4` | As released | `3d_fullres` | LION FDG tumor model (`nnUNetTrainerDA5`) |
| `lesiontracer-autopet3-2024` | Residual `BasicBlockD`, organ-head variant | `3d_fullres_bs3` | LesionTracer autoPET III; auxiliary organ heads are excluded at conversion |
| `prostate-mrl-no-mirroring` | As released | `3d_fullres` | Prostate MR-Linac (`nnUNetTrainerNoMirroring`) |

✓ marks profiles whose inference was compared with the upstream reference.

## Python API

```python
from nnunet_mlx import prepare_training_data, train_model

prepared = prepare_training_data("Dataset001_Example", "prepared")
checkpoint = train_model(prepared, "mlx-model", epochs=100)
```

`prepare_training_data` returns a `PreparedDataset` with its folder, split, and
selected plans. `train_model` accepts that object or its folder. Pass a
`TrainingOverrides` dictionary as `options` to configure a new run. The return
path points to the final checkpoint inside the model folder. If a new run stops
before completing its first epoch, the path has no checkpoint yet.

Training keeps the weights for each new validation best and each final epoch
in `fold_*/checkpoint_epoch_*`. The `checkpoint_best` and `checkpoint_final`
links select the current snapshots. Budget one full copy of the weights per
saved epoch.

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
