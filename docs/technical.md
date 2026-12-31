# Technical notes

## Native training

The native planner uses the training split to choose median voxel spacing and patch
geometry. For CT channels it pools equal-sized samples of annotated foreground
from the training cases and stores the mean, standard deviation, and 0.5th and
99.5th percentiles in the plans. Validation and inference reuse the same fit.
The trainer reads memory-mapped cases, samples foreground patches, and
prefetches one batch. AdamW trains the encoder, decoder, and full-resolution
segmentation head using Dice and cross-entropy. For class targets,
cross-entropy weights each class by the inverse square root of its annotated
voxel count in the batch. Class targets use indexed reductions without a dense
one-hot tensor. Region targets use independent sigmoid outputs and binary
cross-entropy.
The plans' `batch_dice` setting controls whether soft Dice pools voxels across
each batch or computes Dice per patch.

FP32 is the default. BF16 reduces convolution and activation precision while
keeping the loss, normalization statistics, parameters, and optimizer state in FP32.
Use `--recompute` to rebuild encoder and decoder stage activations during backward.
The resume file stores the last completed epoch, model weights, and optimizer state.
Resumed runs retain their recorded class weighting.
Validation pools Dice over held-out cases on the preprocessed grid with mirroring
disabled. The final model folder can be passed directly to `model predict-folder`.
The best checkpoint uses the mean of the pooled foreground Dice scores by default.
For mutually exclusive class targets with a validation split, `--best-label 2`
selects the best checkpoint by label 2's pooled validation Dice. A missing score
does not replace the current best. The choice is fixed when training starts and
does not affect `--focus-label` sampling or the final checkpoint.
The cosine schedule retains its original step budget across resume and holds at
5% of the configured learning rate after that budget.

The M5 Max test used one 64³ batch-one crop from the HCC-TACE-Seg `HCC_063` CT and
liver mask. MLX 0.32.5 ran with `MLX_ENABLE_TF32=0`. Each value is a median across
eight interleaved runs. Update time includes forward, backward, clipping, AdamW,
and synchronization.

| Training mode | Warm update (ms) | Peak MLX allocation (GiB) |
| :--- | ---: | ---: |
| Eager FP32 | 56.7 | 2.73 |
| Compiled FP32 | 44.4 | 3.97 |
| Compiled BF16 | 35.9 | 2.26 |
| Compiled BF16 with recomputation | 43.1 | 1.63 |

### Selective activation recomputation

`--recompute-stages N` selects the highest-resolution stages in each path. The
residual stem is included when recomputation is enabled. The six-round paired
measurements below used a 96³ batch-one Decathlon CT patch per task, compiled
BF16 on M5 Max and MLX 0.32.5, with `MLX_ENABLE_TF32=0`.

| Task | Stages per path | Warm update (ms) | Peak MLX allocation (GiB) |
| :--- | ---: | ---: | ---: |
| Liver | 0 | 115.7 | 4.50 |
| Liver | 2 | 130.1 | 3.57 |
| Pancreas | 0 | 114.5 | 4.45 |
| Pancreas | 2 | 127.2 | 3.10 |

### Pancreas loss comparison

Three runs used the same 80 training and five validation cases from Decathlon
Task07, CT normalization, 2 mm spacing, 80×96×96 patches, and seed 506.
Each ran 2,400 updates on M5 Max with MLX 0.32.5, compiled BF16, batch size one,
one recomputed stage per path, in-plane augmentation, label 2 sampling, and
cosine decay. Evaluation used whole validation volumes on the preprocessed grid.

Each row reports the checkpoint with the highest mean pooled foreground Dice.

| Objective | Best epoch | Pancreas Dice | Tumor Dice | Wall time (s) | Peak MLX (GiB) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Unweighted cross-entropy | 24 | 0.557 | 0.000 | 310 | 3.53 |
| Unweighted cross-entropy with deep supervision | 24 | 0.570 | 0.000 | 324 | 3.41 |
| Class-weighted cross-entropy | 21 | 0.605 | 0.400 | 317 | 3.53 |

Class-weighted cross-entropy first produced tumor overlap after 900 updates.
The comparison used one seed and a single validation split.

### Pancreas spacing comparison

Both arms used the same 80 training scans, CT intensity fit, network topology,
seed, and 2,400-update schedule. Patches covered 160×192×192 mm in both arms.
The highest patient-mean tumor Dice across four validation milestones selected
each checkpoint. Five reserved cases were evaluated after selection. All
scores below use the production label predictions on the original NIfTI grid.

| Spacing (mm) | Patch | Validation tumor Dice | Reserved tumor Dice | Reserved pancreas Dice | Reserved lesions detected | Training (s) | Peak MLX (GiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2×2×2 | 80×96×96 | 0.331 | 0.108 | 0.526 | 3/5 | 267 | 3.53 |
| 2×1.5×1.5 | 80×128×128 | 0.195 | 0.067 | 0.556 | 2/5 | 488 | 4.27 |

Both selected checkpoints came from epoch 24. Dice is averaged across patients.
Lesion detection requires overlap with at least 10% of a six-connected reference component.
Training time excludes validation and checkpoint export.

### Decathlon convergence pilot

The liver and pancreas pilots each used 20 training, five validation, and five
held-out patients from the labeled Decathlon cases. All images were resampled
to 2 mm isotropic spacing. Runs used compiled BF16, batch size one, 100 updates
per epoch, and whole-volume validation every three epochs. The same patient
splits and initialization seed were used across recipes.

The table reports pairs of Dice scores at the epoch with the highest mean pooled
foreground Dice within 1,200 updates. Liver selected warmup and decay, lesion-focused
sampling, in-plane rotations, and balanced cross-entropy. Pancreas selected the
same recipe with unweighted cross-entropy.

| Task | Recipe | Patch | Organ Dice | Tumor Dice | Time (s) | Peak MLX (GiB) | Peak process footprint (GiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Liver | Baseline | 64³ | 0.439 | 0.000 | 72.4 | 2.31 | 4.32 |
| Liver | Selected | 64³ | 0.701 | 0.208 | 72.1 | 2.31 | 4.34 |
| Liver | Selected, two recomputed stages | 96³ | 0.840 | 0.000 | 190.5 | 3.63 | 8.05 |
| Pancreas | Baseline | 64³ | 0.068 | 0.000 | 72.3 | 1.87 | 4.68 |
| Pancreas | Selected | 64³ | 0.178 | 0.000 | 74.1 | 1.87 | 4.68 |
| Pancreas | Selected, two recomputed stages | 96³ | 0.331 | 0.000 | 187.4 | 3.16 | 9.00 |

The extended 64³ comparison stopped at the first validation with organ Dice of
at least 0.75 for liver or 0.55 for pancreas, up to 3,000 updates. Baseline times
sum the active segments before and after resume. Time includes validation and
checkpoint writes. The 96³ trials retained the 1,200-update budget.

| Task | Recipe | Patch | Time to target (s) | Highest validation organ Dice |
| :--- | :--- | ---: | ---: | ---: |
| Liver | Baseline | 64³ | >179.1 | 0.670 |
| Liver | Selected | 64³ | 125.3 | 0.755 |
| Liver | Selected, two recomputed stages | 96³ | 143.6 | 0.840 |
| Pancreas | Baseline | 64³ | >174.8 | 0.132 |
| Pancreas | Selected | 64³ | >175.5 | 0.338 |
| Pancreas | Selected, two recomputed stages | 96³ | >187.4 | 0.331 |

The validation-selected checkpoints were evaluated on the five held-out patients
per task. Dice and surface Dice are patient means on the preprocessed grid.
Surface Dice uses voxel centers and a 2 mm tolerance. Lesion detection requires
prediction of at least 10% of the voxels in a six-connected reference lesion.

| Task | Recipe | Patch | Organ Dice | Organ surface Dice | Tumor Dice | Tumor surface Dice | Lesions detected |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Liver | Extended baseline | 64³ | 0.684 | 0.233 | 0.033 | 0.052 | 4/45 |
| Liver | Extended selected | 64³ | 0.792 | 0.440 | 0.273 | 0.183 | 13/45 |
| Liver | Selected, two recomputed stages | 96³ | 0.870 | 0.559 | 0.000 | 0.000 | 0/45 |
| Pancreas | Extended baseline | 64³ | 0.098 | 0.077 | 0.000 | 0.000 | 0/5 |
| Pancreas | Extended selected | 64³ | 0.259 | 0.191 | 0.000 | 0.000 | 0/5 |
| Pancreas | Selected, two recomputed stages | 96³ | 0.326 | 0.202 | 0.000 | 0.000 | 0/5 |

## Accumulation, compilation and arithmetic

The MedMLX runners and the CLI's `predict` and `predict-folder` compute the same thing:
uncompiled models, with sliding windows and folds accumulated in float16 as nnU-Net v2.8.1
does. The logits stay float16 into restoration, where spline resampling interpolates in
float64 and rounds back to float16 before the softmax or argmax, again as nnU-Net does; at
near ties the first class wins. `ModelFolderPredictor` used directly accumulates in float32.
Its `compile_models=True` compiles only where that reproduces uncompiled results exactly:
`PlainConvUNet` with up to 3 outputs, and the final upsampling of 3D residual `BasicBlockD`
models with up to 27 outputs. `PlainConvUNet` inputs whose packed convolutions need more than
one slab, such as 192³ patches, run uncompiled. Compilation is off by default because it is no faster than
the fused native kernels (128³ forward, M5 Max: 96.8 vs 98.2 ms uncompiled vs compiled for
the liver `PlainConvUNet`).

Compilation requires fixed model state. Checkpoint-backed multi-fold bundles reject
`compile_models=True` with a specific error because their shared weights change between folds.
Prediction results record `accumulation` and `decoding`; MedMLX returns these in
`details`, together with `save_probabilities`. Decoding is `logit-argmax`,
`softmax-argmax`, or `sigmoid-region-threshold`.

`--precision source-fp32` (`precision="source-fp32"`) still runs entirely in
MLX on Metal. It selects local kernels that sum float32 values in the pinned PyTorch CPU
order, which some released models need to reproduce their reference labels exactly. It
disables model compilation. `mrsegmentator-1.2-base` and `smile-abdomenatlasf-2d` require
`source-fp32` exclusively and reject other precisions; `totalsegmentator-v2-ct` and 3D
`PlainConvUNet` models with biased convolutions and affine instance norm (such as
`nnunet-v2.8.1-default`, excluding native `nnUNetTrainerMLX`) accept `source-fp32`
alongside `fast-fp32` and `fast-fp16`. `ResidualEncoderUNet` accepts `source-fp32` only
for the qualified 2D SMILE topology (26 outputs, 1×640×640×1), so 3D residual models such
as `siam-0.3` and `siam-0.4` reject it.

## Compatibility profiles

Loading checks each checkpoint's trainer, configuration and plans against the selected
profile. Profiles cover inference only, not training or segmentation quality. Profiles
without a ✓ in the
[compatibility profiles table](https://github.com/MedMLX/nnunet-mlx/blob/main/docs/reference.md#compatibility-profiles)
are accepted and run within the supported configurations, without a published full-model
comparison.

Accepted convolution kernels are positive and odd, and LeakyReLU slopes are in [0, 1].
These bounds keep padding and fused activation semantics aligned with the pinned architecture.

The original TotalSegmentator `v2.0.0-weights` plans use older architecture fields. For
the `totalsegmentator-v2-ct` identities the architecture is reconstructed in memory with
the pinned nnU-Net defaults, and the plans files are unchanged.

## Model folder contract

`dataset.json` must define `channel_names`. Labels must be consecutive non-negative
integers or ASCII decimal strings; boolean, fractional, padded and Unicode values are
rejected even where upstream's `int()` accepts them. `conversion.json` is optional export
metadata: inference does not read it, and `read_conversion_manifest` validates it and its
payload files only for inspection.

The automatic conversion cache also checks the complete source plans and dataset JSON,
a conversion-contract version, checkpoint size/mtime and cached payload availability.
Changing metadata rebuilds the conversion even when the checkpoint is unchanged.
No content digests are required.

`details.weights_revision` records the downloaded Hugging Face commit, or `null` for a
folder without a MedMLX download record.

## Outputs

| Role | File | Content |
| --- | --- | --- |
| `mask` | `mask.nii.gz` (`mask.nii` when `dataset.json` says so) | Label map with the input image's shape and geometry |
| `probabilities` | `probabilities.npz` | Channel-first class or region probabilities (`save_probabilities` only) |
| `probability_properties` | `probabilities.pkl` | nnU-Net properties for the probability grid (`save_probabilities` only) |

Probabilities stay on the image reader's array grid; read them with their properties
sidecar. As in nnU-Net, requesting probabilities makes class models take the argmax after
float32 softmax rather than of the logits, so near ties can segment differently.

Saved probability metadata records the array shape, ZYX axis convention and active
Nibabel array affine. Ensembling compares active reader grids as well as original
geometry and rejects native/reoriented arrays that do not align.
All file-based prediction APIs publish staged outputs through one
helper. The completion receipt is written under the final names last. Overwrites remove
obsolete probability sidecars; `overwrite=False` protects the complete generation and
uses no-clobber publication, including on exFAT and FAT drives. Outputs that alias inputs,
including hardlinks, are rejected, as are cases whose names would share one output file.
`details` holds the `dataset.json` label table, `output_kind` (`binary_mask` or
`label_map`), the selected options, checkpoint signatures and timings. The Python runner
does not expose cascade stages; use the CLI's `--previous-stage`.

Errors are [medmlx-core](https://github.com/MedMLX/medmlx/tree/main/packages/core) types,
each chaining the package's `ContractError`: `InvalidInputError` for bad images, options
or existing outputs; `AssetNotReadyError` for a missing, malformed or mismatched model
folder; `MissingDependencyError` when the pinned MLX or a Metal device is unavailable; and
`ModelExecutionError` when reading, predicting or writing the case fails, including a
channel-count mismatch.

## Folder prediction, ensembling and postprocessing

`predict-folder --continue-existing` skips cases with matching completion receipts and
replaces stale ones; it cannot be combined with `--overwrite`. For local resume, inputs
and checkpoint weights are compared by size, modification time, device, inode, and
change time, so replacing a file with a timestamp-preserving copy invalidates the result.
These are not content hashes or portable source identities. Exported file signatures are
size and modification time. Receipts written by v0.12.0 or earlier rerun once on resume,
and probability files saved with them must be predicted again before ensembling.
Reload a long-lived model bundle after replacing its weights. A multi-fold bundle checks
the validated file metadata before and after switching folds; it does not check weights
that remain resident.

`ensemble` averages saved probabilities in `--input-folder` order and decodes the labels,
as nnU-Net's folder ensemble does. Save predictions with `--save-probabilities` first and
pass `--plans-json` and `--dataset-json` from the model folder. Every folder must hold the
same `.npz` cases, each with its `.pkl` sidecar, on the same grid.

`apply-postprocessing` applies a released model's `postprocessing.pkl` to exported
segmentations, as `nnUNetv2_apply_postprocessing` does. With `--overwrite`, the output
folder can be the input folder. Prediction never applies it automatically.

For a cascade, each file in the `--previous-stage-folder` must match its case name exactly,
including capitalization. File endings can be in lower or upper case, but not mixed.

## Untrusted files

Inference loads safetensors weights, never PyTorch `.pth` checkpoints. nnU-Net's `.pkl`
sidecars (case properties and probability metadata) are read by a restricted loader that
accepts plain Python containers and non-object NumPy metadata up to 64 MiB, and rejects
executable globals, extension and persistent-ID opcodes, object arrays, recursion and
trailing data. A released `postprocessing.pkl` may hold one payload up to 1 MiB naming
the one supported upstream postprocessing function. These checks cover structure, not
provenance.

## CT normalization comparison

CT normalization uses NumPy clipping, subtraction and division before resampling.
A tested no-resampling route retained normalization, padding and patch extraction in
MLX and was not adopted because the complete-prediction comparison below found no
reliable end-to-end benefit.

The experiment supported CT-only, non-cascade cases whose target shape matched
the cropped input. Validated parameters were passed per channel as a float32
array containing `[lower, upper, mean, max(std, 1e-8)]`. One compiled function
specialized on input shape and dtype, with statistics kept as explicit inputs.
Padding used normalized zero, as in the host path.

Measured on Apple M5 Max (128 GB), macOS 27.2, Python
3.13.18 and MLX 0.32.4 on Metal. HCC-TACE HCC-063 CT supplied 25,952,256
float32 voxels. Liver checkpoint statistics were lower -15 HU, upper 197 HU,
mean 99.48019 HU and standard deviation 37.138412 HU. Six paired fresh-process
rounds used synchronized outputs, 0.1 s discarded warmup and 12 timed calls for
arithmetic or 10 for preprocessing. Metal startup was warmed separately;
first calls include shape compilation, while imports and input loading are excluded.

| Operation | First call (ms) | Warm median (ms) | Peak added process memory (MB) |
| --- | ---: | ---: | ---: |
| NumPy CT arithmetic | 17.56 | 21.51 | 99.1 |
| Eager MLX CT arithmetic, device inputs | 47.14 | 1.74 | 111.7 |
| Compiled MLX CT arithmetic, device inputs | 45.93 | 0.56 | 210.3 |
| Host preprocessing plus MLX upload | 58.85 | 65.77 | 198.2 |
| Preprocessing with compiled MLX normalization | 129.38 | 23.66 | 309.9 |

The preprocessing comparison assigned model-grid spacing to the source array to
isolate the no-resampling route. Both arithmetic and full preprocessing matched
NumPy exactly across all 25,952,256 values. A separate real HU crop of shape
`(1, 32, 64, 64)`, padded to the liver checkpoint's 128³ patch, produced identical
final logits and labels with fold 0, mirroring disabled and nnU-Net float16
accumulation. Additional parity checks covered overlapping 2-D/3-D tiles,
padding, mirroring, two folds and the standard-deviation floor against pinned
nnU-Net 2.8.1. The compiled variant improved warmed preprocessing while
increasing first-call latency and process memory for this workload.

### Complete prediction on three real CT volumes

A follow-up used six paired runs on the same Mac and runtime,
with liver fold 0, 128³ patches, step fraction 0.5, float32 network arithmetic,
float16 accumulation, model compilation disabled and mirroring disabled. Timings
include file reading through segmentation export, with model loading excluded.
Each fresh process predicted the three cases in table order, so the first case
includes network startup and later cases introduce new normalization shapes.

The inputs were full CT volumes resampled once, outside the timed prediction,
using linear interpolation of raw HU onto the released model's grid:
`(1.0, 0.767578125, 0.767578125)` mm in ZYX order. Both routes received identical
files. All five inspected native CT scans required resampling and were
ineligible for the experimental normalization route; the comparison measures
already-model-grid inputs.

| Case | Shape (Z, Y, X) | Tiles | Host median (s) | MLX median (s) |
| --- | --- | ---: | ---: | ---: |
| MSD Pancreas 052 | 222 × 430 × 430 | 108 | 15.56 | 15.03 |
| HCC-TACE HCC-063 | 248 × 573 × 573 | 192 | 26.78 | 29.17 |
| AMOS22 0013 | 410 × 521 × 521 | 384 | 54.12 | 58.08 |

Preprocessing-stage medians fell by 34–81 ms. Total-time paired ratio intervals
were 0.832–1.056, 0.945–1.172 and 0.960–1.201 respectively (96.875% paired-sign
intervals, six pairs, 2% practical noise threshold). Every interval includes no
change, so the runs establish neither a reliable speedup nor a regression.
Peak resident memory was flat: 5630 MiB for the host route and 5637 MiB for MLX.
Saved labels and affines matched exactly for all cases, with nonempty foreground
and the input geometry preserved.

## Liver 3d_fullres inference speed (Apple M5 Max, MLX 0.32.4)

Measured on an Apple M5 Max (40-core GPU, 128 GB) with MLX 0.32.4 on Metal,
float32 network arithmetic (`MLX_ENABLE_TF32=0`, as set by `medmlx-core`), using
the `nnunet-liver` checkpoint (`PlainConvUNet`, features 32-320, six stages,
patch 128³). The full case is AMOS22 `amos_0008`, preprocessed to
`[1, 505, 616, 616]`: 567 tiles at step 0.5, each run 8 times for mirroring
on all three axes (4,536 forward passes), with nnU-Net's float16 Gaussian
accumulation.

### Where the time goes

The tile loop is GPU-bound. During an 81-tile run the GPU was active 99% of
the wall time and the process accounted for 98% of it, so host transfers,
`mx.eval` boundaries and the slab copy thread do not stall the GPU. About 90%
of tile time is the eight network passes per tile; Gaussian accumulation and
mirroring add the rest. Sustained runs are slower per tile than short bursts
(an isolated mirrored tile varied from 0.93 to 1.23 s over 80 calls) because
the GPU does not hold its burst clock under continuous load.

One forward pass is 955 GFLOP, almost all 3×3×3 convolutions. MLX's float32
matmul peaks at 14.1 TFLOP/s on this GPU (8192³), and most of the network's
convolutions reach 12.7-14 TFLOP/s, so they are close to the hardware limit.
The 0.6.4 forward pass (116 ms) had three avoidable costs:

| Layer (128³) | 0.6.4 | Cause |
| --- | --- | --- |
| Decoder conv 64→32 | 31.8 ms | MLX picks 64×64 output tiles once a 3-D convolution has ≥64 input channels, so half of each tile computes absent output channels. A 32→32 conv at the same size takes 9.1 ms. |
| Encoder conv 1→32 | 6.3 ms | MLX pads the single input channel to 16 for its implicit GEMM, 16 times the needed products. |
| Bias and LeakyReLU | ~1.3 ms per conv block | Two extra full-tensor read and write passes around each instance norm. |

### Changes

- The decoder convolution over the concatenated upsampled and skip tensors
  runs as one convolution per part on the matching weight slice, summed, when
  MLX would otherwise use oversized tiles (two 32-channel parts to 32
  outputs). The concatenated tensor is no longer formed.
- For native 3-D layers the convolution bias and LeakyReLU run inside the
  instance-normalization Metal kernels. The output is bitwise equal to the
  separate operations.

The 1→32 encoder convolution kept MLX's padded path in this change; an im2col
and matmul replacement took 14 ms, slower than that path. It now runs on the
kernel described under
[Single-channel first convolution](#single-channel-first-convolution).

### Results

Paired benchmarks alternate the two versions in fresh processes (
99% intervals for the forward pass, 97% for the mirrored tile):

| Measurement | 0.6.4 | This change |
| --- | --- | --- |
| One 128³ forward pass | 115.9 ms | 94.7 ms (×0.81-0.83) |
| One mirrored tile (8 passes) | 1,039 ms | 842 ms (×0.75-0.85) |
| Peak footprint, one forward pass | 3.35 GB | 3.10 GB |
| Peak footprint, one mirrored tile | 12.1 GB | 10.8 GB |

The full `amos_0008` case through `nnunet_mlx.named_models.liver`, one run
each, 0.6.4 first:

| Measurement | 0.6.4 | This change |
| --- | --- | --- |
| Tile inference | 634.2 s | 465.6 s |
| Total wall | 645.0 s | 476.6 s |
| Peak MLX memory | 9.82 GB | 8.95 GB |

Single sequential runs include the sustained-clock variation described above,
so the paired per-tile numbers are the better estimate of the speedup.

Each mirrored view is now queued for evaluation as soon as its graph is built, so
the eight forwards of a tile run one after another instead of interleaved. On a
27-tile, 192×256×256 crop of `amos_0008` with the released weights, the logits are
bitwise unchanged, the time is unchanged (15.4 vs 15.6 s), and the peak footprint
falls from 11.6 to 4.9 GB (MLX peak 6.5 to 3.3 GB). For one mirrored 128³ tile, paired
runs give 924 vs 914 ms (×0.98-1.05) and a footprint of 10.7 vs 4.0 GB.

For comparison, the pinned upstream PyTorch network (nnU-Net 2.8.1,
dynamic-network-architectures 0.4.4, torch 2.13.0) with the same weights takes
291 ms per 128³ forward pass on MPS and 4,148 ms on the CPU.

### Parity

On four 128³ tiles of `amos_0008` that contain liver, the pinned upstream
PyTorch CPU float32 network with the same weights is the reference. The
largest absolute logit difference from it is 1.6e-4 for 0.6.4 and 1.8e-4 for
this change, at most 3.3e-6 of the largest logit, and neither changes the
argmax of any voxel. Splitting the decoder convolution changes logits by at
most 5.3e-5 relative to 0.6.4; fusing bias and LeakyReLU changes no bits.
The full-case label maps of 0.6.4 and this change are identical in all
59,572,224 voxels.

## Host resampling

SciPy resamples large float16 and float32 volumes one channel at a time. For linear
and cubic interpolation, one thread per CPU writes disjoint slabs on the half-pixel
grid. Linear interpolation reads only the source planes that bracket each slab.
Cubic interpolation computes spline coefficients once across the full channel so slab
boundaries do not affect the result. Float16 logits retain their original rounding
before softmax or argmax.

Separate-axis resampling distributes independent in-plane slices across threads.
On the M5 Max, resampling 57 slices from 5 mm to 1 mm took 180 ms with threading
and 688 ms on one thread. An earlier implementation parallelized whole channels
within a 4 GiB budget. For three float16 logit channels resized from 160×384×384
to 200×480×480, that reduced time from 2.64 to 1.05 s and increased host memory
from 0.55 to 1.43 GB.

Nearest label resampling gathers the original integer IDs. Linear resampling for
larger label sets evaluates the labels among the two neighboring samples per
changed axis. Homogeneous neighborhoods copy their label directly. Mixed
neighborhoods accumulate weights in SciPy's tap order, including the exact tie
rules and the separate-axis strict threshold used by legacy plans.

## Torch-grid resampling on Metal

`resample_torch_fornnunet` calculates sampling coordinates inside each Metal
thread. It preserves the float32 half-pixel multiply/subtract order, replicated
edges, nearest and nearest-exact modes, and scale-1000 float16 label scores with
the selected tie rule. Label candidates come from the interpolation stencil;
there are no full-volume coordinate, indicator or label-score buffers.
Separate-axis passes retain their intermediate arrays on Metal. Preprocessing
with `prefer_mlx=True` also retains the final image for prediction.

The kernel reuses compensated float32 products for SciPy-style accumulation.
Power-of-two scaling protects finite extremes, and integer mantissa handling
preserves subnormal storage. MLX 0.32.5's built-in `Upsample` uses a different
coordinate expression and intermediate rounding, and does not supply the
nearest-exact and label-selection contract used here.

On Apple M5 Max, macOS 27.2, MLX 0.32.4, NumPy 2.5.4 and SciPy 1.18.1,
one float32 HCC_063 CT channel cropped to 128×128×48
and divided by 1024 was linearly resampled to 512³. The public NumPy-to-NumPy
resampling call includes transfers and finite-value validation. Six paired fresh
processes each ran one cold and one subsequent warm call, with device startup
outside the measured call. Medians were:

| Metric | Previous SciPy Torch-grid path | Metal Torch-grid path |
| --- | ---: | ---: |
| Peak added process footprint | 3,073.59 MiB | 661.42 MiB |
| Cold call | 3,232.42 ms | 163.45 ms |
| Warm call | 3,106.89 ms | 23.73 ms |

Peak added footprint fell 78.48%. All 134,217,728 output values in this volume
were bitwise equal. Nine smaller image/precision cases met the existing
`rtol=1e-5, atol=5e-6` criterion (largest absolute error 7.45e-9), and 45 label
cases covering all three interpolation and tie modes across five integer dtypes
were exact. The 125 recorded-upstream, pipeline and precision checks also passed.
These measurements cover resampling, including its host boundary.

## Converting trained models

`nnunet-mlx convert` and `nnunet-mlx predict` read upstream `checkpoint_final.pth`
files with `torch.load(weights_only=True)`, allowing only the NumPy scalar types that
nnU-Net's training log stores. Network weights are renamed and transposed to MLX's
channels-last layout, and loaded strictly into the network built from `plans.json`,
so a missing, extra or misshapen tensor fails the conversion. Plans from before
nnU-Net 2.4 get the `architecture` block that nnU-Net 2.8.1's `ConfigurationManager`
rebuilds for them.

Checks against released checkpoints (Apple M5 Max, MLX 0.32.4):

| Model | Result |
| --- | --- |
| Liver (Zenodo 18807203), `PlainConvUNet`, fold 0 | Weights and `state.json` bitwise identical to the published `MedMLX/nnunet-liver-mlx` bundle; a CT prediction through `nnunet-mlx predict -d 3 -c 3d_fullres` matches that bundle's in every voxel |
| AutoPET II (Zenodo 8362371), `ResidualEncoderUNet`, pre-2.4 plans, folds 0 and 3 | On a random 128³ two-channel patch, the largest logit difference from the pinned PyTorch network is 9.0e-5 and 1.1e-4 (largest logit 33.7 and 36.3); every voxel's label agrees |

Converting the five AutoPET folds takes about 5 s.

## Cross-layer 3D convolution on Apple M5 Max

For the 256×256×192 SIAM patch, carrying normalization into the next
convolution and releasing consumed activations reduced median forward time
from 614 to 548 ms. Peak MLX allocation fell by 356 MiB and peak process
footprint by 1.87 GiB.

Each eligible convolution writes its raw FP32 result and sums groups of 256
consecutive voxels in spatial order, adding the channel bias before each
addition. The centered variance pass keeps the same partitions. The next
convolution applies the bias, normalization and LeakyReLU in its input
registers and supplies zero for padding. In an identity block, the second
normalization adds the shortcut before LeakyReLU. The decoder rounds its
two skip contributions independently and can project the final activation
directly to the logits: 2 to 32 classes after an early skip, and 3, 9 or 18
classes on the settled path.

The new schedule applies to aligned, single-sample FP32 inference with
32 or 64 channels. Stages with at least 512 MiB of input finish each
eligible block whose input and output both reach 192 MiB. On the SIAM
patch this releases the 384 MiB activations after downsampling. Direct
2×2×2 upsampling writes each output once, avoiding a 1,536 MiB temporary.
The full-resolution residual block now sets the peak.

### Paired forward measurements

Six pairs of fresh processes alternated the original and revised builds on
an M5 Max with 128 GiB, MLX 0.32.5 and TF32 disabled. The baseline used
`nnunet-mlx` at `083f7c1` and `medmlx` at `3ddde16`. Each process loaded
fold 0 and the first preprocessed tile before one initial forward and four
synchronized timed forwards. Entries are medians. The process column uses
the macOS peak physical footprint.

| Model and spatial shape | Forward (ms) | Peak MLX (MiB) | Peak process (GiB) |
| --- | ---: | ---: | ---: |
| SIAM v4 low resolution, 224×192×160 | 317.1 → 280.5 | 3,552 → 3,363 | 9.63 → 8.58 |
| SIAM v4 cascade, 192³ | 330.6 → 315.6 | 3,808 → 3,607 | 10.19 → 9.13 |
| SIAM v0.3, 256×256×192 | 613.6 → 547.7 | 6,088 → 5,732 | 14.57 → 12.70 |
| Pancreas, 192³ | 323.4 → 257.5 | 3,611 → 3,391 | 9.48 → 8.43 |
| Liver, 128³ | 56.9 → 57.0 | 2,289 → 2,289 | 2.91 → 2.91 |
| TotalSegmentator 297, 112×112×128 | 57.1 → 47.3 | 1,173 → 1,173 | 2.88 → 2.69 |
| TotalSegmentator 297, source FP32 | 69.7 → 69.6 | 1,360 → 1,360 | 3.13 → 3.13 |

SIAM used the complete MSD BrainTumour `BRATS_001` T1. The CT tiles came
from the central 112×112×44 crop of HCC-TACE-Seg `HCC_063`. All recorded
logits, restored labels and affines matched bit for bit, including all
eight liver and pancreas views. The pancreas crop contained no predicted
foreground. Liver and the ordered TotalSegmentator path were unchanged
within measurement variation.

Across six alternating pairs of warm file-to-mask predictions on the T1,
fold 0 of SIAM v0.3 took 705 → 628 ms and SIAM v4 low resolution took
622 → 590 ms. The v4 tissue cascade ran one low-resolution tile and 12
full-resolution tiles in 7.70 → 7.45 s. Its 96.875% paired time-ratio
interval (0.938–0.993) includes gains below the 2% minimum effect. Its
peak process footprint fell from 12.49 to 11.44 GiB and peak MLX allocation
from 4,174 to 3,973 MiB. The five-fold cascade used 65 tiles and peaked at
4,606 → 4,405 MiB in a separate run.

On the full 512×512×99 CT, eight pairs of TotalSegmentator 297 predictions
took 611 → 591 ms (99.22% paired ratio interval 0.959–0.977). Peak process
footprint fell from 4.95 to 4.77 GiB, with the same 2,665 MiB MLX peak.
All five sets of logits and the restored mask matched bit for bit. Both
builds also processed a SIAM v0.3 tile padded to 256³ for a scaling test.
The revised forward took 704 ms against 816 ms and peaked at 7,297 MiB
against 7,757 MiB. Physical footprint was flat at 15.3 GiB. The provider
kept its original patch size.

One warm pair with all eight views on the uncropped CT took 101.53 →
96.06 s for pancreas. Peak MLX allocation fell from 4,038 to 3,838 MiB
and physical footprint from 11.82 to 9.93 GiB. Both builds labeled the
same 33,875 foreground voxels. The 5.4% time difference on the complete
image was smaller than the 23.1% measured on the padded crop. In one
pair on the same CT, liver took 98.97 → 100.38 s warm and 99.71 → 92.70 s
on the first call, with a 2,828 MiB MLX peak for both builds. The restored
liver masks and affines matched bit for bit.

The encoder change alone left the SIAM peak at 6,088 MiB. An extra
evaluation after the first convolution saved only 8 MiB. A one-lane
stem and a specialized nine-input cascade stem both slowed the forward
pass. Smaller reference-row groups did not improve liver inference, so
the two previously qualified cubes retain their original group sizes.
Queuing the 118-class projection before finishing normalization
raised the TotalSegmentator peak by 60 MiB, so that head still consumes
completed features.

## SIAM v0.3

`siam()` runs the five-fold release on Zenodo 17733431 (`Dataset1007_Partialization_MixLowDill`,
`nnUNetTrainerNoDA`, ResEnc XL `3d_fullres`, 256×256×192 patch, 0.75 mm). Its folds
convert with `nnunet-mlx convert` to the tensors published as `MedMLX/siam`. The
upstream reference runs `nnUNetPredictor` with the settings `siam-pred -m 3`
(formerly `-m 0` before v0.4; 0.5 step, Gaussian weighting, no mirroring, all folds)
under PyTorch 2.13 and nnU-Net 2.8.1 on the CPU in float32.

| Case | Folds | Voxels agreeing | Minimum Dice | Largest probability difference |
| --- | --- | --- | --- | --- |
| Full-head T1, 0.88 mm, RAS | 0–4 | 99.995% (496 of 9,144,320 differ) | 0.998 (`Anomalies`, 0.4 mL); all others ≥ 0.9996 | 0.004 (mean 4.3e-6) |
| Full-head T1, 0.88 mm, RAS | 0 | 99.994% | 0.997 (`Anomalies`) | 0.0038 |
| Skull-stripped glioma T1, 1 mm, LPS | 0 | 99.990% | 0.9995 | 0.0040 |

Dice in this table measures agreement with upstream predictions.

The glioma case goes through the runner's reorientation: the same 879 voxels differ
whether its LPS output or the canonical prediction is compared, so restoring the input
grid adds no differences.

On an Apple M5 Max (MLX 0.32.5), the five-fold full-head T1 run (40 tiles,
eight per fold) takes 32 s warm (33 s cold) with an 8.7 GB MLX peak; the
PyTorch CPU reference takes 1,328 s. At `4859387` the same run peaked at
15.3 GB because each 256×256×192 forward ran as one graph and held 12.5 GB.
The first bounded implementation evaluated stages and blocks at a 512 MiB
threshold and fused the shortcut add and LeakyReLU with normalization.
It also used coalesced 3-D transpose-conv unpacking, sequential 2×2×2 pooling,
and a compiled 1×1×1 head. Together these changes lowered one forward to
7.0 GB and ran 3–4% faster than `4859387` in paired
fold-0 runs while leaving all 5,898,240 labels unchanged. Peak memory grows
with the field of view. A 400×400×300 mm CT (300 tiles) peaked at 23.7 GB in
245 s at `4859387` and drops to 14.3 GB in 234 s with chunked 256 MiB ring
finalization, synchronized in-place device slab updates, and compiled in-place
fold averaging, leaving all 14,257,800 labels unchanged.

### Five-fold CPU comparisons

Both cases used the pinned CPU predictor described above, with FP32 network
execution and nnU-Net's FP16 sliding-window accumulation. Each of the five
folds covered eight tiles for the full-head T1 and one for the glioma T1.
The full-head CPU run used Linux aarch64 and the glioma CPU run used macOS
arm64. The Metal predictions used MLX 0.32.4 on M5 Max with
`MLX_ENABLE_TF32=0`.

| Case | Differing labels / voxels | Lowest foreground Dice | Max absolute probability difference | Mean absolute probability difference |
| --- | ---: | ---: | ---: | ---: |
| OpenNeuro ds000001 full-head T1 | 2 / 5,898,240 | 0.999998 (`WM`) | 0.0038964 | 2.54e-08 |
| Isotropic skull-stripped glioma T1 | 14 / 8,928,000 | 0.999979 (`CSFv`) | 0.0038977 | 2.38e-07 |

Label-only and saved-probability exports gave the same disagreement counts and
per-class Dice on the input grids. All 17 foreground classes were present in
both cases. The `Anomalies` labels matched exactly. Every six-connected
component overlapped a component of the same class in the other prediction,
in both directions. Rerunning the Metal predictor at `7f62c73` reproduced the
saved masks, affines and probability arrays exactly.

### Opt-in `fast-fp16` qualification (M5 Max, MLX 0.32.5)

`siam()` keeps `precision="fast-fp32"` as the default and accepts opt-in
`precision="fast-fp16"` (five folds, `MLX_ENABLE_TF32=0`, no mirroring):

| Case | Wall `fp32` → `fp16` (s) | MLX peak `fp32` → `fp16` | Reference | Differing labels / voxels | Lowest foreground Dice | `Anomalies` Dice | Max / mean prob diff |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| OpenNeuro ds000001 full-head T1 (40 tiles) | 28.2 / 29.2 → 20.0 / 18.2 (cold/warm) | 8.67 → 8.22 GB | 5-fold CPU | 220 / 5,898,240 (99.9963%) | 0.99967 (`vascular`) | 1.0000 (17/17) | 0.00929 / 4.51e-06 |
| Isotropic skull-stripped glioma T1 (5 tiles) | 5.6 / 4.0 → 4.0 / 2.5 (cold/warm) | 6.81 → 6.82 GB | 5-fold CPU | 3,002 / 8,928,000 (99.9664%) | 0.99793 (`vascular`) | 0.99831 (6 diff) | 0.02828 / 3.53e-05 |
| Wide CT OOD crop, 400×400×300 mm (300 tiles) | 224.9 → 148.8 | 14.32 → 14.36 GB | Metal `fp32` | 273,995 / 14,257,800 (98.08%) | 0.95509 (`CSF`) | 0.96346 | — |

On both MRI cases, label-only and saved-probability exports gave identical
disagreement counts and every `Anomalies` six-connected component matched in
both directions (`3/3` on full-head T1, `31/31` on glioma). Across all 17
classes on the glioma case, `fast-fp16` had 22 missed reference components and
30 unmatched candidate components (vs 0 in `fast-fp32`), and the out-of-domain
body CT crop drifted further at uncertain tissue boundaries; `fast-fp32`
therefore stays the default (`1 / 5,898,240` differing voxels on full-head T1
and `13 / 8,928,000` on glioma vs the saved CPU references on MLX 0.32.5).

## SIAM v4

`siam-v4` ports upstream `siam-pred -m 4` separately from `siam` v0.3, leaving the v0.3
runner, weights, and defaults untouched. It runs natively in MLX on Metal without PyTorch
or TorchIO and downloads only the safetensors checkpoints and metadata required for the
selected resolution, fold count, and sub-regions.

### Pinned references and terms

| Component | Pin | SHA-256 / Terms |
| --- | --- | --- |
| Upstream SIAM source | `romainVala/SIAM` tag `v0.4` (`44c72643424f19cadc41885b7871830929d6bec9`) | Apache-2.0 (`LICENSE` `b40930bbcf80744c86c46a12bc9da056641d722716c378f5659b9e555ef833e1`) |
| Upstream nnU-Net reference | `MIC-DKFZ/nnUNet` commit `9920db74331c3a8a6813357c9ba4fde5e5104998` (`nnunetv2==2.9.0`) | Required by SIAM `pyproject.toml` for v4 safetensors support |
| Hugging Face weights | `RomainValabregue/siam-model-v04` revision `e8f482dbae230d2b7276cfd1f9ec5942cb6ab781` | 102 files across 15 model folders (20.40 GB). No `LICENSE` file or model card; fetched selectively from upstream and never redistributed |
| `All_lab_Allen_remaps.csv` | Copied verbatim in `nnunet_mlx/siam_v4/labels/` | `281bedb0c61c566361cbd55aeea3570b691811835388f730e4a2f6f94b12c303` |
| `All_lab_AssN_remaps.csv` | Copied verbatim in `nnunet_mlx/siam_v4/labels/` | `19090cfa63bccfd4754cd35d1bc274336caf645d0719a89463c16f9bbe69cc20` |

### Supported modes, outputs, and exclusions

- **Tissue stages:** default runs the 1 mm → 0.5 mm tissue cascade (`Dataset782_Ano4DS_vAllen_nolesP2`,
  `3d_lowres` followed by `3d_cascade_fullres`, 5 folds each, 8 foreground classes: `GM`, `Thal`,
  `deep_nuclei`, `WM`, `Cereb`, `CSF`, `Skull`, `Head`). `lowres=True` runs only the 1 mm stage
  and prefixes outputs with `siamV04_res1mm_` so 1 mm and 0.5 mm cache receipts stay isolated.
- **Sub-regions:** `regions=` accepts `"none"` (default), `"all"`, or a subset of `CSF`,
  `GM_allen`, `GM_AssN`, `WM`, `Cereb`, `deep_nuclei`, `Thal`, `Head`, `Skull`, and `Lesion`,
  written into resolution-independent `reg_*` folders (`reg_GM_Allen`, `reg_GM_AssN`,
  `reg_Lesion`, etc.). `lowres=True` selects the 1 mm `P4` checkpoints for `CSF`, `Head`, and
  `deep_nuclei` (5 folds each), while `Lesion` uses its 0.5 mm `P2` checkpoint in both modes.
  Regions with fewer than 1,000 tissue voxels skip sub-region inference and keep their tissue
  fallback ID in regrouped maps.
- **Regrouping:** `regroup_regions=True` merges only the requested tissue sub-regions into
  `All_lab_Allen_*` or `All_lab_AssN_*` plus `Lobes_GMAllen_*` / `Lobes_GMAssN_*`, keeping
  `Lesion` separate and rejecting requests with `regions="none"`, `regions="Lesion"` alone,
  or both `GM_allen` and `GM_AssN` together.
- **Options:** supports `nb_fold`, `zoom` (`0`, `>0`, or `-1` automatic zoom), `zoom_highres_only`
  (rejected with `lowres=True`), `save_probabilities` (`proba_*.nii.gz` for the tissue stage and
  each selected sub-region, masked on the cropped grid for tissue sub-regions and unmasked for
  `Lesion`), `save_highres` (`r05_*.nii.gz` / `r1_*.nii.gz` for the final tissue stage and
  matching-resolution sub-regions), `continue_existing` (cache-keyed by image, resolution, fold
  count, zoom, exported outputs, and precision), and opt-in `precision="fast-fp16"`.
- **Slicer scenes and cohorts:** `slicer_scene=True` writes `<name>_all_region.mrml`
  and (when regrouped outputs exist) `<name>.mrml` in `<output_dir>/slicer_scene`
  with `.ctbl` colormaps, `segment_groups.json`, and `open_scene.py`. The folder also
  holds a copy of the input volume, so share or delete it with the same care as the scan.
  `load_model()` exposes `siam-v4` for `medmlx cohort` and warm sessions,
  keeping single-stage plans resident across cases and loading multi-stage plans
  sequentially per case within the 9.9 GB memory budget.

### Parity verification

All reference runs in the table below were measured against pinned SIAM `0d3e032` with pinned
`nnunetv2@9920db74` (using the same `RomainValabregue/siam-model-v04` weights at revision `e8f482db`
and identical inference numerics as `v0.4`) and wrote each run to a fresh absolute output
directory to prevent upstream reuse of earlier fold outputs.
Local M5 Max CPU float32 served as the reference for 1 mm tissue-only, stage-2 conditioning,
and TorchIO crop parity. An IEEE float32 CUDA oracle on DGX Spark (PyTorch 2.15.0+cu132,
autocast and TF32 disabled) provided full-cascade and multi-region baselines; on the 1 mm
1-fold PIR T1 volume, Spark CUDA-FP32 agreed with M5 Max CPU-FP32 on 5,898,236 of 5,898,240
voxels (99.99993%), whereas upstream default CUDA AMP differed on 433 voxels (99.99266%).
MLX ran on Apple M5 Max (macOS 27.2.1, Python 3.13.18, MLX 0.32.5, `MLX_ENABLE_TF32=0`,
`HF_HUB_OFFLINE=1`). Every compared output matched exact shape, orientation, label set, and
affine (`max_abs_diff = 0.0`). Sub-region `save_probabilities` and `save_highres` outputs have
unit tests for masking and geometry but no row below, because they were not compared with upstream.

| Case and mode | Reference | Folds | Differing voxels | Agreement | Labels matched | Min foreground Dice | Probability error |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| Full-head T1 PIR anisotropic (192×192×160), 1 mm tissue | M5 CPU FP32 | 1 | 2 / 5,898,240 | 99.999966% | 9 / 9 | 0.999997 | mean 4.36e-8, p99.9 2.98e-8, max 3.60e-3 |
| Full-head T1 PIR anisotropic, 1 mm tissue | M5 CPU FP32 | All (5) | 0 / 5,898,240 | 100.000000% | 9 / 9 | 1.000000 | mean 4.14e-8, p99.9 2.98e-8, max 3.87e-3 |
| Full-head T1 PIR, 0.5 mm stage-2 conditioning tensor | Local nnU-Net 2.9 | — | ch1–8: 0 / 663,247,360 | Bit-exact one-hot | — | — | ch0 T1: max 9.54e-7, mean 2.97e-7 |
| Full-head T1 PIR, 0.5 mm cascade (`--HR --save_proba`) | Spark CUDA FP32 | 1 | 3 / 5,898,240 (r05: 40 / 83,886,080) | 99.999949% | 9 / 9 | 0.999997 | mean 1.01e-7, p99.9 5.71e-7, ch-mean max 1.79e-7 |
| Full-head T1 PIR, 0.5 mm cascade (`--save_proba`) | Spark CUDA FP32 | All (5) | 0 / 5,898,240 (Pre: 0 / 5,898,240) | 100.000000% | 9 / 9 | 1.000000 | mean 2.19e-8, p99.9 1.17e-7, max 1.93e-3 |
| Full-head T1 PIR, 0.5 mm `--zoom 1.15 --zoom_highres_only` | Spark CUDA FP32 | 1 | 3 / 5,898,240 (Pre: 2 / 5,898,240) | 99.999949% | 9 / 9 | 0.999997 | — |
| Full-head T1 PIR, 1 mm + `GM_allen` + Allen regroup | Spark CUDA FP32 | All (5+3) | `GM_allen`: 2 / 1,797,312; Allen: 2 / 5,898,240 | 99.999966% | 140 / 140 | 0.999933 | — |
| Full-head T1 PIR, 0.5 mm + `GM_allen` + Allen regroup | Spark CUDA FP32 | All (5+5+3) | `GM_allen`: 4 / 1,797,312; Allen: 4 / 5,898,240 | 99.999932% | 140 / 140 | 0.999369 | — |
| Full-head T1 PIR, 1 mm + all Allen regions + `Lesion` | Spark CUDA FP32 | 1 | Allen: 64 / 5,898,240; `Lesion`: 0 | 99.998915% | 358 / 358 | 0.999359 | — |
| Full-head T1 PIR, 1 mm + all AssN regions + `Lesion` | Spark CUDA FP32 | 1 | AssN: 67 / 5,898,240; `Lesion`: 0 | 99.998864% | 352 / 352 | 0.999359 | — |
| Full-head T1 PIR, 0.5 mm + all AssN regions + `Lesion` | Spark CUDA FP32 | 1 | AssN: 155 / 5,898,240 (7 regions: 0) | 99.997372% | 352 / 352 | 0.999267 | — |
| Full-head T1 RAS anisotropic, 1 mm tissue | Spark CUDA FP32 | 1 | 2 / 5,898,240 | 99.999966% | 9 / 9 | 0.999999 | — |
| Public T2 (`chris_t2`, 0.88 mm iso), 1 mm / `zoom=-1` / 0.5 mm | Spark CUDA FP32 | 1 | 3 / 4 / 7 of 9,144,320 | ≥99.999923% | 9 / 9 | ≥0.999987 | — |
| Public Head CT (`CT_AVM`), 1 mm / 0.5 mm cascade | Spark CUDA FP32 | 1 | 70 / 556 of 9,540,608 | 99.999266% / 99.994172% | 9 / 9 | 0.999984 / 0.999708 | — |
| Full-head T1 PIR, 0.5 mm opt-in `precision="fast-fp16"` | Spark CUDA FP32 | 1 | 353 / 5,898,240 | 99.994015% | 9 / 9 | 0.999696 | — |

Region crops in pure NumPy/NiBabel matched upstream TorchIO `_prepare_region_case` with
bit-exact SHA-256 digests and affine differences below 1e-6 across all eight tissue crops and
`Lesion`. A synthetic superior-slab T1 verified tiny-region skipping (`Cereb`, `Thal` skipped
with exact Allen tissue fallback IDs `5` and `245`). End-to-end cache isolation tests confirmed
that 1 mm and 0.5 mm outputs, and changed `zoom` factors, never reuse each other's receipts in
a shared output directory.

Voxel spacing and orientation come from the affine NiBabel selects (the sform when it is set).
Upstream reads spacing from `pixdim`, so a file whose sform and `pixdim` disagree can resample
differently. `overwrite=True` replaces the files the current run writes. As upstream, it leaves
`reg_*`, `All_lab_*`, and `Lobes_*` files from an earlier run with other regions in place; use a
fresh output directory when changing `regions` or regrouping.

### Benchmarks and profiling on Apple M5 Max

Initial `siam-v4` baselines were measured at `6a16d74` on Apple M5 Max (128 GB unified memory,
macOS 27.2.1, Python 3.13.18, MLX 0.32.5, `MLX_ENABLE_TF32=0`, `HF_HUB_OFFLINE=1`,
`save_probabilities=False`) on the PIR anisotropic full-head T1 (`192×192×160`). M1 Max was
not benchmarked. Cold runs start in a fresh process; warm runs follow in the same process. Peak
process footprint is the macOS `time -l` physical footprint high-water mark; peak MLX memory is
the MLX allocator peak.

| Recipe | Folds | Precision | Cold (s) | Warm (s) | Per-stage cold breakdown (s) | Peak MLX (GB) | Peak RSS (GB) | Peak footprint (GB) |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: |
| 1 mm tissue-only | 1 | `fast-fp32` | 3.28 | 2.42 | load 0.16, pre 0.33, infer 2.47, export 0.05 | 6.69 | 1.83 | 15.70 |
| 1 mm tissue-only | All (5) | `fast-fp32` | 10.62 | 9.77 | load 0.71, pre 0.32, infer 9.28, export 0.03 | 6.69 | 3.81 | 16.48 |
| 0.5 mm tissue-only (optimized) | 1 | `fast-fp32` | 39.07 | 39.11 | stage 1: 2.22; stage 2: 36.55 (load 0.17, pre 4.96, infer 31.33, export 0.06) | 11.54 | 9.02 | 29.82 |
| 0.5 mm tissue-only (pre-opt baseline) | All (5) | `fast-fp32` | 187.03 | 201.92 | stage 1: 9.87; stage 2: 176.84 (load 0.91, pre 5.51, infer 170.34, export 0.04) | 11.93 | 14.64 | 35.08 |
| 0.5 mm + `GM_allen` | 1 | `fast-fp32` | 41.94 | 42.99 | stage 1: 2.22; stage 2: 37.88; `GM_allen`: 1.22 | 11.54 | 12.19 | 32.47 |
| 0.5 mm + `GM_allen` | All (5+5+3) | `fast-fp32` | 207.58 | 211.62 | stage 1: 10.91; stage 2: 192.95; `GM_allen`: 3.12 | 11.93 | 14.93 | 35.08 |
| 0.5 mm tissue-only (opt-in) | 1 | `fast-fp16` | 30.00 | 27.22 | stage 1: 2.89; stage 2: 26.81 | 12.10 | 12.10 | — |

At `6a16d74`, across the full 0.5 mm cascade plus all nine AssN sub-regions and `Lesion`
(1 fold, 116.74 s total), `Head_P2` (48 tiles) reached the highest single-stage MLX allocator
peak at 13.62 GB (`Lesion_P2` peaked at 11.17 GB over 32 tiles).

With the residual-inference memory bounds, fused residual normalization, coalesced transpose-conv
unpacking, and chunked ring finalization in `a3cde1c`, every tested `siam-v4` stage drops below
10 GB MLX peak with zero voxel differences against `6a16d74` (1 fold, full-head T1, M5 Max,
MLX 0.32.5, `MLX_ENABLE_TF32=0`, `HF_HUB_OFFLINE=1`):

| Stage (1 fold, full-head T1) | Precision | Peak MLX `6a16d74` → `a3cde1c` | Stage wall `6a16d74` → `a3cde1c` | Tile infer `6a16d74` → `a3cde1c` | Voxel diffs vs `6a16d74` |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 mm tissue-only (4 tiles) | `fast-fp32` | 6.69 → 4.90 GB (-26.7%) | 2.34 → 2.04 s warm | 1.85 → 1.55 s | 0 / 5,898,240 |
| 0.5 mm tissue cascade (75 tiles) | `fast-fp32` | 11.54 → 9.67 GB (-16.2%) | 38.48 → 38.60 s warm (stage 2) | 33.50 → 32.87 s | 0 / 5,898,240 |
| `Head_P2` (48 tiles) | `fast-fp32` | 13.62 → 9.89 GB (-27.4%) | 26.43 → 25.05 s cold | 23.69 → 22.61 s | 0 / 4,685,184 |
| `Lesion_P2` (32 tiles, 224³ patch) | `fast-fp32` | 11.17 → 7.39 GB (-33.8%) | 27.65 → 25.42 s cold | 24.31 → 22.25 s | 0 / 5,898,240 |
| 0.5 mm tissue cascade (75 tiles) | `fast-fp16` | 12.10 → 9.67 GB (-20.0%) | 27.22 → 25.33 s warm (total) | 18.77 s (stage 2 warm) | 354 / 5,898,240 vs `fp32` |

`Head_P2`'s 9.89 GB peak is declared as `peak_memory_gb = 9.9` in `siam_v4.MODEL`.

Step-by-step memory profiling of the 75-tile 0.5 mm stage 2 showed two distinct costs:

1. Building the 9-channel `(9, 509, 509, 320)` conditioning tensor via dense one-hot encoding
   plus `np.concatenate` created a 6.22 GB transient host RSS spike. Writing the normalized
   image and 8 binary class planes in place into one preallocated `float32` array reduced 1-fold
   0.5 mm peak RSS from 12.17 to 9.02 GB (-3.15 GB), peak physical footprint from 32.19 to
   29.82 GB (-2.38 GB), and cold wall time from 40.51 to 39.07 s with zero voxel differences.
2. MLX's default free Metal buffer cache retained 25.69 GB during stage 2 while active MLX
   allocations peaked at 11.54 GB. Capping `mx.set_cache_limit(4 GiB)` lowered peak footprint
   from 29.90 to 18.61 GB (-11.29 GB), while adding 3.97 s (+11%) wall time and raising kernel
   `sys` time from 2.5 to 22.3 s from Metal buffer reallocation. The pipeline retains the default
   cache limit within each stage and calls `mx.clear_cache()` between stages after releasing
   each stage's model bundle.

The current cascade keeps the image and integer label map in memory and expands
the eight binary channels only for each tile. The measurements above predate
this change.

### Reproducible commands

`medmlx setup siam-v4` caches the 1 mm and 0.5 mm tissue weights (4.1 GB).
The 1 mm tissue model can then run offline.

```bash
medmlx setup siam-v4 --progress
HF_HUB_OFFLINE=1 medmlx run siam-v4 image_path=head_t1.nii.gz output_dir=out_1mm lowres=true regions=none
```

The Allen atlas needs additional weights. Run the atlas command once online
without `HF_HUB_OFFLINE=1`, or cache the missing files without inference
from a Python environment with `nnunet-mlx` installed:

```bash
python - <<'PY'
from nnunet_mlx.siam_v4.catalog import resolve_model_plan
from nnunet_mlx.siam_v4.weights import ensure_plan_weights

plan = resolve_model_plan(regions="GM_allen", regroup_regions=True)
ensure_plan_weights(plan, progress=print)
PY
```

Run the 0.5 mm cascade with Allen regrouping offline using the same cache
and a fresh output directory:

```bash
HF_HUB_OFFLINE=1 medmlx run siam-v4 image_path=head_t1.nii.gz output_dir=out_allen \
  regions=GM_allen regroup_regions=true
```

## Bounded allocation and current comparisons

Label-only inference checks restoration geometry and resampling policy before
allocating complete device logits. Unsupported policies take the host path with
bounded device slabs. Host restoration uses one level of resize parallelism, with
concurrency limited by estimated working sets against a quarter of physical
memory; thread counts follow the CPU count (`NNUNET_MLX_RESIZE_THREADS` overrides). `--max-inflight-bytes` controls
prepared and queued payloads (default: a quarter of physical memory; an
explicit value is rejected only for a case above the whole budget when
preprocessing workers run, and inline runs never reject on size); oversized preparations drain the queue and run alone,
and oversized exports write inline. Active preprocessing/restoration scratch is
additional to that payload budget.

Mirrored outputs are added in the original order. Running sums are materialized when
retaining all views would exceed 256 MiB. Smaller heads keep queued execution: forcing
every sum to synchronize increased a three-class liver tile from 802 to 836 ms in the
diagnostic probe. With conditional materialization, that tile measured 792 ms and kept
the same 2,999 MiB MLX peak. In a float32 128³, 30-channel `tanh(x * [1,...,30])` buffer
probe, the peak fell from 1,976 to 736 MiB with bitwise-equal outputs.

Checks on Apple M5 Max, MLX 0.32.4, `MLX_ENABLE_TF32=0`:

| Comparison | Result |
| --- | --- |
| Released liver fold 0, four real CT 128³ tiles, pinned PyTorch 2.13.0 / nnU-Net 2.8.1 / architecture 0.4.4 | Maximum logit error 7.35e-5; allclose at rtol=atol=1e-4; zero label disagreements |
| Full HCC_063 CT, fold 0, 0.5 step, eight mirrored views: previous versus revised MLX mirror accumulation | All 25,952,256 labels identical; per-class Dice 1.0 |
| Full HCC_063 CT, label-only and saved-probability paths | Both exported and read back on the input grid |
| Full HCC_063 CT versus the pinned CPU predictor, fold 0, 0.5 step, eight mirrored views, each output mode | All 25,952,256 labels identical; liver and cancer Dice 1.0 |
| Full HCC_063 saved probabilities versus the pinned CPU predictor | Maximum absolute difference 9.40e-4; mean absolute difference 6.87e-10 |
| SIAM five-fold full-head T1 (5,898,240 voxels) and isotropic glioma T1 (8,928,000 voxels), output handling | Both decoding modes give identical labels per case; source grids preserved; named-runner LPS reorientation is exact |

The previous-versus-revised MLX row measures an optimization regression. The pinned
CPU rows measure upstream agreement. The
[qualification workflow](../tests/README.md#full-volume-comparisons) records comparison
types separately and reports per-class and component metrics.

The separate HCC_063 annotation comparison selects model class 2 (cancer) and the
sourced DICOM SEG `Mass` segment. Dice is 0.8183 and predicted volume exceeds the
annotation by 10.85 mL. Both annotation components overlap the prediction; seven
candidate components have no annotation overlap, including one at most 100 mm³.
Label-only and saved-probability outputs give the same result on this case.

Two additional prototypes remain experiments. Timings are synchronized warm medians
under the shared GPU lock; their local measurements do not estimate whole-case gains.

| Probe | Baseline → prototype | Numerical result | Decision |
| --- | --- | --- | --- |
| Three-class normalization/label reduction, float32 128³; one thread per voxel | 1.02 → 0.22 ms | Equal labels and validity flags; float16/32, half rounding, ties and invalid-value controls also agree | Retain current kernel pending workflow measurement |
| SIAM fold 0, 256×256×192 forward; asynchronous stage boundaries | 1,060.5 → 1,059.9 ms; 10,206 → 14,466 MiB MLX peak | Bitwise-equal output | Retain synchronous boundaries: similar time with higher memory |

## Sliding-window tile lifetime

The accumulator builds each Gaussian-weighted update before it starts the next
tile. The update owns its inputs, so the accumulator can release its Python
references to the tile output and weighted scores sooner. The same additions
run in tile order.

Measured on an Apple M1 Max (64 GB, macOS 27.2.1, Python
3.13.17, MLX 0.32.4, `MLX_ENABLE_TF32=0`). Paired fresh processes alternated
at baseline `2cdbac7` and with the tile lifetime change under the shared GPU
lock. Both variants used float32 network arithmetic, float16 sliding-window
accumulation, step 0.5 and `save_probabilities=True`. SIAM ran five folds
(40 tiles, 256×256×192) without mirroring. Pancreas ran the released fold
(80 tiles, 192³) with eight mirrored views per tile.

| Model and full-volume input | Counted pairs | Peak MLX memory (MiB), baseline → candidate | Median process wall time (s), baseline → candidate | Paired wall-time ratio, candidate / baseline |
| --- | ---: | ---: | ---: | --- |
| SIAM, OpenNeuro ds000001 sub-01 T1w (160×192×192) | 6 | 13,156 → 11,428 | 111.43 → 111.42 | 0.9969–1.0032 (96.875% interval) |
| Pancreas, AMOS22 `amos_0008` CT (768×768×101) | 2 | 6,911 → 6,967 | 671.31 → 671.95 | 1.0008–1.0012 (observed range) |

The runner reads the MLX allocator peak after export. Each variant reached
the same rounded peak across its counted runs. The uncounted first pancreas
runs reached 7,129 MiB and 6,967 MiB respectively. SIAM's counted peak fell
13.1% and pancreas's rose 0.8%. SIAM wall time stayed within measurement noise.
Two pancreas pairs cannot establish a 95% timing interval.

The exported mask values, mask affines and float32 probability bits match
exactly. The comparisons cover 5,898,240 mask voxels and 106,168,320
probabilities for SIAM, and 59,572,224 mask voxels and 178,716,672 probabilities
for pancreas.

A separate six-pair forward probe used SIAM fold 0 and the first tile of the
same T1. Adding synchronous evaluation after each full-resolution convolution
and normalization lowered the peak through the first encoder stage from
8,350 to 6,796 MiB. The final decoder still set a 10,252 MiB forward peak.
All 226,492,416 float32 logits matched bit for bit. Warm forward medians were 1,825
and 1,820 ms (96.875% paired ratio interval 0.985–1.013). The model keeps the
existing stage boundaries.

## Full liver CT and TotalSegmentator on M5 Max

In paired runs, nnunet-mlx 0.9.0 and the optimized wheel ran the full
HCC-TACE-Seg HCC_063 CT (512×512×99) on an M5 Max with 128 GB, macOS 27.2.1,
Python 3.13.17 and MLX 0.32.4. The liver model used fold 0, 192 tiles of 128³,
step 0.5, eight mirrored views per tile and float32 probability export.
TotalSegmentator MLX (`b4fa955`) used its default mask output for the 3 mm fast
model (297) and all five 1.5 mm standard models (291–295).

Each process loaded the same released weights and wrote its prediction to disk.
The table gives medians over paired runs in alternating order after one discarded
warmup per variant. Wall time includes process startup and export. Process memory
is the macOS peak physical footprint. MLX memory is the allocator peak. The
paired intervals give optimized time divided by 0.9.0 time, with 96.875%
confidence for six pairs and 96.14% for twelve.

| Workload | Pairs | Wall time (s), 0.9.0 → optimized | Peak process (GiB) | Peak MLX (MiB) | Paired wall-time ratio interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Liver with probabilities | 6 | 204.58 → 184.12 | 9.80 → 6.29 | 3,694 → 2,995 | 0.880–0.978 |
| TotalSegmentator fast | 12 | 1.010 → 0.915 | 7.07 → 6.35 | 5,439 → 4,509 | 0.883–0.919 |
| TotalSegmentator standard | 12 | 10.235 → 10.035 | 7.01 → 6.69 | 4,207 → 3,659 | 0.972–0.989 |

Median liver preprocessing fell from 10.36 to 2.39 s and tile inference from
181.80 to 169.60 s. Restoration and export took 12.12 and 11.82 s respectively.
The optimized wheel finished sooner in all six liver pairs. TotalSegmentator
standard's interval spans the prespecified 2% wall-time improvement threshold.

The compiled tile update weights and adds scores in float32 before rounding once
to float16. Unmirrored FP16 label prediction queues the next network pass after
submitting that update to the accumulation window. This releases the previous
tile's scores while the next forward can still overlap label reduction.
In a separate six-round comparison on TotalSegmentator fast, the later submission
reduced peak MLX memory by another 311 MiB.

Both TotalSegmentator masks and the liver mask matched 0.9.0 voxel for voxel on
the original CT grid. All 77,856,768 float32 liver probabilities were bitwise
identical, and their geometry sidecars matched. Against nnU-Net 2.8.1 on CPU,
the liver and tumor masks each had Dice 1.0 across 25,952,256 voxels. Absolute
probability differences had a maximum of 9.39e-4 and a mean of 6.86e-10.

A single liver pair before these optimizations compared 0.9.0 with `32d3331`,
which already included the single-channel convolution and earlier tile release.
Wall time was 206.48 → 208.83 s, peak process memory was 9.79 → 8.76 GiB and
peak MLX memory was 3,694 → 3,003 MiB. The saved outputs matched.
An earlier six-pair build with the optimized probability path, before the
label-only scheduling change, gave 209.62 → 195.33 s and a wider paired
wall-time ratio interval of 0.854–1.180.

### Eight-view convolution on HCC_063

The saved wheel from the preceding comparison supplied the baseline for this
experiment. Both builds used the same M5 Max, CT, fold, step fraction and
probability export. Each view runs four full-resolution 32→32 convolutions,
one in the encoder, two on the separate decoder inputs and one after their sum.
The revised Metal kernel computes all 32 output channels for 16 adjacent voxels
per SIMD group. It preserves the order of MLX’s float32 matrix products over
16-channel blocks and the 27 spatial taps.

After 12 warmup tiles from the CT, a GPU capture recorded one complete 128³ tile
with all eight views. The table ranks the leading MLX float32 3-D implicit-GEMM
kernels by GPU time in serial replay. Decoder weight copies were submitted
separately for timing. Single-kernel command buffers accounted for 99.13% of
the 709.49 ms measured on the GPU.

| Metal output block (rows × columns) | Dispatches | Total GPU time (ms) | Share |
| --- | ---: | ---: | ---: |
| 32 × 32 | 32 | 271.20 | 38.2% |
| 64 × 64 | 56 | 197.37 | 27.8% |
| 32 × 64 | 88 | 74.85 | 10.5% |

Across four paired fresh processes per build, the median complete mirrored tile
took 773.7 ms with the saved wheel and 732.2 ms with the revised convolution.
All 31,457,280 float32 logits matched bit for bit across five real tiles.

The full-CT comparisons interleaved fresh processes under the shared GPU lock,
with one discarded warmup per build. The table gives median wall time and
median per-process peaks, from the saved wheel to the revised kernel. The final
column is the paired-sign interval for revised wall time divided by saved-wheel
time, with 96.875% confidence for six pairs and 96.14% for twelve.

| HCC_063 workload | Pairs | Wall time (s) | Peak process (GiB) | Peak MLX (MiB) | Paired time ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Liver, eight views and probabilities | 6 | 186.325 → 179.430 | 6.277 → 6.271 | 2,995.09 → 2,995.20 | 0.899–0.997 |
| TotalSegmentator fast (297) | 12 | 0.990 → 0.985 | 6.351 → 6.352 | 4,509.03 → 4,509.03 | 0.990–1.040 |
| Standard, all five parts | 6 | 10.730 → 10.720 | 6.677 → 6.674 | 3,658.80 → 3,658.80 | 0.935–1.043 |
| Organs (291) | 6 | 2.840 → 2.845 | 6.544 → 6.541 | 3,497.76 → 3,497.76 | 0.961–1.071 |
| Vertebrae (292) | 6 | 2.745 → 2.700 | 6.659 → 6.659 | 3,539.70 → 3,539.71 | 0.899–1.041 |
| Cardiac (293) | 6 | 2.680 → 2.700 | 6.189 → 6.189 | 3,372.01 → 3,372.01 | 0.981–1.085 |
| Muscles (294) | 6 | 2.670 → 2.675 | 6.483 → 6.481 | 3,476.80 → 3,476.80 | 0.989–1.027 |
| Ribs (295) | 6 | 2.685 → 2.690 | 6.658 → 6.657 | 3,539.71 → 3,539.71 | 0.978–1.041 |

The revised kernel finished sooner in all six liver pairs, saving 0.51–18.80 s
per pair. Median tile inference fell from 171.63 to 164.67 s. The highest
process footprint across the six runs was 6.288 GiB for the saved wheel and
6.292 GiB for the revised kernel. All 25,952,256 labels and all 77,856,768
float32 probability bit patterns matched. The probability properties files
were identical. The masks retained the CT dimensions, affine, qform and sform.
TotalSegmentator uses ordered float32 arithmetic. Its fast, merged standard
and five individual part masks matched voxel for voxel, and each wall-time
interval included 1.0.

### Constant tiles and probability export on HCC_063

On a host tile where every voxel in each channel has the same float32 bits,
each mirrored input gives the evaluation network identical data. The built-in
plain and residual U-Nets run once on these tiles. Padding can give asymmetric
logits, so all eight outputs are still reoriented and added in the original
order. On one constant 128³ CT tile, this reduced median time from 851 to
103 ms over four repetitions. A central tissue tile used all eight forwards.
Across the two tiles, all 12,582,912 float32 logits matched bit for bit.
Six of the CT's 192 tiles were constant. Reusing their predictions reduced
the number of network evaluations from 1,536 to 1,494.

Probability export streams the same float32 NumPy array into the NPZ archive
with DEFLATE level 3. The eight-view HCC_063 archive went from 199,741,329 to
199,571,434 bytes.

Six full-CT rounds under the shared GPU lock used all six orderings of the
three wheels, with one fresh process per wheel per round and one discarded
warmup per wheel. The table gives medians and the 96.875% paired-sign interval
for the new wall time divided by each reference time. The saved wheel is the
qualified baseline for the convolution experiment above.

| Eight-view build | Wall (s) | Tiles (s) | Restoration and export (s) | Peak process (GiB) | Peak MLX (MiB) | New/reference wall ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Saved wheel | 182.610 | 167.94 | 11.86 | 6.289 | 2,995.09 | 0.837–0.901 |
| Revised convolution (`1ce73e5`) | 169.850 | 155.21 | 11.90 | 6.290 | 2,995.20 | 0.920–0.965 |
| Constant-tile reuse and level-3 export | 157.555 | 148.68 | 6.13 | 6.282 | 2,995.20 | 1.000 |

The new build saved 17.69–30.67 s per pair against the saved wheel and
5.71–13.56 s against the revised convolution. Its highest process footprint
was 6.291 GiB. Every run reproduced all 25,952,256 labels, all 77,856,768
float32 probability bit patterns and the probability properties file.
The output dimensions, affine, qform and sform matched the source CT.

TotalSegmentator fast, merged standard and each standard part reproduced every
label on the source grid. The table compares the saved wheel with the new build.
The paired wall-time intervals include 1.0 for all seven workloads, with
96.14% confidence for fast (12 rounds) and 96.875% for the others (six rounds).
Median peak MLX memory differed by less than 0.01 MiB in every workload.

| TotalSegmentator workload | Wall (s), saved → new | Peak process (GiB), saved → new | Peak MLX (MiB), new | New/saved wall ratio |
| --- | ---: | ---: | ---: | ---: |
| Fast | 0.920 → 0.935 | 6.353 → 6.354 | 4,509.03 | 1.000–1.033 |
| Standard, all five parts | 10.035 → 10.010 | 7.029 → 6.692 | 3,658.80 | 0.995–1.010 |
| Organs | 2.570 → 2.605 | 6.542 → 6.542 | 3,497.76 | 1.000–1.213 |
| Vertebrae | 2.610 → 2.580 | 6.657 → 6.657 | 3,539.71 | 0.977–1.023 |
| Cardiac | 2.565 → 2.575 | 6.192 → 6.194 | 3,372.01 | 0.985–1.032 |
| Muscles | 3.040 → 3.095 | 6.483 → 6.483 | 3,476.80 | 0.968–1.056 |
| Ribs | 3.225 → 3.215 | 6.654 → 6.660 | 3,539.70 | 0.985–1.035 |

### One view on HCC_063

With `use_mirroring=False`, the saved wheel completed one fresh-process run in
33.17 s, 150.95 s faster than its recorded eight-view median of 184.12 s. The
two masks had Dice of 0.99145 for liver and 0.97815 for tumor. Against the
HCC_063 DICOM SEG Mass annotation, tumor Dice was 0.82002 with one view and
0.81830 with eight. Both predictions overlapped both annotated components using
six-neighbor connectivity. The revised convolution reproduced the one-view mask
and probabilities bit for bit in a 35.20 s repeat. With level-3 export, one
fresh process reproduced the same one-view outputs in 28.41 s, saving 129.15 s
against the new eight-view median. Its peak process footprint was 6.439 GiB
and peak MLX memory was 2,819.20 MiB. The default uses eight views.

## TotalSegmentator standard parts on M5 Max

Measured on the M5 Max with macOS 27.2.1, Python 3.13.17, MLX 0.32.5 and
`MLX_ENABLE_TF32=0`. Each pair alternated two source trees in fresh processes
under the shared GPU lock. A pair predicted the HCC_063 organs part (291) at
fast FP32 six times after warmup, with ten rounds and the first discarded.
Intervals give the candidate's median warm time divided by the baseline's at
96% confidence.

| Change | Warm part (ms), baseline → candidate | Paired ratio interval |
| --- | ---: | ---: |
| Score view instead of an indexed copy | 1,765.8 → 1,672.8 | 0.908–0.964 |
| Fused head for 2 to 32 classes | 1,628.7 → 1,456.6 | 0.881–0.933 |

In MLX 0.32.5, indexing a network output with `[0]` copies the whole tile, which
is 200 MiB of FP32 scores for the 25-class organs head. `squeeze(0)` returns a
view. The standard parts have 19, 24, 25 or 27 outputs, so their final decoder
had written a 256 MiB feature volume before the separate head. The early-skip
decoder now feeds its last convolution with the normalized activations and
projects the result inside the normalization kernel. Cold time fell from 1,484
to 1,332 ms (0.886–0.953). The peak process footprint interval included no
change. In a separate tile probe across all five parts, the peak MLX allocation
fell from 2,387 to 2,290 MiB.

A Metal System Trace of three warm parts before and after both changes put GPU
busy time at 78% and 93% of the active span. Gaps of at least 1 ms fell from
19.8% to 5.0%.

The fused head matched normalization followed by the compiled matrix product
bit for bit for 2 to 64 outputs on a 128³ tile, and for batches of 2 and 4. One
output selects a different matrix kernel and stays on the separate head. Above
32 outputs the logits would exceed the feature volume they replace. Labels
matched the previous build on all 14,165,085 resampled voxels for each standard
part, the fast model (297) and the source FP32 route.

Four other changes kept every mask identical but were not adopted. Full one-shot
scans ran six pairs each. Median paired ratios were 1.022 for converting the
resampled CT to the reader's memory order once, 0.995 for slicing tiles from a
device copy of the padded input, 1.045 for deferring buffer-cache clearing to
the end of the run and 1.004 for blending the projected logits directly into the
FP16 window. The device copy also raised the peak MLX allocation by 46 MiB.

## MLX buffer-cache sweep

The AMOS22 `amos_0008` pancreas run spent most of its peak process footprint
on cached Metal buffers and large host allocations. The table below is from
a separate attribution run on the Apple M1 Max with the default MLX cache
limit. It uses the full 768×768×101 CT, fold 0, step 0.5, mirroring disabled
and saved probabilities.

| Point in the run | MLX active (GiB) | MLX cache (GiB) | MLX peak so far (GiB) | Physical footprint (GiB) |
| --- | ---: | ---: | ---: | ---: |
| Model loaded | 0.38 | 0.26 | 0.52 | 0.78 |
| Input preprocessed | 0.38 | 0.26 | 0.52 | 3.55 |
| Tile inference finished | 0.38 | 11.79 | 6.49 | 15.12 |
| Probabilities and labels restored | 0.38 | 11.79 | 6.49 | 21.48 |
| Peak sampled during output read-back | 0.38 | 11.79 | 6.49 | 21.62 |
| Files published | <0.01 | 12.17 | 6.49 | 21.62 |

The 50 ms sampler read the MLX allocator counters and the macOS physical
footprint together. The peak sample matched the kernel's footprint high-water
mark. The cache accounted for 11.79 GiB, or 54.5% of that peak. There was
9.45 GiB outside the active and cached MLX totals. A macOS `footprint`
snapshot during restoration attributed 12.18 GiB to graphics
and 8.64 GiB to large malloc regions at a footprint of 20.98 GiB. The initial
probe peaked at 21.65 GiB during restoration, with 11.78 GiB cached.

In this run, the host retained a 431 MiB float32 network input and 646 MiB of
float16 logits through restoration. Export also held 682 MiB of float32 probabilities,
114 MiB of uint16 labels and a 227 MiB int32 mask read back for validation.
Large malloc regions also cover resampling workspace and pages retained by
the host allocator.

With the experimental 512 MiB limit, the same case peaked at 10.51 GiB during
read-back. At the peak, MLX held 0.38 GiB active and 0.68 GiB cached. MLX trims
the cache on allocation, so frees can take it above the configured limit
between allocations. [MLX 0.32.5 Metal allocator](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/backend/metal/allocator.cpp#L174-L210)

Host restoration and export still set the peak. The anisotropic resampler
used a 2.22 GiB float64 in-plane workspace. Later, the 682 MiB resampled
logits and the 682 MiB probability volume were live together during decoding.
At read-back, 9.45 GiB of the footprint lay outside the active and cached MLX
totals. Single-case prediction now releases the preprocessed CT when inference
finishes and retains its geometry and shape for export.

### Paired results

Measured on an Apple M1 Max with 64 GB of unified memory,
macOS 27.2.1, Python 3.13.17 and MLX 0.32.4. The baseline was `2cdbac7`
with the sliding-window tile-lifetime change above. Each fresh process called
`medmlx.run` with fold 0, step 0.5, mirroring disabled, FP32 network arithmetic
(`MLX_ENABLE_TF32=0`), FP16 accumulation and probability export. The default
cache limit on this machine was 60.8 GiB. Each variant changed only the
process-local MLX cache limit.

The inputs were the paired CT and SUV PET for AutoPET `0117d7f11f` (400×400×284),
the AMOS22 `amos_0008` and MSD `pancreas_001` CTs (768×768×101 and 512×512×110),
and the four-sequence BraTS `BRATS_001` MRI (240×240×155). The released AutoPET,
pancreas and BraTS checkpoints were from Hugging Face revisions
`655190e49d0bb8cced452984fb458f2f69cd5348`,
`6bbcfea84c4a317b9deb8854eafb7392cd0cc8a6` and
`b77b65309ac6f3cd747d5b849700ee866eac220a`, respectively.
The runs processed 144, 80, 18 and 8 tiles for AutoPET, AMOS22, MSD and BraTS,
respectively.

Fresh processes interleaved in paired runs under the shared GPU lock. One warm-up per
variant was excluded. Wall time includes loading through output publication.
Tile time is the runner's inference-stage metric. The memory columns show the
largest counted MLX allocator peak and macOS `time -l` physical footprint.
Six-round ratios use 96.875% paired-sign intervals. Ratio bounds from
two-round sweeps are observed ranges. The AMOS22 sweeps each have their own
paired default-limit baseline.

| Full-volume case | Cache limit | Counted rounds | Median wall (s) | Median tile inference (s) | Peak MLX (MiB) | Peak footprint (GiB) | Paired wall-time ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| BraTS `BRATS_001` | Default | 6 | 5.56 | 2.25 | 3,063.41 | 5.21 | — |
| BraTS `BRATS_001` | 0 | 6 | 5.72 | 2.40 | 3,063.41 | 3.41 | 1.0211–1.0331 |
| BraTS `BRATS_001` | 256 MiB | 6 | 5.72 | 2.41 | 3,063.41 | 3.43 | 1.0177–1.0357 |
| BraTS `BRATS_001` | 512 MiB | 6 | 5.66 | 2.32 | 3,063.41 | 3.89 | 1.0058–1.0244 |
| BraTS `BRATS_001` | 1 GiB | 6 | 5.62 | 2.30 | 3,063.41 | 4.07 | 1.0050–1.0188 |
| BraTS `BRATS_001` | 2 GiB | 6 | 5.59 | 2.28 | 3,063.43 | 4.71 | 0.9959–1.0103 |
| AMOS22 `amos_0008` | Default | 6 | 104.58 | 83.50 | 6,858.52 | 21.64 | — |
| AMOS22 `amos_0008` | 512 MiB | 6 | 124.08 | 102.92 | 6,640.82 | 10.51 | 1.1800–1.1913 |
| AMOS22 `amos_0008` | 1 GiB | 6 | 120.15 | 99.03 | 6,640.82 | 10.88 | 1.1301–1.1494 |
| AMOS22 `amos_0008` | Default | 2 | 104.88 | 83.50 | 6,640.82 | 21.63 | — |
| AMOS22 `amos_0008` | 0 | 2 | 125.49 | 104.29 | 6,640.82 | 9.83 | 1.1917–1.2013 (observed) |
| AMOS22 `amos_0008` | 256 MiB | 2 | 125.47 | 104.37 | 6,640.82 | 10.51 | 1.1944–1.1981 (observed) |
| AMOS22 `amos_0008` | 2 GiB | 2 | 119.59 | 98.46 | 6,640.82 | 11.98 | 1.1369–1.1437 (observed) |
| MSD `pancreas_001` | Default | 2 | 30.35 | 19.88 | 6,155.88 | 13.32 | — |
| MSD `pancreas_001` | 0 | 2 | 34.93 | 24.47 | 6,155.88 | 6.55 | 1.1499–1.1524 (observed) |
| MSD `pancreas_001` | 256 MiB | 2 | 34.95 | 24.52 | 6,155.88 | 6.81 | 1.1453–1.1582 (observed) |
| MSD `pancreas_001` | 512 MiB | 2 | 35.00 | 24.58 | 6,155.88 | 6.99 | 1.1534–1.1536 (observed) |
| MSD `pancreas_001` | 1 GiB | 2 | 33.76 | 23.35 | 6,155.88 | 7.55 | 1.1115–1.1137 (observed) |
| MSD `pancreas_001` | 2 GiB | 2 | 33.76 | 23.25 | 6,155.88 | 8.57 | 1.1115–1.1134 (observed) |
| AutoPET `0117d7f11f` | Default | 2 | 58.94 | 49.13 | 2,853.42 | 7.02 | — |
| AutoPET `0117d7f11f` | 0 | 2 | 72.62 | 62.86 | 2,620.61 | 4.01 | 1.2287–1.2354 (observed) |
| AutoPET `0117d7f11f` | 256 MiB | 2 | 69.18 | 59.36 | 2,620.61 | 4.28 | 1.1719–1.1755 (observed) |
| AutoPET `0117d7f11f` | 512 MiB | 2 | 69.38 | 59.62 | 2,620.62 | 4.67 | 1.1762–1.1779 (observed) |
| AutoPET `0117d7f11f` | 1 GiB | 2 | 66.60 | 56.81 | 2,620.62 | 5.08 | 1.1288–1.1311 (observed) |
| AutoPET `0117d7f11f` | 2 GiB | 2 | 59.74 | 49.96 | 2,620.61 | 5.45 | 1.0126–1.0147 (observed) |

Direct file comparison found identical mask, probability archive and probability
properties bytes against the default-limit output for every input and limit.

No cache limit qualified. On BraTS, the 0 and 256 MiB caps had wall-time upper
bounds of +3.31% and +3.57%, and 2 GiB increased the maximum MLX peak by
20,352 bytes. Both observed AMOS22 pairs at 2 GiB also exceeded +13.6% wall
time. On that CT, 512 MiB and 1 GiB cut peak process footprint by
51.4% and 49.8%. Their wall-time intervals were +18.0% to +19.1% and +13.0% to
+14.9%, exceeding the +3% limit.

## Single-channel first convolution

MLX 0.32.5 zero-pads the input and weight of a 3-D convolution up to a multiple of
16 channels when the input channel count is not a multiple of 16. The first
convolution of a one-channel model therefore computes sixteen products per kernel tap
and holds a 16-channel copy of each tile. A convolution from one float32 channel to 32 outputs with
a 3×3×3 kernel, stride 1, padding 1 and dilation 1, the first convolution of the
released liver model, now runs on a Metal kernel: one thread per voxel reads the 27
taps once and accumulates every output channel with `fma` in weight order. The bias
stays in the instance-normalization kernel. Every other convolution keeps `mx.conv3d`.

The kernel returns the bits of `mx.conv3d`. On MLX 0.32.5, nine inputs were compared
with the released liver weights and again with random weights, 943,017,312 output
values each time, without a differing bit pattern: five 128³ HCC_063 CT tiles
(interior, first, last, edge, and mirrored on all axes), a 97×153×131 crop, a batch
of two tiles, a 64³ array with zeros, negative zeros, subnormals and rescaled values,
and a random 256×256×192 array. SIAM and the pancreas model have the same first
convolution; their fold-0 logits on one HCC_063 CT patch each (256×256×192 and 192³)
are also bitwise unchanged, as are the liver fold-0 logits summed over eight mirrored
passes of one 128³ tile.

Measured on Apple M5 Max, MLX 0.32.4, `MLX_ENABLE_TF32=0`. Paired
runs alternate the two paths in fresh processes under the shared GPU lock for six
rounds (97% intervals):

| Measurement | `mx.conv3d` | Metal kernel |
| --- | ---: | ---: |
| Bias-free 1→32 convolution of one 128³ CT tile | 5.29 ms | 0.84 ms (×0.157-0.163) |
| Peak MLX memory of that convolution, buffer cache cleared | 511 MiB | 383 MiB |
| One mirrored liver tile (8 passes) | 872.9 ms | 810.1 ms (×0.914-0.940) |
| Peak MLX memory, one mirrored tile | 2,999 MiB | 2,356 MiB |

MLX 0.32.5 marks the sliced output of its padded small-channel convolution as
contiguous, so the normalization kernel no longer copies the `mx.conv3d` output.
Eight mirrored passes of one 128³ liver tile, each evaluated before the next, peak
at 2,340 MiB on both paths with MLX 0.32.5, against 2,419 MiB (`mx.conv3d`) and
2,212 MiB (kernel) with MLX 0.32.4 in the same script. On MLX 0.32.5 the kernel
saves compute, not tile memory.

The full HCC_063 CT with the released liver weights, fold 0, 0.5 step and eight
mirrored views (192 tiles, 1,536 network passes), label-only output, as medians and
ranges of the six rounds:

| Measurement | `mx.conv3d` | Metal kernel |
| --- | ---: | ---: |
| Whole-case wall time | 189.4 s (185.7-197.3) | 168.3 s (163.9-178.1) |
| Tile inference | 179.0 s (175.0-186.9) | 158.1 s (153.7-167.8) |
| Peak MLX memory | 4,160 MiB | 3,517 MiB |

The kernel path was faster in every round, by 12.0 to 30.7 s (×0.842-0.937); the
mirrored-tile difference alone accounts for 12 s over 192 tiles. Each path reached the
same peak in every run. With saved probabilities the peak fell from 3,694 to 3,051 MiB.

The label-only and saved-probability outputs of the two paths are identical: the masks
agree in all 25,952,256 voxels and the 77,856,768 saved float32 probabilities have
equal bit patterns, matching the earlier Metal outputs. The
comparisons with the pinned CPU predictor above are therefore unchanged: no label
disagreements, liver and cancer Dice 1.0, maximum absolute probability difference
9.39e-4 and mean 6.86e-10.


## Liver CT peak memory estimates

The `nnunet-liver` declaration exposes a header-only estimate of peak MLX allocations
for the released model on M5 Max. It covers cubic inference patches of 64, 96, 128
and 160 voxels and both fast precision modes. Explicit weight folders use the
model-wide reference because their plans and architecture can differ.

The estimate uses the full input extent before the nonzero crop. It converts the CT
header shape and spacing to the released network grid (0.767578125 × 0.767578125 ×
1 mm in XYZ) and pads each axis to at least the patch edge. For padded dimensions
`X, Y, Z` and edge `E`, predicted bytes are
`fixed + tile_coefficient * E³ + (4 * Z + 16 * E) * X * Y`. The last term models
the resident scan and rolling blend slabs. Fixed and tile coefficients were fitted
by least squares on 3D-IRCADb case 11 and a central crop of the same CT. Mirrored
inference adds the median calibration residual for the corresponding precision.
The MLX counter measures device allocations and excludes CPU-side storage.
