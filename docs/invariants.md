# Inference and training invariants

Run `make prove` with Z3 on the path. The solver checks proof obligations and
witnesses in [geometry.smt2](../tests/proofs/geometry.smt2),
[convolution.smt2](../tests/proofs/convolution.smt2),
[arithmetic.smt2](../tests/proofs/arithmetic.smt2),
[storage.smt2](../tests/proofs/storage.smt2),
[restore.smt2](../tests/proofs/restore.smt2), and
[sitk_fast_fp16.smt2](../tests/proofs/sitk_fast_fp16.smt2). Hypothesis exercises the
Python and MLX implementations through `make test-qualified`.

## Proof obligations

| Operation | Assumptions | Result |
| --- | --- | --- |
| Annotated training patch | Positive image and patch widths, center inside the image | The source slice contains the center. Its destination interval fits the patch. |
| Sliding-window spacing | Ideal real-arithmetic starts, stride strictly below the patch width, rounding error at most half a voxel | Consecutive rounded starts leave no gap. At a full-patch stride the ideal starts are integers. |
| Streaming accumulation | Starts are nondecreasing and tiles extend forward from their starts | Later tiles cannot update finalized planes. The carried planes keep their global coordinates. |
| Single-window accumulation | One unmirrored tile covers the padded slice and its Gaussian weights are positive and finite | The normalizer equals the Gaussian. The score must still be weighted and rounded before division. |
| Single-fold inference | The host predictor returns finite float16 or float32 scores | Dividing the fold by one preserves every bit, including signed zero. |
| Cropped score sinks | A crop and consecutive completed slabs use half-open intervals | Every retained plane has valid source and destination offsets and is written once per fold. |
| Separate-axis nearest restore | Runs share successive half-open boundaries. Each run uses a single pinned nearest source index. | The target runs partition the output. In-plane interpolation and class argmax can be computed once per selected source plane. |
| Coarsest spacing selection | Positive finite binary64 spacings and round-to-nearest-even division | Dividing a larger spacing by a smaller one rounds above 1. Testing the spacings for equality therefore preserves the set of coarsest axes. |
| Cubic spline coefficient storage | The padded half-pixel coordinate is in `[11.5, width + 11.5]` and below `2^53`. Cubic taps span `floor(coordinate) - 1` through `floor(coordinate) + 2`. | Two halo planes on each side retain every tap. Subtracting ten from the padded binary64 coordinate is exact and preserves its fractional part. SciPy still filters complete lines in the original axis order. |
| Linear label resampling | Nonnegative tap weights with positive total. Each face contains its anchor. | A label outside the stencil cannot win. The joined neighborhood is homogeneous exactly when both faces are homogeneous and their anchors match. A separate-axis pass over two distinct labels has at most one strict majority. |
| Folder prediction budget | Each retained preparation and export fits its assigned slot. Larger inline inputs drain queued exports before inference. | The combined slot-sized payloads fit the configured budget. A prepared inline input that fits the total budget can be reused. |
| Raw prediction timing | Exact clock differences, with device restoration inside the inference interval and export after inference. | Tile inference excludes the device restoration interval. Restoration and export include it once. |
| Crop placement and axis order | A half-open crop lies inside its source grid. The plans give a permutation of the three spatial axes. | Every local crop coordinate maps inside the original volume. Applying the inverse permutation restores each axis. |
| Raw nonzero crop | Opposite corners have a nonzero value in at least one modality each. Hole filling uses SciPy's default axis connectivity. | The corners determine the full crop extent. Outside the nonzero bounding box, a straight background path reaches the grid boundary. Filling holes on the crop preserves which background voxels are enclosed. |
| Training foreground admission | Raw labels are consecutive from zero, with an optional trailing ignore ID. The crop is half-open in the plans' axis order. | Each excluded voxel lies in exactly one exterior slab. A crop loses no foreground if those slabs contain only background and ignore labels. |
| Fused label decoder | At most 65,535 exclusive classes indexed from zero | The uint16 value 65,535 can signal invalid scores without colliding with a class. |
| Label-map storage | Integral labels from 0 through 65,535, with uint8 selected below a maximum of 255 | Narrowing to the chosen unsigned dtype preserves each label. |
| Cascade label conversion | The source label is uint64 and the target contract requires a nonnegative int32 | Narrowing preserves the label exactly if and only if it is at most `2^31 - 1`. |
| NIfTI intensities | Finite float32 or integers of at most 32 bits, with unit scaling and round-to-nearest-even | Direct conversion to float32 agrees with conversion through float64, including the sign of zero. |
| Integer modality stacking | Boolean or signed and unsigned integers of at most 64 bits | Conversion to float32 always produces a finite value. Floating modalities still require a finite-value check. |
| Staged label readback | Reader and prediction grids match. The expected label is uint16 and the stored value is represented exactly in binary64. | Direct numeric equality is equivalent to checking the stored voxel's integrality and int32 range, converting it to int32, and comparing it to the expected label. |
| Staged probability readback | Two binary32 values compare numerically equal. | They share the same encoding unless they are opposite signed zeros. Byte comparison distinguishes both representations. |
| Probability archive blocks | Fixed-width half-open payload blocks begin at byte zero. The last block stops at the payload length. | Each block is nonempty and in bounds. Adjacent blocks meet at a shared boundary, so writing them in order covers each payload byte once. |
| Source-order convolution | Channel blocks of one or eight and valid window counts | Advancing the cached offset preserves the eight-product reduction order. Every tap fits the padded grid, and virtual halos select the same interior coordinates as stored halos. |
| Residual shortcut | An odd, same-padded kernel and an unpadded average pool with the same positive stride, on an axis at least as wide as that stride | The shortcut and convolution have the same number of positions if and only if the input width is divisible by the stride. |
| Nonoverlapping transposed convolution | Positive kernel width equal to stride | Interleaving the input and kernel axes stays within the output grid. Distinct inputs occupy disjoint output intervals. |
| Fused LeakyReLU | Real inputs and slopes in [0, 1] | The maximum of the input and scaled input agrees with the piecewise activation. |
| Streaming argmax | Finite ordered scores and the earliest previous maximum | Replacing the winner only on a strict increase preserves the earliest maximum by induction. |
| Same-grid class reduction | Finite binary16 or binary32 scores on the output grid | The sign-adjusted unsigned key preserves numerical order and ties. It gives both signed zero values the same key. |
| Resized coordinate tables | The sum of the three target extents fits in int32. | The concatenated axis data and every offset into it fit in int32. |
| Certified class restoration | Finite FP16 scores of magnitude at most `2^14`. All eight source taps select the same class with a measured lead greater than `S/128`, where `S` is the larger of one and the maximum absolute score. | The class stays strictly ahead after trilinear interpolation and FP16 rounding. |
| Half-score validation | Binary16 encoding with the sign bit masked off | Values at or above `0x7c00` are exactly the infinities and NaNs. The range scan can read the original words. |
| Streaming label validation | Every valid label is below the maximum uint16 value. The crop is filled from its overlapping slabs. | The maximum of the retained output detects an invalid label. Padding never contributes to the check. |
| Saved probability ensembling | Float32 probabilities in [0, 1] and round-to-nearest-even. The extrema propagate NaNs. | The extrema reject exactly the same non-finite and out-of-range inputs as the per-element checks. The ordered sum stays nonnegative and finite. |
| Connected-component crop | The box contains every selected voxel | Subtracting the box origin preserves the horizontal, vertical and diagonal adjacency relations. Component sizes and ties are preserved. |
| Region validation | Finite float32 logits and round-to-nearest-even exponential, addition and division | The first logit with sigmoid strictly above 0.5 is `0x1.800002p-24`. The exponential midpoint maps to `-log(1 - 3·2^-25)`, which lies between adjacent float32 logits. |
| SimpleITK LPS<->RAS geometry | Positive spacings and orthonormal 2-D/3-D direction cosines | The LPS-to-RAS diagonal flip is an involution that preserves column orthogonality and recovers exact squared spacings and directions. |
| Ring-buffer depth advance | Positive depth, valid ring offset, and completed count in `[1, depth]` | Logical planes map bijectively into `[0, depth)`. Rotating the ring preserves carried overlap slots in place and keeps finalized slots disjoint from carried planes. |
| `fast-fp16` weights and single-fold division | Normal float32 weights within binary16 max and non-NaN binary16/binary32 fold scores | Casting bounded weights to binary16 stays finite. Dividing a single fold by one preserves every bit, including signed zero. |

The geometry obligations use integer or real models. Generated tests and pinned
upstream comparisons exercise actual array layouts, dtype conversions, and
Metal arithmetic. Filesystem checks exercise real publication paths under
controlled interleavings.

### FP16 restoration bound

The bound uses the safe Metal arithmetic mode and the existing source-order
interpolator. Let `δ = 2^-18 S`. Each FP32 operation in the double-single sums
and products has an absolute rounding error at most `δ`. The checked
intermediates are smaller than `17 S`, where rounding costs at most
`2^-23 × 17 S`. Flushing FP32 subnormals fits the remaining allowance.
A contracted multiply-add contributes one rounding error. [Metal Shading Language Specification, chapter 8](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf).

The double-single product costs at most `9δ` and the sum costs at most
`8δ`. Both leave a residual of magnitude at most `3δ`. A split axis
weight differs from its binary64 value by less than `2^-46`, adding at
most `δ` per multiplication. Each tap uses three products and the
accumulator adds eight taps, for a total of `304δ`. A partial exact sum
with `k` taps is bounded by `k S`, and its high component is bounded by
`k S + (38k + 3)δ` before any half conversion. The sum of all tap
weights differs from one by at most `2^-50` because each axis uses a
rounded complement.

The remaining budget covers half subnormals during input conversion, the
final half rounding, and the reflected neighbor used to correct a midpoint.
The absolute error of each output score is at most `640δ`. The measured
source lead implies an exact lead greater than `31 S/4096`. Even with a
total tap weight of `15/16`, that lead is larger than twice the score error.
The proof checks the error model for the kernel operations. Generated Metal
tests compare the actual implementation with the materialized resampler.

## Counterexamples

- FP16 sums depend on grouping. The folds `2048, 1, -2048` sum to zero in
  source order and one when the last two folds are grouped first.
- The weighted score `0.5 × 2^-24` rounds to zero in float16. Dividing by
  `2^-24` then returns zero even in a single tile.
- On the tested Metal restoration path, an identity interpolation of binary32
  scores `[0, 2^-149]` flushed the higher score to zero and selected channel 0.
  Comparing the original words selects channel 1. The generated property also
  checks flipped NumPy views, which require contiguous storage for MLX import.
- FP16 logits `(0, 2^-24)` and `(2047, 2048)` both favor class 1 at the
  source. At target index six of a 2-to-10 resize, both classes round to
  1638. The first-maximum rule selects class 0.
- Comparing FP16 logits with the FP32 magnitude limit narrowed that limit
  to infinity and admitted both signs of infinity. The device path now checks
  the original half encodings.
- A resize target of `(2^31 - 1, 1, 1)` meets the int32 volume limit.
  Its last coordinate table starts at index `2^31`. Resized grids now
  check the table length separately. The generated regression exercises
  the support check at this boundary.
- A 32×32 activation crosses the Winograd threshold when the batch grows
  from one to four. On 16 coronal projections of HCC_063, batched TS2D cardiac
  inference changed 7,957 of 7,682,992 scores and one voxel label. Keeping one
  slice per network call preserved every score. [MLX 0.32.5 dispatch](https://github.com/ml-explore/mlx/blob/cfc675e9e59cb6ee29a647cf8fe87ef844eff879/mlx/backend/metal/conv.cpp#L1414-L1495), [TS2D cardiac weights](https://zenodo.org/records/16985939).
- A nearest-axis resize from 2 to 49 planes selects source plane 0 at target
  index 24. Exact rational arithmetic selects 1. The binary64 coordinate is
  just below the boundary.
- A small positive region logit such as `2^-25` can produce a float32 sigmoid
  of exactly 0.5. The region requires a probability strictly greater than 0.5.
  On the pinned Apple CPU PyTorch build, the scalar and vector sigmoid also
  disagree at logit `3·2^-25`. Native validation uses the rounded-stage boundary.
- A 5×5×5 filter has 125 tap offsets. The older packed convolution initialized
  only the first 64 entries on small outputs and reached tap 64 in the ninth
  fragment. Larger filters now compute offsets directly.
- Half scores `1.75` and `1.7509765625` tie after division by `1.5` and rounding
  to half. Taking argmax before normalization selects class 1. Taking it after
  normalization selects class 0.
- Rounded tile starts can repeat. Width six, patch width four and a step
  fraction of 0.18 give starts `0, 1, 1, 2`. Repeating that tile retains
  upstream accumulation and callable-model behavior.
- Positive step fractions can still overflow the size of a tile schedule.
  With width one and the smallest positive binary64 fraction, one voxel of
  excess requires more offsets than Python can index. The planner raises
  `ContractError` before building the schedule.
- An output can disappear between the existence and stat checks on a
  completion receipt. The check treats that generation as incomplete.
- Converting the int32 upper limit to float32 rounds up to `2^31`. A TIFF
  containing that value used to pass the comparison. With NumPy 2.5.4 on
  Apple silicon, conversion produced `2^31 - 1` and a warning. The range check
  now compares the maximum as a Python integer.
- A residual convolution at width 3 and stride 2 produces two positions.
  Its pooled shortcut produces one position. MLX formerly broadcast the
  shortcut over both convolution positions. The block now requires equal shapes.
- Nearest resampling through float64 changes the label `2^53 + 1` to `2^53`.
  The nearest gather now copies integer IDs directly.
- The host probability decoder used to cast winning class `65536` to `0`.
  Exclusive class indices and positive region labels now need to fit uint16.
- An unsigned cascade label of `2^31` becomes `-2^31` when narrowed to int32.
  Preprocessing checks the range of the source labels before casting.
- A gzip member can end inside the NIfTI header. Decoding that member alone
  cannot supply the voxel payload. The block reader uses the standard
  streaming reader when the decoded size differs from the header's extent.
  Generated NIfTI-1 and NIfTI-2 inputs exercise concatenated members and padding.
- Distinct labels with two weights of exactly 0.5 both fail the legacy
  separate-axis threshold. The unassigned output is zero, even when the
  source volume has no label zero.
- The first sample of a twofold upsample uses the coefficient at index −2.
  With a one-voxel halo that coefficient would be replaced by the edge.
  For a one-to-three resize, adding two to the half-pixel coordinate directly
  gives a different binary64 fraction than adding twelve and subtracting ten.

## Historical regression coverage

The current branch, tags, and retained pull request heads start at the
`v0.6.4` snapshot. The local reflogs expose earlier commits back to
`v0.5.1`. The table records checked fixes from both histories.

| Fix | Coverage |
| --- | --- |
| Cascade label narrowing, `0e7c58c` | Generated uint64 values and shapes preserve labels through transpose and conversion within the int32 range. Out-of-range labels raise before interpolation. |
| On-disk label precision, `0e7c58c` | Generated compressed and uncompressed NIfTI files preserve int32 IDs above `2^24` with and without reorientation. The parent revision changes `2^24 + 1` to `2^24`. |
| Runner validation and CLI parity, `07bcf71` | Generated missing modalities at different channel positions fail before weight resolution. Existing integration cases compare the runner and CLI outputs. |
| CT normalization used the wrong population, `b72228a` | Generated training intensities and foreground extents exclude held-out and ignored voxels. See `test_native_ct_plan_fits_training_foreground_only`. |
| Sparse annotations and Dice grouping, `9388a5f` | Generated annotation locations, augmentation and sampling seeds retain an annotated voxel. Generated probabilities and imbalanced groups match separate binary loss formulas. |
| Class-weighted cross-entropy, `ec0c04c` | The same generated loss check measures the independent inverse-square-root weighting formula. |
| Cache path escaped the selected model entry, `53baf94` | Generated parent-component depths resolve to the same entry and preserve a neighboring file. |
| Output publication could clobber a competing file, `f9dfb31` | Generated collisions at each generation member preserve the competitor and roll back owned files. |
| Staged output verification, `f9dfb31` | Generated label voxels compare exactly on the source geometry. A one-ULP fractional change fails verification. Generated dtype cutoffs also preserve the complete uncompressed NIfTI bytes. |
| Per-fold FP16 rounding, `0f532b5` | Generated fold values and counts match an independent IEEE-binary16 replay. Recorded upstream folds remain in the suite. |
| Decoder held consumed encoder skips, `0f532b5` | Generated 3-D residual eval inputs and strided encoder outputs compare logits and measure active Metal storage before the final upsample. [MLX active memory](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.get_active_memory.html#mlx-core-get-active-memory). |
| Cropped score accumulation | Generated widths, padding and fold counts match explicitly padded prediction cropped after inference. Generated FP16 schedules match the pinned upstream accumulator. |
| Constant mirrored tiles, `3874ee4` | Generated inputs cover a constant tile followed by a tile with one different voxel. Generated mirror axes and score sequences retain all forwards for a stateful callable. |
| Previous tile storage overlapped the next forward, `c5670ad` | Generated strided FP16 predictions verify that the next forward starts without retaining the prior output's backing allocation after synchronization. [MLX active memory](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.get_active_memory.html#mlx-core-get-active-memory). |
| FP16 restoration and separate-axis rounding, `b8a15ca` | Generated anisotropic axes, shapes, plane orders and flipped FP16 channels match the pinned resampler after both passes. Generated shared source winners can tie at an interpolated target, where the earliest class wins. |
| Device restoration timing and serial case lifetime, `d3469f0` | A generated clock assigns independent durations to input preparation, inference, device restoration, and saving. Generated folder lengths and export modes check that each prior case releases its arrays before the next inference. The parent revision misattributes restoration time and retains a preceding label map. |
| Sparse label IDs caused excessive allocation, `5741548` | Generated nonconsecutive positive integers, including values above the index range, raise a contract error. |
| SIAM output aliased its input, `c147f1e` | Generated voxel sizes and path alias forms protect the scan before model loading or reorientation. |
| Slice storage and probability rounding, `5cd0c60` and `757d4a4` | Generated head sizes and layouts preserve probability values and input ownership. Generated 2-D volumes match ordered individual slices, including a native model whose 32×32 activations cross the MLX dispatch threshold at a batch size of four. Generated adjacent half scores preserve earliest-class ties after normalization. Chunk placement retains independent examples. |
| Dtype mutation in properties, `07148f5` | Generated supported affine layouts round-trip. Dedicated malformed fixtures exercise the rejection boundary. |
| Largest-component filtering, `c486a81` | Generated label and region masks match the pinned full-connectivity filter. Generated crop offsets and reversed views preserve tied diagonal components and leave other labels intact. |
| Unsigned validation labels, `c22b4ff` | Generated signed and unsigned volumes with different memory layouts count ignored and foreground voxels across held-out cases. The parent revision fails with NumPy 2.1.3. |
| Ordered convolution tap coverage | Generated odd filters, strides and channel counts agree with an independent dense integer convolution. The pinned source-order checks retain their floating-point references. |
| Native region validation | Generated adjacent float32 logits match the strict rounded sigmoid decision through whole-case scoring. |
| Cascade masking, topology, spline options and ensemble geometry, `f9dfb31` | Generated masks preserve caller arrays and normalize over the correct voxels. Generated kernels, slopes, keyword typos and grid orientations exercise the rejection boundaries. Omitted and explicit separate-axis policies match the pinned upstream labels. |
| Cache invalidation, `f9dfb31` | Generated source spacing and label metadata changes invalidate reused conversions. Generated missing weight, state and metadata files force a rebuild. Host and worker integration checks cover malformed receipts. |
| Metal linear resampling, `3a1f908` | Generated half-pixel grids and strided input arrays agree with independent interpolation. Constant channels retain normal, maximum and subnormal float32 values. |
| Host export without MLX installed, `72b0225` | Generated label and probability maps publish complete NIfTI generations with an absent MLX version in their receipts. |
| Spline label resampling | Generated grids, strides, layouts, label sizes and tie modes agree with pinned upstream. Nearest integer selection preserves signed and unsigned IDs beyond the binary64 precision limit. |
| Inline folder preparation | Label-only and probability exports preserve serial results with workers and constrained slots. The inline path reads each source once when its prepared array fits the total budget. |
| Training checkpoint repair and warm-start compatibility, `b72228a` and `9388a5f` | Generated label and activation changes reject incompatible warm starts. Targeted integration checks retain the checkpoint and resume scenarios. |
| Residual grid and label narrowing | Generated axes, strides and block variants reject mismatched shortcut grids. Generated float labels near the int32 limit reject overflow. Scaled and unscaled NIfTI inputs and strided label outputs compare with the prior conversion and geometry. |

Pre-fix replays confirmed failures for the CT fit, sparse sampling, FP16
resampling and fold order, conversion-cache locality, and no-clobber
publication. The old decoder kept the consumed skip allocation through the
final upsample. The earlier conversion cache reused stale spacing metadata.
Replays also failed on cascade normalization, unqualified plain
and residual topologies, unknown spline options, and mixed ensemble grids.
To replay a fix, export the parent revision's `src` directory
with `git archive` and use it on pytest's `pythonpath` with the current test.
