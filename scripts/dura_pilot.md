# Reviewing a gap in the dura on 0.25 mm MRI

Start with a short segment where a line through the dura crosses it once. The
editor fits two boundaries to the native T1. In gap-only mode it preserves
every existing SIAM dura voxel. The output is a proposed patch for review.
The source MRI and the whole-head segmentation stay unchanged.

## Prepare one case

Run the commands from the repository root with the [project environment](../README.md#install)
active. The scripts live in the checkout. Set `T1` to a full-head, unstripped,
0.25 mm isotropic NIfTI. The examples use the original T1 average for
`sub-yv98` from [OpenNeuro ds003563](https://openneuro.org/datasets/ds003563).
Keep this MRI and the case folder in place. Choose fresh output paths for each run.

```bash
work=results/dura-example
python -m scripts.dura_pilot prepare "$T1" "$work/case"
python -m scripts.dura_pilot find "$work/case" --limit 8
```

Preparation averages 2 × 2 × 2 blocks, places each voxel at its block center
and repeats the last voxel on odd axes. It runs all folds of the SIAM v4
tissue, CSF and Head stages. Use `--folds 1` for a shorter setup check.
The search ranks gaps near gray matter by support on opposite sides. It can
miss a completely unlabeled sheet. Choose a center on the MRI in that case.

## Segment the entire scan automatically

For a full scan with even dimensions, run the following command after
`prepare`. It needs no patch, points or brush marks. The search step is optional.

```bash
python -m scripts.dura_whole "$work/case" "$work/whole"
```

The second SIAM pass shifts the sampling grid by one native voxel on each
axis. Both passes use the same folds. The fit samples the native T1 across
the local sheet, using the cranial dura labels from the CSF branch. A weak
profile keeps the first prediction. The fit can miss sheets outside the
neighborhood of both predictions. Review joins near cortex and vessels.

Open `whole/dura.nii.gz` over the original T1. All masks use its native grid.
Compare the result with `siam.nii.gz` at the zero-based file indices in
`review.tsv`. The table ranks 8 mm blocks by conflicts and uncertain edits.
Its scores describe review volume. They do not estimate accuracy.

- `changes.nii.gz` stores additions as 1 and removals as 2.
- `additions_only.nii.gz` keeps every original label and includes all additions,
  including boundary changes outside gaps.
- `review.nii.gz` stores overlapping flags. Use a bitwise AND with 1 for
  additions, 2 for removals, 4 for grid disagreement, 8 for weak evidence,
  16 for additions in predicted gray matter, 32 for vessel conflicts,
  64 for additions outside both predictions and 128 for unresolved locations.

To repeat the fit without running either model again, pass
`--shift "$work/whole/shift"` and choose a fresh output directory.

## Inspect and mark the upper falx

Give `patch` the native, zero-based file indices. Choose the file axis closest
to perpendicular to the sheet. All later coordinates are local to the patch.
These coordinates apply only to the original average above.

```bash
p="$work/falx"
python -m scripts.dura_pilot patch "$work/case" "$p" --ijk 313 435 682 --axis i
python -m scripts.dura_pilot inspect "$p" "$work/before.png"
python -m scripts.dura_pilot profile "$p" --ijk 17 24 29
python -m scripts.dura_pilot refine "$p" "$p/gap" --gaps-only \
  --positive 16 24 5 --positive 16 24 35 --positive 17 24 29 \
  --negative 12 24 5 --negative 20 24 5 --negative 12 24 35 --negative 20 24 35
python -m scripts.dura_pilot inspect "$p" "$work/after.png" --run "$p/gap"
```

The PNG rows show sections through i, j and k. In each row, the first
remaining index increases to the right and the second increases upward.
Compare the native MRI with SIAM in blue and the proposed mask in amber.
Move the inspection point with `--ijk`. Review adjacent sections in a NIfTI
viewer using `t1.nii.gz`, `baseline.nii.gz` and `proposal.nii.gz`.

- For brush input, copy `marks.nii.gz` and paint 1 for dura and 2 for nearby
  tissue to exclude. Leave other voxels at 0. Supply the copy with `--marks`.
- In gap-only mode, include a positive point in each disconnected gap. A
  conflicting point on a protected line stops the edit. Omitting
  `--gaps-only` refits the sheet and can remove existing labels.
- The default uses the left and right CSF-branch dura labels. Add
  `--include-head` only if the annotation protocol includes Head-branch dura.
  For a second contrast, pass `--t2` a registered T2 patch. Check the alignment
  at the boundary. Matching image dimensions and transforms alone cannot establish it.
- The solver compares seven intensity samples across the sheet to the marked
  profiles. A graph cut limits variation between neighboring boundaries.
  `--cap-mm` sets the projected span along the selected axis, initially
  1.5 mm. Reorient or split the patch at folds, crossings and sinus junctions.

The edit folder records the input marks, masks and counts. In
`changes.nii.gz`, 1 means added and 2 means removed. Inspect all additions
that overlap SIAM gray matter. Either mask can be wrong.

## Evaluate a separate block

Use a dense, independent binary tracing on the entire patch grid. Keep the
expert tracing separate from the marks used to fit the proposal.

```bash
python -m scripts.dura_pilot score "$p" "$p/gap" "$REFERENCE"
```

The report compares both masks with the tracing. It counts reference voxels
excluded by the chosen SIAM tissue branches. Edge error uses only lines
where both masks contain one interval. Read it alongside missed, spurious
and multilayer counts. Compare manual tracing, SIAM editing and assisted
editing on separate matched blocks. Time each through expert acceptance.

## Optional local MCP session

Use a trusted client with the project and MCP Python SDK 2.x available
(tested with 2.3.0). Start a fresh session over standard input and output.

```bash
python -m scripts.dura_mcp "$work/case" "$work/session"
```

Use `find_uncertain_regions` and `inspect_region` to select a patch.
Use its ID with `sample_intensity_profile` and `refine_dura`, then pass
the returned edit ID to `compare_masks` or `request_review`. The latter
saves a local note and PNG. The client receives the requested images and
measurements. The server exposes one case and has no whole-head writeback.
