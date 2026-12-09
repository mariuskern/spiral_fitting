# Winding

## Getting started

Run commands from `winding/`. Replace `<...>` with your values. Triplets use **Z Y X** order.

### 1. Create the environment

```bash
uv venv
source .venv/bin/activate

uv pip install -r requirements.txt
```

### 2. Run the pipeline

```bash
python sheet_pipeline.py \
    --volume "<ct_volume>" \
    --pred "<surface_prediction>" \
    --device "<device>" \
    --workers "<worker_count>" \
    --min-cc "<min_component_voxels_eg_50>" \
    --out "<pipeline_out>" \
    --ct-dataset "<ct_dataset>"
```

| Argument | Purpose |
| --- | --- |
| `--volume` / `--ct` | **Required.** CT volume path; aligned with the prediction. |
| `--pred` | **Required.** Surface prediction path. |
| `--ct-dataset` | Array path inside the CT Zarr group; omit for a standalone array. |
| `--pred-dataset` | Array path inside the prediction Zarr group. |
| `--out` | Pipeline output directory. |
| `--block-shape <z> <y> <x>` | Processing block dimensions in voxels. |
| `--overlap <z> <y> <x>` | Block overlap in voxels. |
| `--z0` | First input Z slice, inclusive. |
| `--z1` | Last input Z boundary, exclusive. |
| `--threshold` | Keep prediction values above this threshold. |
| `--min-cc` | Minimum connected component size in voxels. |
| `--core-dist` | Minimum distance from the mask boundary for watershed seeds, in voxels. |
| `--min-core` | Minimum watershed seed component size in voxels. |
| `--no-merge` | Flag: skip instance merging. |
| `--no-ct-gating` | Flag: skip filtering the prediction by positive CT values. |
| `--no-split` | Flag: skip CT-based splitting of fused stacks. |
| `--mega-frac` | Minimum share of block foreground for an instance to become a split candidate. |
| `--min-center` | Minimum centerline component size in voxels for splitting. |
| `--no-previews` | Flag: skip preview images. |
| `--device` | Compute backend: `cpu` or `cuda`. |
| `--tensor-chunk-depth` | Z slices per structure tensor workspace; controls memory use. |
| `--eigh-chunk` | Maximum matrices per eigenvalue batch; controls memory use. |
| `--oom-policy` | CUDA memory failure: `cpu` retries on CPU; `error` stops. |
| `--workers` | Number of parallel block processes. |
| `--no-progress` | Flag: hide the progress bar. |
| `--resume` | Flag: reuse completed blocks with matching configuration; rebuild stitching. |
| `-h` / `--help` | Flag: show CLI help and exit. |

### 3. Create the constraints

```bash
python sheet_constraints.py "<pipeline_out>" \
    --out "<constraints_out>" \
    --scale "<scale_z>" "<scale_y>" "<scale_x>" \
    --full-shape "<size_z>" "<size_y>" "<size_x>" \
    --pitch-vox "<winding_spacing>"
```

| Argument | Purpose |
| --- | --- |
| `<pipeline_out>` (`run_dir`) | **Required.** Pipeline output directory containing `local_run.json`. |
| `--out` | Constraint output directory. |
| `--scale <z> <y> <x>` | **Required.** Factors mapping input to original voxel coordinates. |
| `--full-shape <z> <y> <x>` | **Required.** Original volume dimensions in voxels. |
| `--umbilicus` | Existing scroll axis JSON; mutually exclusive with `--axis`. |
| `--axis <x> <y>` | Fixed scroll axis in input XY voxels; otherwise estimated from the mask. |
| `--only-umbilicus` | Flag: create only axis JSON, report and preview. |
| `--pitch-vox` | Expected winding spacing in input XY voxels; required unless `--only-umbilicus`. |
| `--z-step` | Input Z sampling interval for axis estimation and relative windings. |
| `--smooth-window` | Odd median filter window for the estimated axis. |
| `--min-pixels` | Minimum mask pixels per slice for axis estimation. |
| `--max-jump` | Axis jump limit between control points, in original XY voxels. |
| `--batch-slices` | Slices composited per batch; controls memory use. |
| `--min-volume` | Minimum instance size in input voxels for same-winding constraints. |
| `--points-per-instance` | Maximum sampled constraint points per instance. |
| `--candidates-per-instance` | Candidate point reservoir size per instance and sampling pool. |
| `--point-spacing` | Minimum sampled point spacing in input voxels. |
| `--max-instance-fraction` | Reject instances reaching this share of total foreground; `1` disables the filter. |
| `--max-deep-frac` | Maximum fraction of deep interior voxels per instance. |
| `--rays` | Radial sampling rays per slice for relative windings. |
| `--ray-step` | Radial sampling interval in input XY voxels. |
| `--min-support` | Minimum slice/ray observations supporting a relative-winding pair. |
| `--no-progress` | Flag: hide progress bars. |
| `-h` / `--help` | Flag: show CLI help and exit. |

### 4. Visualize the constraints

#### View a 3D plot and an XY projection

```bash
python view_sheet_constraints.py "<constraints_out>" --no-ct
```

#### Browse CT slices with constraint overlays

```bash
python view_sheet_constraints.py "<constraints_out>" \
    --ct "<ct_volume>" \
    --ct-dataset "<ct_dataset>" \
    --ct-scale "<scale_z>" "<scale_y>" "<scale_x>" \
    --slice-thickness "<overlay_thickness>"
```

| Argument | Purpose |
| --- | --- |
| `<constraints_out>` (`directory`) | **Required.** Directory containing `same_windings.json`, `relative_windings.json` and `umbilicus.json`. |
| `--out <path>` | Save the initial view as an image instead of opening an interactive window; `--slice` selects the saved CT slice. |
| `--z-range <min> <max>` | Keep only constraints and the scroll axis within this **original Z coordinate** interval (both bounds included), in both plots. Also restrict the CT slider to slices in this interval. A relative-winding group is shown only if all its points are inside. Does not crop X/Y. |
| `--right-z-range <min> <max>` | Restrict **only the right plot** to this original Z interval (both bounds included), keeping the left 3D plot unchanged. Without CT, project only constraints and the scroll axis in this interval; with CT, also limit the slider and point overlay to this interval. Relative-winding groups require all points inside. If combined with `--z-range`, the right plot uses the intersection; disjoint ranges are rejected. |
| `--z-exaggeration <factor>` | Stretch the Z axis visually in the **left 3D plot**; default `1`. Does not change coordinates, filtering or the right plot. |
| `--hide-labels` | Flag: hide the text labels on relative-winding points; keep the points and red lines. |
| `--winding-labels-only` | Flag: show only the relative winding number (`wind_a`) in right-plot labels, e.g. `1` instead of `pair_name: 1`. Works with or without CT. These are relative values within each group, not absolute scroll windings. `--hide-labels` takes precedence. |
| `--ct [<path>]` | Show one browsable CT slice in the right plot, with nearby constraints. Without `--ct`, the right plot projects constraints from all selected Z values onto XY. Pass `--ct` without a path to infer CT from the source pipeline configuration. |
| `--no-ct` | Disable all CT loading and path inference. Overrides `--ct` and ignores CT options. |
| `--ct-dataset <name>` | Array path inside the CT Zarr group, e.g. `0`; omit for a standalone array. With automatic CT inference, defaults to the source pipeline setting. |
| `--ct-scale <z> <y> <x>` | Original voxels per CT voxel, in **Z Y X** order. E.g. `4 4 4` for a CT downsampled by 4. Defaults to `1 1 1` for an explicit CT path, or the constraint report's `scale_zyx` for automatic CT inference. |
| `--ct-origin <z> <y> <x>` | Original coordinate of CT voxel `(0, 0, 0)`; default `0 0 0`. Aligns an **already cropped** CT with the constraints; does not crop the supplied CT. |
| `--slice <index>` | Initial **zero-based index in the supplied CT array**, not original Z. Original Z = `ct_origin_z + index * ct_scale_z`. Defaults to the first slice allowed by `--z-range` and `--right-z-range`; must lie within their intersection. |
| `--slice-thickness <thickness>` | Full Z thickness of the **constraint-point overlay**, in original voxels: show points within `slice_Z ± thickness/2`. Default: `ct_scale_z` (one CT slice spacing). Relative-winding groups require all points within this slab. The CT image remains a single slice; no averaging/projection. Does not affect the left plot. |
| `--ct-window <min> <max>` | CT **intensity** values displayed as black and white; values outside are clipped. Controls brightness/contrast, not spatial extent. Default: 0.5th–99.5th percentiles of finite, nonzero values in the initial slice; stays fixed while browsing. |
| `--ct-alpha <opacity>` | CT image opacity: `0` hides the CT image, `1` is fully opaque (default). Constraint visibility is controlled separately. |
| `-h` / `--help` | Flag: show CLI help and exit. |

#### Viewer controls

- Browse CT slices with the slider, arrow keys or mouse wheel over the right plot. Page Up and Page Down move ten slices.
- Zoom and pan in XY with the Matplotlib toolbar. The viewer reads the full CT slice.
- Use the checkboxes to toggle the CT image, same-winding points, relative-winding pairs and scroll axis.

## Sources

The `vesuvius_sheet_tools/` folder contains code from the following GitHub repository:

- [**IyanDopico/vesuvius-sheet-tools**](https://github.com/IyanDopico/vesuvius-sheet-tools/tree/cc1fb1429d62670f7dc00943932e90d0e6d31c8a) (Commit: `cc1fb14`)

The original, unmodified code can be found in [`vesuvius_sheet_tools/.original/`](vesuvius_sheet_tools/.original/).
