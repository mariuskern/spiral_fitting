# Virtual Unwrapping of Herculaneum Scrolls

This project sets up a virtual unwrapping pipeline for the carbonized papyrus
scrolls from Herculaneum. It uses 3D CT scans to reconstruct the geometry of the
rolled sheet and map it onto a flat surface where traces of writing can be
examined.

The core method is **spiral fitting**. The fitter deforms a reference spiral
to match observations of the papyrus across the scan. A single model describes
the windings in the fitted region, including gaps between observed surface
fragments. Most of the code in this repository, including the spiral fitter,
comes from the Vesuvius Challenge's `ScrollPrize/villa` repository. This project
connects the fitter to tools that generate fitting inputs from CT scans.

## Pipeline

```mermaid
flowchart TD
    CT["CT volume (Zarr)"] --> SURFACE["Surface prediction"]
    SURFACE --> TRACKS["Tracks and graph patches"]
    SURFACE --> PATCHES["Scrollreading: tifxyz patches"]
    SURFACE --> WINDING["Winding: sheet instances, axis and constraints"]
    CT --> WINDING
    CT --> FIBERS["Lasagna: fiber direction samples"]
    TRACKS --> FIT["Spiral fitting"]
    PATCHES --> FIT
    WINDING --> FIT
    FIBERS -. optional .-> FIT
    FIT --> MESHES["Per-winding 3D meshes"]
    CT --> MODEL["Winding model: crossing predictions"]
    MESHES -. optional refinement .-> MODEL
    MODEL -. refit .-> FIT
    MESHES --> FLAT["Flattening and CT layer export"]
```

1. **Prepare the scan.** [Download a CT volume or crop](utils/README.md#download)
   in Zarr format. Keep the volume, predictions and annotations aligned in
   voxel resolution and origin.
2. **Predict surfaces.** [Surface prediction](surface_prediction/README.md)
   runs nnU-Net inference; select the surface channel and threshold it to a
   binary 3D volume for input generation.
3. **Generate tracks and patches.** [Extract tracks and graph patches](spiral_fitting/docs/create_spiral_dataset.md),
   or use [Scrollreading](scrollreading/README.md) to grow and flatten local
   patches from seeds and export them as tifxyz. Optional
   [Lasagna predictions](lasagna/README.md) add fiber direction samples.
4. **Create winding constraints.** [Winding](winding/README.md) separates
   sheet instances using the surface prediction and CT, then generates the
   scroll axis and same-/relative-winding constraints. Inspect these alongside
   any existing annotations before fitting.
5. **Fit and refine.** The [spiral fitter](spiral_fitting/README.md#getting-started)
   combines the inputs and exports per-winding meshes. Optionally use this
   initial fit and the CT with [Winding Models](winding_models/README.md) to
   predict crossings, then feed them back into the fitter for refinement.
6. **Flatten and render.** [Flatten fitted meshes and export CT layers](spiral_fitting/docs/vc3d.md#export-segments-for-2d-ink-detection)
   for ink detection. Existing 3D ink predictions can also be
   [projected onto the fitted surfaces](spiral_fitting/README.md#getting-started-with-render_inkpy).

## Project structure

| Directory | Role and entry point |
| --- | --- |
| [`utils/`](utils/README.md) | Download CT volumes and fitting datasets; inspect, threshold and convert Zarr/TIFF data. |
| [`surface_prediction/`](surface_prediction/README.md) | `main.py`: tiled nnU-Net inference on Zarr volumes, producing surface probabilities or masks. |
| [`scrollreading/`](scrollreading/README.md) | `main.py`: grow surface patches from seeds, flatten them and export tifxyz for fitting. |
| [`lasagna/`](lasagna/README.md) | `main.py`: predict fiber presence and direction; `viewer.py`: inspect the results. |
| [`winding/`](winding/README.md) | `sheet_pipeline.py`: separate sheet instances; `sheet_constraints.py`: generate the scroll axis and winding constraints. |
| [`spiral_fitting/`](spiral_fitting/README.md) | Generate tracks and graph patches; `fit_spiral.py`: fit the spiral and export meshes. Includes VC3D and rendering guides. |
| [`winding_models/`](winding_models/README.md) | `infer_winding_volume`: predict crossings from CT and an existing fit for neural winding losses. |
| [`surface_detection/`](surface_detection/README.md) | Kaggle-based surface segmentation workflow for TIFF stacks. |

The component guides document code sources and setup. Root-level
`data/`, `checkpoints/`, and `out/` are ignored by Git and can hold local
volumes, downloaded model weights, and run artifacts.

## Getting started

Follow the [spiral fitting getting-started guide](spiral_fitting/README.md#getting-started)
to set up the environment, prepare a dataset and run the fitter.
To generate inputs from your own CT volume, follow the
[spiral dataset guide](spiral_fitting/docs/create_spiral_dataset.md), covering
surface predictions, tracks, patches, fiber directions and winding constraints.

## Project status

This project is a work in progress.

## Limitations

- This project brings together several methods for generating inputs for spiral fitting.
- The quality of the inputs produced by each method and the relative importance of those inputs for spiral fitting remain to be assessed.
- The applicability of the workflow to entire scrolls remains to be established.

## Future work

- Evaluate every method based on the quality of the inputs it generates.
- Determine how much each input contributes to spiral fitting performance.
- Scale the workflow to process entire scrolls and assess its performance at that scale.

## Sources

This project uses code from multiple sources. The component READMEs list the specific versions/commits and the locations of original code copies.


### Useful links

- [**Vesuvius Challenge**](https://scrollprize.org/) - project overview and background on the Herculaneum scrolls.
- [**Spiral fitting tutorial**](https://scrollprize.org/tutorial_spiral) - introduction to the fitting workflow.
- [**Virtual unwrapping with VC3D**](https://scrollprize.org/tutorial_VC3D) - guide to the VC3D workflow.
- [**VC3D segmentation tutorial (archived)**](https://scrollprize.org/segmentation) - earlier segmentation instructions.
