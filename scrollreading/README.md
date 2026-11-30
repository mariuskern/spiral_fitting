# Scrollreading

Generate tifxyz patches from a surface prediction for [spiral fitting](../spiral_fitting/docs/create_spiral_dataset.md#7-assemble-the-dataset).
Run commands from `scrollreading/` in Linux/WSL.

## Getting started

### 1. Create the environment

```bash
pip install uv
uv venv
source .venv/bin/activate
uv pip install numpy scipy zarr python-dotenv
```

C++ requires `make`, a C++17 compiler with OpenMP, Blosc2 and libtiff development libraries.

### 2. Prepare the surface

Convert a binary 3D `uint8` surface to the C++ format:

```bash
python utils/prepare_surface.py "<source>" "<destination.zarr>"
```

| Argument | Purpose |
| --- | --- |
| `<source>` | Binary 3D `uint8` surface array or Zarr group. |
| `<destination.zarr>` | New output directory. |
| `--array` | Array path inside a group; omit for a standalone array. |
| `--workers` | Conversion threads (default: `2`). |
| `--preserve-values` | Preserve an already encoded surface; seed voxels must equal `255`. |
| `-h` / `--help` | Show help. |

The output uses 0/255 values, Zarr v2, C order, 192 x 192 x 192 chunks, Blosc compression and `/` chunk keys.

### 3. Configure and build

Set the prepared array path and its dimensions in `../.env`:

```dotenv
SCROLLREADING_SURFACE_ZARR=../data/surface_cpp.zarr
SCROLLREADING_VOL_SIZE_X=<size_x>
SCROLLREADING_VOL_SIZE_Y=<size_y>
SCROLLREADING_VOL_SIZE_Z=<size_z>
SCROLLREADING_OUTPUT_DIR=out
```

Relative environment paths use the directory containing `main.py`; exported variables override `.env`.
Defaults are in [`pipeline/parameters.json`](pipeline/parameters.json).

```bash
make -C pipeline simpaper10 bin2csv
g++ -std=c++17 -O2 pipeline/csv2tifxyz.cpp -o pipeline/csv2tifxyz -ltiff
```

Rebuild after configuration changes; use `make -B -C pipeline simpaper10 bin2csv` after changing exported variables.

### 4. Run the pipeline

```bash
python main.py --output-dir "<output_dir>" \
    --min-component-size 1000 \
    --seed-jobs 2 --cpp-threads 2
```

| Argument | Purpose |
| --- | --- |
| `--output-dir` | Fresh output directory (default: `SCROLLREADING_OUTPUT_DIR`, otherwise `out`). CLI paths use the working directory. |
| `--min-component-size` | Minimum component size in voxels (default: `1` disables filtering); independent of axis mode. |
| `--seed-workers` | Seed-finding threads (default: `2`). |
| `--seed-jobs` | Concurrent seed pipelines (default: `1`). More jobs use more RAM. |
| `--cpp-threads` | C++ threads per process (default: automatic, up to `4` with parallel jobs; inherit environment with one job). |
| `--auto-axes` / `--no-auto-axes` | Estimate axes per seed (default) / use configured fixed axes. |
| `--axis-radius` | Radius for automatic axes in voxels (default: `8`). |
| `-v` / `--verbose` | Show all Python/C++ logs. Default: progress per seed with size and ETA. |
| `--keep-failed` | Keep failed seed directories (default: remove them). |
| `-h` / `--help` | Show help. |

```text
<output_dir>/
├── seeds.json
├── seeds/
│   └── seed_<id>_<x>_<y>_<z>/    # Working files
└── patches/
    └── seed_<id>_<x>_<y>_<z>/    # Successful tifxyz export
        ├── meta.json
        ├── x.tif
        ├── y.tif
        └── z.tif
```

Failed seeds skip later steps. Parallel jobs report in completion order.
For fixed axes, set `SCROLLREADING_SEED_AXIS1_X/Y/Z` and `SCROLLREADING_SEED_AXIS2_X/Y/Z` before rebuilding.

## Manual pipeline

Use the environment, prepared surface and compiled programs from steps 1 to 3 above.
Run the following steps for each seed, using a separate output directory.

### 1. Find seeds

```bash
python utils/get_seed_points.py "<surface_cpp.zarr>" \
    --output_path "<output_dir>" \
    --output_filename seeds.json \
    --threshold 254
```

| Argument | Purpose |
| --- | --- |
| `<surface_cpp.zarr>` | Prepared surface array. |
| `--output_path` | Directory for the seed JSON (default: `out`). |
| `--output_filename` | JSON filename (default: `seeds.json`). |
| `--threshold` | Foreground is greater than this value; `254` selects the `255` voxels required by C++. |
| `--workers` | Seed-finding threads (default: `2`). |

Choose a seed from `seeds.json`; coordinates there use **Z Y X** order, while the commands below use **X Y Z**.
The JSON also contains each component's size. To check a seed's value:

```bash
python utils/get_value_of_seed_point.py "<surface_cpp.zarr>" <X> <Y> <Z>
```

### 2. Estimate axes

```bash
python utils/get_axis.py --surface "<surface_cpp.zarr>" \
    --seed <X> <Y> <Z> --radius 8
```

| Argument | Purpose |
| --- | --- |
| `--surface` | Prepared surface array. |
| `--seed` | Seed coordinates in X Y Z order. |
| `--radius` | Local neighborhood radius in voxels (default: `8`). |

Use the two printed axis vectors in the next command. Alternatively, copy the printed `SCROLLREADING_SEED_*` values into `../.env` and rebuild to use them as defaults.

### 3. Grow patches

```bash
./pipeline/simpaper10 g \
    --output-dir "<seed_output>" \
    --seed <X> <Y> <Z> \
    --axis1 <a1_x> <a1_y> <a1_z> \
    --axis2 <a2_x> <a2_y> <a2_z>
```

| Argument | Purpose |
| --- | --- |
| `--output-dir` | Working directory for this seed. |
| `--seed` | Seed coordinates in X Y Z order. |
| `--axis1` / `--axis2` | Local tangent vectors from step 2, in X Y Z order. |

Omitted options use compiled defaults. C++ does not read `.env` at runtime; CLI overrides apply only to that invocation.
Continue only if `patches/patch_0.bin` in the seed directory exists and is nonempty.

### 4. Check, align and flatten

Pass the same output directory to every command:

```bash
./pipeline/simpaper10 c --output-dir "<seed_output>"  # Check patches
./pipeline/simpaper10 l --output-dir "<seed_output>"  # Calculate patch-center coordinates
./pipeline/simpaper10 v --output-dir "<seed_output>"  # Generate visit order and initial 2D placement
./pipeline/simpaper10 h --output-dir "<seed_output>"  # Refine placement with a ball-and-spring model
printf 'next\nq\n' | ./pipeline/simpaper10 f 30 --output-dir "<seed_output>"
```

The final command runs one flattening iteration, then quits, producing `<seed_output>/patch_0.bin`.

### 5. Export tifxyz

```bash
./pipeline/bin2csv "<seed_output>/patch_0.bin" > "<seed_output>/patch_0.csv"
./pipeline/csv2tifxyz "<seed_output>/patch_0.csv" "<seed_output>/patch_0"
```

The tifxyz output is in `<seed_output>/patch_0/` and can be used for spiral fitting.

See the [pipeline reference](pipeline/readme.md) for manual C++ commands.


## Sources

This folder contains code from the following GitHub repository:

- [**WillStevens/scrollreading**](https://github.com/WillStevens/scrollreading/tree/62cbc21bdafbe0313fee11d781d729256a14262e) (Commit: 62cbc21)

The original, unmodified code can be found in `pipeline/original_code/`.
