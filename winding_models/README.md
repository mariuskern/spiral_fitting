# Winding Models

Predict winding crossings from a CT Zarr volume using a fitted spiral and a
pretrained winding model. The workflow below writes compact crossing data for
the spiral fitter's neural winding losses.

## Getting started

Run commands from `winding_models/` in Linux or WSL. From the repository root:

```bash
cd winding_models
```

Relative paths use this working directory. Replace `<...>` with your paths
and values. `<dataset>` is the fitting dataset directory; `<fit_run>` is the
directory containing the fitted checkpoint and exported meshes.
Flags take no value.

### 1. Create the environment

Install the system dependencies for the bundled volume reader:

```bash
sudo apt update
sudo apt install -y \
    build-essential git curl pkg-config cmake ninja-build \
    libboost-dev libconcurrentqueue-dev nlohmann-json3-dev \
    libcurl4-openssl-dev zlib1g-dev libsqlite3-dev \
    libblosc-dev libblosc2-dev libzstd-dev liblz4-dev \
    libtiff-dev libpng-dev libjpeg-dev
```

Create and activate the Python environment:

```bash
pip install uv

uv python install 3.14
uv venv --python 3.14 .venv
source .venv/bin/activate
```

Install PyTorch with CUDA support and the remaining dependencies:

```bash
uv pip install "torch==2.12.1" --index-url https://download.pytorch.org/whl/cu130
uv pip install scipy tqdm

CMAKE_BUILD_PARALLEL_LEVEL=2 uv pip install ./villa_818ca45/vc_reader \
    --config-settings=cmake.define.VC_READER_ENABLE_CUDA=OFF

uv pip install -e ./villa_818ca45/vesuvius
```

The reader is built without its optional CUDA backend; model inference still
runs on the GPU through PyTorch. Reactivate the environment with
`source .venv/bin/activate` in a new shell.

### 2. Prepare the inputs

| Input | Path | Purpose |
| --- | --- | --- |
| Fitted checkpoint | `<fit_run>/checkpoint_fitted.ckpt` | Spiral geometry and winding range. |
| Fitted meshes | `<fit_run>/meshes/fitted/` | Exported `wNNN_spliced` meshes used to seed rays on the fitted sheets. |
| CT volume | `<ct_volume.zarr>` | Reference volume, either a multiscale group or a standalone array. |
| Scroll axis | `<dataset>/umbilicus.json` | Umbilicus used by the fit. |
| Model checkpoint | `<model_checkpoint>` | Pretrained winding-model checkpoint (`.pth`), separate from the fitted checkpoint. |

The fitted checkpoint, meshes and scroll axis must use the reference volume's
scale-0 voxel coordinates and crop origin. `--volume-scale` selects the input
pyramid level; it does not shift coordinates for a different crop. When using
a multiscale group, select the level that matches the model's expected input
resolution. For a standalone array, pass its path with `--volume-scale 0`.
Zarr v2 and v3 arrays are supported.

See the [spiral fitting guide](../spiral_fitting/README.md#getting-started)
for creating the fitted checkpoint and meshes. Have the pretrained model
checkpoint available locally before continuing, and use the same
`<model_checkpoint>` path in steps 3 and 4.

### 3. Check the installation and model

Check that PyTorch can access the GPU and load the model:

```bash
nvidia-smi

python - <<'PY'
import torch
import vc_reader._reader
import vc_reader._catalog
from vesuvius.neural_tracing.winding_models.winding_model import WindingModel

print("PyTorch:", torch.__version__)
print("CUDA:", torch.version.cuda)
print("Visible GPUs:", torch.cuda.device_count())
assert torch.cuda.is_available(), "PyTorch cannot access CUDA"
assert torch.cuda.device_count() >= 1, "No GPU available for --gpus 0"

checkpoint = torch.load(
    "<model_checkpoint>",
    map_location="cpu",
    weights_only=False,
)
cfg = checkpoint["config"]
assert not (cfg.get("model") or {}).get("use_crossing_head", True), \
    "--spiral-supervision-only requires a model without a crossing head"
model = WindingModel(cfg.get("model"))
model.load_state_dict(checkpoint["model"])
print("Imports and model checkpoint are OK")
PY
```

### 4. Run the inference

This example uses one GPU and batch size `1` to reduce GPU memory usage.
Set `<volume_scale>` to the selected pyramid level and `<z_min>` / `<z_max>`
to the region to seed, in scale-0 voxels. Omit `--z-range` to use the fitted
Z range:

```bash
python -m vesuvius.neural_tracing.winding_models.infer_winding_volume \
    "<fit_run>/checkpoint_fitted.ckpt" \
    "<dataset>/winding_inference" \
    --model-ckpt "<model_checkpoint>" \
    --reference-zarr "<ct_volume.zarr>" \
    --volume-scale "<volume_scale>" \
    --umbilicus "<dataset>/umbilicus.json" \
    --meshes-dir "<fit_run>/meshes/fitted/" \
    --z-range "<z_min>" "<z_max>" \
    --winding-step 3 \
    --seed-spacing 60 \
    --gpus 0 \
    --batch-size 1 \
    --spiral-supervision-only
```

| Argument | Purpose |
| --- | --- |
| `<fit_checkpoint>` | **Required.** Fitted Spiral checkpoint (`.ckpt`). |
| `<output>` | **Required.** Output directory; must not exist before starting a new run. |
| `--model-ckpt` | **Required.** Pretrained winding-model checkpoint (`.pth`). |
| `--reference-zarr` | **Required.** CT multiscale group or standalone array; scale-0 shape defines the output coordinate space. |
| `--volume-scale` | Input pyramid level (default: `0`). |
| `--umbilicus` | Scroll axis JSON; otherwise searched near the fit checkpoint or under `SPIRAL_DATASET`. |
| `--meshes-dir` | Exported winding meshes; otherwise selects the newest directory under `<fit_run>/meshes`. |
| `--seed-source` | `meshes` (default) uses spliced meshes; `spiral` uses the raw fitted spiral. |
| `--z-range <min> <max>` | Z range to seed in, in scale-0 voxels (default: the fitted Z range). |
| `--winding-range <first> <last>` | Restrict the seeded windings (default: the checkpoint's winding range). |
| `--winding-step` | Seed every Nth winding (default: `8`; example: `3`). |
| `--seed-spacing` | Seed spacing along each winding and along Z, in voxels (default: `96`; example: `60`). |
| `--gpus` | Comma-separated GPU indices, e.g. `0` or `0,1` (default: all visible GPUs). |
| `--batch-size` | Slabs per forward pass on each GPU (default: `8`; example: `1`). |
| `--spiral-supervision-only` | Flag: export compact centre-ray crossings directly for spiral fitting; requires a model without a crossing head. |
| `--max-slabs` | Limit the slab count for a short test; use a separate output path to keep the full result separate. |
| `-h` / `--help` | Flag: show all CLI options. |

The output contains `manifest.json` and NumPy arrays with the decoded crossings.
With `--spiral-supervision-only`, no dense winding volume or native phase cache
is written. An interrupted run keeps completed parts in `<output>.partial`;
rerun with the same model, geometry and seed settings to resume. The batch size
can change when resuming.

### 5. Use the crossings in spiral fitting

The example writes to the fitter's conventional
`<dataset>/winding_inference` directory. Set `dense_spacing_mode` to
`winding_model` in the existing `FIT_SPIRAL_CONFIG_OVERRIDES` object in
`../.env`, then run the fitter with that dataset. A different output location
can be registered as `paths.winding_inference` in `spiral-scroll.json`.

See [neural winding-inference losses](../spiral_fitting/villa_8aa507c/README.md#neural-winding-inference-losses)
for fitting settings and how the crossing data is used.

## Memory and performance

Start with `--batch-size 1` on a GPU with less memory. Increase it to `2` or `4`
if memory permits and compare throughput. This changes how many slabs run at
once while preserving the selected seed coverage.

| Argument | Purpose |
| --- | --- |
| `--extract-threads` | Extraction threads per GPU worker (default: `8`). Use `2` to reduce buffered slabs and host RAM use. |
| `--volume-cache-bytes` | Host-memory chunk cache per GPU worker (default: the model checkpoint's setting). `268435456` sets 256 MiB. |
| `--decode-workers` | Decode threads per GPU worker (default: `3`); primarily relevant to the full reconstruction mode. |
| `--compile` | Flag: compile the model in each GPU worker; adds startup work. Disabled unless supplied. |

For a machine with limited host RAM, also add:

```bash
--extract-threads 2 \
```

Increasing `--seed-spacing` or `--winding-step` reduces the total number of
slabs and runtime, but also reduces coverage or overlap. It does not reduce
the model's memory requirement for an individual slab.

Slab dimensions are loaded from the model checkpoint and have no CLI override.
The current inference code uses CUDA with `bfloat16` autocast; it has no CPU
or precision-selection option.


## Sources

The `villa_818ca45/` folder contains winding-model inference and volume-reader code from the following GitHub repository:

- [**ScrollPrize/villa**](https://github.com/ScrollPrize/villa/tree/818ca45) (Commit: `818ca45`).

The original, unmodified code can be found in [`villa_818ca45/.original_code/`](villa_818ca45/.original_code/)
