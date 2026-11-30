#!/usr/bin/env python3
"""Prepare a uint8 surface for C++: binary 0/255 values and compatible storage."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

import numpy as np
from numcodecs import Blosc
import zarr

if __package__:
    from .progress import log, timed_stage
else:
    from progress import log, timed_stage


SURFACE_CHUNKS = (192, 192, 192)


def validate_surface_zarr(path):
    path = Path(path)
    metadata_path = path / ".zarray"
    if not metadata_path.is_file():
        version = "Zarr v3" if (path / "zarr.json").is_file() else "a group or missing array metadata"
        raise ValueError(
            f"C++ surface input is {version}: {path}. "
            "Convert with utils/prepare_surface.py to Zarr v2, uint8, "
            "192x192x192 chunks, C order, Blosc compression and '/' chunk keys; "
            "then update SCROLLREADING_SURFACE_ZARR and rebuild the C++ pipeline."
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    attrs_path = path / ".zattrs"
    if (
        attrs_path.is_file()
        and json.loads(attrs_path.read_text(encoding="utf-8")).get("scrollreading_preparation_complete") is False
    ):
        raise ValueError(f"Surface conversion is incomplete: {path}. Use a fully converted array.")
    errors = []
    requirements = {
        "zarr_format": 2,
        "dtype": "|u1",
        "chunks": list(SURFACE_CHUNKS),
        "order": "C",
        "dimension_separator": "/",
        "fill_value": 0,
    }
    for key, expected in requirements.items():
        actual = metadata.get(key, "." if key == "dimension_separator" else None)
        if actual != expected:
            errors.append(f"{key}={actual!r} (expected {expected!r})")
    if (metadata.get("compressor") or {}).get("id") != "blosc":
        errors.append("compressor must be Blosc")
    if metadata.get("filters"):
        errors.append("additional filters are unsupported")
    shape = metadata.get("shape", [])
    if len(shape) != 3 or any(not isinstance(size, int) or size < 1 for size in shape):
        errors.append("shape must contain three positive dimensions")
    if errors:
        raise ValueError(
            "Incompatible C++ surface Zarr: "
            + "; ".join(errors)
            + ". Convert with utils/prepare_surface.py, update SCROLLREADING_SURFACE_ZARR "
            "and rebuild the C++ pipeline."
        )
    return tuple(shape)


def prepare_surface(source, destination, *, array=None, workers=2, preserve_values=False):
    if workers < 1:
        raise ValueError("workers must be at least 1")
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError("source and destination must be separate, non-overlapping directories")
    if destination.exists():
        raise FileExistsError(f"Output already exists: {destination}; choose a new directory")
    volume = zarr.open(str(source), mode="r")
    if array is not None:
        volume = volume[array]
    if not isinstance(volume, zarr.Array) or volume.ndim != 3 or any(size < 1 for size in volume.shape):
        raise ValueError("source must be a nonempty 3D array; use --array for group inputs")
    if volume.dtype != np.dtype("uint8"):
        raise ValueError(f"expected uint8 surface data, got {volume.dtype}; threshold predictions first")
    log(f"Preparing C++ surface: shape={volume.shape}, source chunks={volume.chunks}")
    log(
        "Values: preserving uint8 intensities"
        if preserve_values
        else "Values: background 0, every nonzero surface voxel becomes 255"
    )
    output = zarr.open_array(
        str(destination),
        mode="w-",
        zarr_format=2,
        shape=volume.shape,
        chunks=SURFACE_CHUNKS,
        dtype="uint8",
        order="C",
        fill_value=0,
        dimension_separator="/",
        filters=None,
        compressor=Blosc(cname="zstd", clevel=1, shuffle=Blosc.SHUFFLE),
        # The C++ reader reports missing files even for valid implicit zero chunks.
        config={"write_empty_chunks": True},
    )
    output.attrs.update(dict(volume.attrs))
    output.attrs["scrollreading_preparation_complete"] = False
    output.attrs["scrollreading_surface_encoding"] = "preserved_uint8" if preserve_values else "binary_0_255"
    grid = tuple((size + chunk - 1) // chunk for size, chunk in zip(volume.shape, SURFACE_CHUNKS))
    total = int(np.prod(grid))

    def copy(index):
        selection = tuple(
            slice(i * chunk, min((i + 1) * chunk, size)) for i, chunk, size in zip(index, SURFACE_CHUNKS, volume.shape)
        )
        block = volume[selection]
        if not preserve_values:
            block = (block != 0).astype(np.uint8)
            block *= 255
        output[selection] = block

    indices = iter(np.ndindex(grid))
    completed = 0
    with timed_stage("Prepare C++ surface"), ThreadPoolExecutor(max_workers=workers) as pool:
        while batch := list(islice(indices, workers)):
            for _ in pool.map(copy, batch):
                completed += 1
                if completed % max(1, total // 20) == 0 or completed == total:
                    log(f"Copied chunks {completed}/{total}")
    output.attrs["scrollreading_preparation_complete"] = True
    validate_surface_zarr(destination)
    log(
        f"Prepared {destination}; shape ZYX={output.shape}. "
        "Set SCROLLREADING_SURFACE_ZARR to this directory and rebuild the C++ pipeline."
    )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "source",
        type=Path,
    )

    parser.add_argument(
        "destination",
        type=Path,
        help="New output directory; existing directories are refused",
    )

    parser.add_argument(
        "--array",
        help="Array path inside an input Zarr group",
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--preserve-values",
        action="store_true",
        help="Preserve intensities for an already encoded surface/distance field; "
        "C++ seed points must still have value 255. Default: nonzero -> 255.",
    )

    args = parser.parse_args()

    try:
        prepare_surface(
            args.source,
            args.destination,
            array=args.array,
            workers=args.workers,
            preserve_values=args.preserve_values,
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
