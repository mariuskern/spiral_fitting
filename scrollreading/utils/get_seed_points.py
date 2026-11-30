#!/usr/bin/env python3

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import islice, product
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import ndimage
import zarr

if __package__:
    from .progress import log, timed_stage
else:
    from progress import log, timed_stage


def summarize_label_chunk(chunk, starts, random_seed):
    """Uniform local candidates; memory/work depend on foreground, not label IDs."""
    flat_indices = np.flatnonzero(chunk)
    if flat_indices.size == 0:
        return np.empty(0, dtype=chunk.dtype), np.empty(0, dtype=np.intp), np.empty((0, 3), dtype=np.intp)

    foreground_labels = chunk.ravel()[flat_indices]
    # Stable ordering keeps voxel order within a label deterministic.
    order = np.argsort(foreground_labels, kind="stable")
    sorted_labels = foreground_labels[order]
    boundaries = np.concatenate(
        (
            [0],
            np.flatnonzero(sorted_labels[1:] != sorted_labels[:-1]) + 1,
            [sorted_labels.size],
        )
    )
    component_labels = sorted_labels[boundaries[:-1]]
    counts = np.diff(boundaries)
    rng = np.random.default_rng(random_seed)
    offsets = rng.integers(0, counts)
    selected = flat_indices[order[boundaries[:-1] + offsets]]
    coordinates = np.column_stack(np.unravel_index(selected, chunk.shape))
    coordinates += np.asarray(starts)
    return component_labels, counts, coordinates


class _Components:
    """Union by size with weighted seed sampling and path compression."""

    def __init__(self, rng):
        self.rng = rng
        self.parents = [0]
        self.sizes = [0]
        self.seeds = [None]

    def add(self, counts, coordinates):
        offset = len(self.parents) - 1
        self.parents.extend(range(offset + 1, offset + 1 + len(counts)))
        self.sizes.extend(map(int, counts))
        self.seeds.extend(tuple(map(int, point)) for point in coordinates)
        return offset

    def root(self, label):
        while self.parents[label] != label:
            self.parents[label] = self.parents[self.parents[label]]
            label = self.parents[label]
        return label

    def union(self, left, right):
        left, right = self.root(left), self.root(right)
        if left == right:
            return
        if self.sizes[left] < self.sizes[right]:
            left, right = right, left
        total = self.sizes[left] + self.sizes[right]
        if self.rng.random() < self.sizes[right] / total:
            self.seeds[left] = self.seeds[right]
        self.parents[right] = left
        self.sizes[left] = total
        self.seeds[right] = None

    def result(self):
        # First local occurrence defines a deterministic component order, even
        # when union-by-size chooses a later component as its internal root.
        roots = dict.fromkeys(self.root(i) for i in range(1, len(self.parents)))
        return {index: {"count": self.sizes[root], "seed": self.seeds[root]} for index, root in enumerate(roots, 1)}


def _label_block(job, volume, structure, threshold):
    index, slices, origin, random_seed = job
    block = np.asarray(volume[slices])
    mask = block != 0 if threshold is None else block > threshold
    labels, count = ndimage.label(mask, structure)
    del block, mask
    _, counts, coordinates = summarize_label_chunk(labels, origin, random_seed)
    assert len(counts) == count  # scipy labels are consecutive, starting at 1
    # Copies are essential: views would retain the entire 3D label block.
    faces = {}
    for axis in range(3):
        for side in (-1, 1):
            selection = [slice(None)] * 3
            selection[axis] = slice(0, 1) if side == -1 else slice(-1, None)
            faces[axis, side] = labels[tuple(selection)].copy()
    return index, faces, counts, coordinates


def _boundary(faces, direction):
    axis = next(i for i, value in enumerate(direction) if value)
    face = faces[axis, direction[axis]]
    selection = tuple(
        slice(0, 1) if value == -1 else slice(-1, None) if value == 1 else slice(None) for value in direction
    )
    return face[selection]


def _join_boundaries(current, previous, direction, voxel_offsets, components):
    faces, offset = current
    previous_faces, previous_offset = previous
    left = _boundary(faces, direction)
    right = _boundary(previous_faces, tuple(-value for value in direction))
    for shift in voxel_offsets:
        # Axes crossing a block boundary must move towards that neighbor.
        if any(value and shift[axis] != value for axis, value in enumerate(direction)):
            continue
        left_slice, right_slice = [], []
        for axis, value in enumerate(direction):
            step = shift[axis] if value == 0 else 0
            left_slice.append(slice(max(0, -step), left.shape[axis] - max(0, step)))
            right_slice.append(slice(max(0, step), right.shape[axis] - max(0, -step)))
        a, b = left[tuple(left_slice)], right[tuple(right_slice)]
        foreground = (a != 0) & (b != 0)
        if not np.any(foreground):
            continue
        pairs = np.unique(np.column_stack((a[foreground], b[foreground])), axis=0)
        for local_a, local_b in pairs:
            components.union(int(local_a) + offset, int(local_b) + previous_offset)


def find_connected_component_seeds(volume, rng, *, chunks=None, connectivity=1, threshold=None, workers=2):
    """Read each core block once; retain summaries and at most two slabs of faces.

    No global label volume or global Dask graph is constructed. Cross-block face,
    edge and corner connections have the same semantics as scipy.ndimage.label.
    Global merging handles only boundary contacts and local component summaries.
    """
    if workers < 1:
        raise ValueError("workers must be at least 1")
    if len(volume.shape) != 3 or any(size < 1 for size in volume.shape):
        raise ValueError("expected a nonempty 3D array")
    if connectivity not in (1, 2, 3):
        raise ValueError("connectivity must be 1, 2 or 3")
    chunks = tuple(chunks or getattr(volume, "chunks", None) or volume.shape)
    if len(chunks) != 3 or any(size < 1 for size in chunks):
        raise ValueError("chunks must contain three positive dimensions")
    grid = tuple((size + chunk - 1) // chunk for size, chunk in zip(volume.shape, chunks))
    total = int(np.prod(grid))
    structure = ndimage.generate_binary_structure(3, connectivity)
    voxel_offsets = [tuple(point - 1) for point in np.argwhere(structure) if np.any(point != 1)]
    neighbors = [
        direction
        for direction in product((-1, 0, 1), repeat=3)
        if (0, 0, 0) > direction and sum(value != 0 for value in direction) <= connectivity
    ]
    # Reserve an independent merge stream so worker timing cannot change seeds.
    components = _Components(np.random.default_rng(rng.integers(0, np.iinfo(np.int64).max)))

    def jobs():
        for index in np.ndindex(grid):
            origin = tuple(i * chunk for i, chunk in zip(index, chunks))
            slices = tuple(
                slice(start, min(start + chunk, size)) for start, chunk, size in zip(origin, chunks, volume.shape)
            )
            yield index, slices, origin, int(rng.integers(0, np.iinfo(np.int64).max))

    log(f"Streaming connected components: {total} blocks, {workers} workers, chunks={chunks}")
    previous_slab, current_slab, current_z = {}, {}, 0
    pending = iter(jobs())
    completed = 0
    started = perf_counter()
    with timed_stage("Python: streamed labeling + boundary merging"), ThreadPoolExecutor(max_workers=workers) as pool:
        # Executor.map on all jobs can eagerly queue/retain the whole volume.
        # Explicit batches cap in-flight labels/results at the worker count.
        while batch := list(islice(pending, workers)):
            results = pool.map(lambda job: _label_block(job, volume, structure, threshold), batch)
            for index, faces, counts, coordinates in results:
                if index[0] != current_z:
                    previous_slab, current_slab = current_slab, {}
                    current_z = index[0]
                offset = components.add(counts, coordinates)
                current = faces, offset
                for direction in neighbors:
                    neighbor = tuple(a + b for a, b in zip(index, direction))
                    slab = previous_slab if direction[0] else current_slab
                    if neighbor in slab:
                        _join_boundaries(current, slab[neighbor], direction, voxel_offsets, components)
                current_slab[index] = current
                completed += 1
                if completed % max(1, total // 100) == 0 or completed == total:
                    log(f"Processed blocks {completed}/{total}: {perf_counter() - started:.1f}s")
    with timed_stage("Python: collect component seeds"):
        return components.result()


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Find connected components in a large Zarr volume " "and choose one random seed point per component."
        )
    )

    parser.add_argument(
        "zarr_path",
        help="Path to the Zarr store",
    )

    parser.add_argument(
        "--array",
        default=None,
        help="Array path inside a Zarr group (omit for a direct array)",
    )

    parser.add_argument(
        "--output_path",
        default="out",
        help="Output path (default: out)",
    )

    parser.add_argument(
        "--output_filename",
        default="seeds.json",
        help="Output JSON file (default: seeds.json)",
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help=("Threshold for foreground. " "Only voxels > threshold are considered foreground."),
    )

    parser.add_argument(
        "--connectivity",
        type=int,
        choices=[1, 2, 3],
        default=1,
        help=("3D connectivity: " "1 = 6-neighbour, " "2 = 18-neighbour, " "3 = 26-neighbour. " "Default: 1"),
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )

    parser.add_argument(
        "--chunks",
        type=int,
        nargs=3,
        default=None,
        metavar=("Z", "Y", "X"),
        help=("Optional processing block size, e.g. " "--chunks 128 512 512"),
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=2,
        help="Worker threads for block labeling and seed sampling (default: 2)",
    )

    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.chunks is not None and any(size < 1 for size in args.chunks):
        parser.error("--chunks must contain positive dimensions")
    started = perf_counter()

    # ------------------------------------------------------------------
    # Load Zarr lazily
    # ------------------------------------------------------------------

    log("Python seed finder started; C++ pipeline has not started. Opening Zarr...")

    z = zarr.open(
        args.zarr_path,
        mode="r",
    )

    if args.array is not None:
        z = z[args.array]

    if not isinstance(z, zarr.Array) or z.ndim != 3 or any(size < 1 for size in z.shape):
        parser.error("input must be a nonempty 3D Zarr array; select a group member with --array")
    print(f"Zarr shape:  {z.shape}")
    print(f"Zarr chunks: {z.chunks}")
    print(f"Zarr dtype:  {z.dtype}")
    volume = z
    chunks = tuple(args.chunks or z.chunks)
    chunk_layout = tuple(
        (chunk,) * (size // chunk) + ((size % chunk,) if size % chunk else ())
        for size, chunk in zip(volume.shape, chunks)
    )

    print(f"Shape:  {volume.shape}")
    print(f"Dtype:  {volume.dtype}")
    print(f"Processing chunks: {chunks}")

    # ------------------------------------------------------------------
    # Create binary foreground mask
    # ------------------------------------------------------------------

    if args.threshold is None:
        print("Foreground: all non-zero voxels")
    else:
        print(f"Foreground: values > {args.threshold}")

    # ------------------------------------------------------------------
    # Connectivity
    # ------------------------------------------------------------------

    print(f"Connectivity: {args.connectivity}")

    # ------------------------------------------------------------------
    # Connected components
    # ------------------------------------------------------------------

    rng = np.random.default_rng(args.seed)
    seeds = find_connected_component_seeds(
        volume,
        rng,
        chunks=chunks,
        connectivity=args.connectivity,
        threshold=args.threshold,
        workers=args.workers,
    )
    num_components = len(seeds)
    log(f"Found {num_components} connected components.")

    if num_components == 0:
        print("No foreground components found.")

    # ------------------------------------------------------------------
    # Create output
    # ------------------------------------------------------------------

    components = []

    for label in sorted(seeds):

        component = seeds[label]

        components.append(
            {
                "component": int(label),
                "size": int(component["count"]),
                "seed": [
                    int(component["seed"][0]),
                    int(component["seed"][1]),
                    int(component["seed"][2]),
                ],
            }
        )

    output = {
        "zarr_path": str(args.zarr_path),
        "array": args.array,
        "shape": list(volume.shape),
        "chunks": [list(c) for c in chunk_layout],
        "connectivity": args.connectivity,
        "threshold": args.threshold,
        "random_seed": args.seed,
        "num_components": len(components),
        "seeds": components,
    }

    output_path = Path(args.output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    output_file = output_path / args.output_filename

    with output_file.open("w") as f:
        json.dump(output, f, indent=2)

    print()
    print(f"Found components: {len(components)}")
    print(f"Seeds written to: {output_path}")
    log(f"Python seed finder finished in {perf_counter() - started:.3f}s")


if __name__ == "__main__":
    main()
