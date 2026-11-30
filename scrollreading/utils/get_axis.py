#!/usr/bin/env python3

import argparse
import numpy as np
import zarr
from scipy import ndimage

MIN_AXIS_POINTS = 10


def normalize(v):
    """Normalize a vector."""
    n = np.linalg.norm(v)
    if n < 1e-8:
        raise ValueError("Cannot normalize zero vector.")
    return v / n


def load_surface(path, *, verbose=True):
    """Open the surface lazily; axis estimation reads only a seed-local cube."""
    z = zarr.open(path, mode="r")
    if not isinstance(z, zarr.Array) or z.ndim != 3:
        raise ValueError("Surface must be a direct 3D Zarr array.")
    if verbose:
        print(f"Surface shape: {z.shape}")
        print(f"Surface dtype: {z.dtype}")
    return z


def extract_local_surface(surface, seed_zyx, radius, *, foreground_value=None):
    """
    Extract surface voxels in a cubic region around the seed.

    Input/output coordinates:
        volume: Z,Y,X
        returned points: X,Y,Z
    """

    z, y, x = seed_zyx

    z0 = max(0, int(np.floor(z - radius)))
    z1 = min(surface.shape[0], int(np.ceil(z + radius + 1)))

    y0 = max(0, int(np.floor(y - radius)))
    y1 = min(surface.shape[1], int(np.ceil(y + radius + 1)))

    x0 = max(0, int(np.floor(x - radius)))
    x1 = min(surface.shape[2], int(np.ceil(x + radius + 1)))

    local = np.asarray(surface[z0:z1, y0:y1, x0:x1])
    local = local != 0 if foreground_value is None else local == foreground_value
    seed_index = tuple(np.rint(seed_zyx).astype(int) - (z0, y0, x0))
    if any(index < 0 or index >= size for index, size in zip(seed_index, local.shape)):
        raise ValueError("Seed is outside the surface volume.")
    labels, _ = ndimage.label(local)
    component = int(labels[seed_index])
    if component == 0:
        raise ValueError("Seed is not a foreground surface voxel.")
    # Neighboring sheets in the cube must not distort the seed's tangent plane.
    local = labels == component

    points = np.argwhere(local)

    points[:, 0] += z0
    points[:, 1] += y0
    points[:, 2] += x0

    # Z,Y,X -> X,Y,Z
    points_xyz = points[:, [2, 1, 0]].astype(np.float64)

    return points_xyz


def find_local_tangent_plane(points, seed):
    """
    Estimate the local tangent plane using PCA.
    """

    if len(points) < MIN_AXIS_POINTS:
        raise ValueError("Too few connected surface points around the seed to estimate axes.")
    centered = points - points.mean(axis=0)

    covariance = centered.T @ centered / len(centered)

    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    if eigenvalues[1] <= max(1e-8, eigenvalues[2] * 1e-6):
        raise ValueError("Local surface points do not span a tangent plane.")
    if eigenvalues[0] > 0.5 * eigenvalues[1]:
        raise ValueError("Local surface has no clearly defined tangent plane; try a smaller axis radius.")

    # Eigenvector belonging to smallest eigenvalue = surface normal
    normal = eigenvectors[:, 0]

    # Two largest eigenvectors = tangent directions
    axis_a = eigenvectors[:, 2]
    axis_b = eigenvectors[:, 1]

    normal = normalize(normal)
    axis_a = normalize(axis_a)
    axis_b = normalize(axis_b)

    return normal, axis_a, axis_b


def find_axes(points, seed, normal):
    """Construct an orthonormal frame with linear work in the point count."""
    normal = normalize(normal)
    if normal[np.argmax(np.abs(normal))] < 0:
        normal = -normal
    vectors = points - points.mean(axis=0)
    vectors -= np.outer(vectors @ normal, normal)
    _, eigenvectors = np.linalg.eigh(vectors.T @ vectors)
    axis1 = normalize(eigenvectors[:, -1])
    if axis1[np.argmax(np.abs(axis1))] < 0:
        axis1 = -axis1
    axis2 = normalize(np.cross(normal, axis1))
    return axis1, axis2, abs(float(np.dot(axis1, axis2)))


def estimate_seed_axes(surface, seed_xyz, *, radius=8.0, foreground_value=255):
    """Estimate XYZ tangent axes from the seed's local 6-connected component."""
    seed = np.asarray(seed_xyz, dtype=np.float64)
    if seed.shape != (3,) or not np.all(np.isfinite(seed)):
        raise ValueError("Seed must contain three finite XYZ coordinates.")
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Axis radius must be finite and positive.")
    if any(value < 0 or value >= size for value, size in zip(seed[::-1], surface.shape)):
        raise ValueError("Seed is outside the surface volume.")
    points = extract_local_surface(surface, seed[::-1], radius, foreground_value=foreground_value)
    normal, _, _ = find_local_tangent_plane(points, seed)
    axis1, axis2, _ = find_axes(points, seed, normal)
    normal = np.cross(axis1, axis2)
    return {
        "seed_xyz": seed.tolist(),
        "radius": float(radius),
        "num_points": len(points),
        "normal": normal.tolist(),
        "axis1": axis1.tolist(),
        "axis2": axis2.tolist(),
    }


def main():

    parser = argparse.ArgumentParser(description="Determine Pipeline9-style seed axes from a binary surface Zarr.")

    parser.add_argument(
        "--surface",
        required=True,
        help="Binary surface Zarr volume (Z,Y,X).",
    )

    parser.add_argument(
        "--seed",
        nargs=3,
        type=float,
        required=True,
        metavar=("X", "Y", "Z"),
        help="Seed coordinate in X Y Z order.",
    )

    parser.add_argument(
        "--radius",
        type=float,
        default=8.0,
        help="Radius of local surface region in voxels.",
    )

    args = parser.parse_args()
    if not np.isfinite(args.radius) or args.radius <= 0:
        parser.error("--radius must be finite and positive")

    seed = np.asarray(args.seed, dtype=np.float64)

    print()
    print("Loading surface...")
    surface = load_surface(args.surface)

    # Surface uses Z,Y,X
    seed_zyx = seed[[2, 1, 0]]

    print()
    print("Seed:")
    print(f"  X = {seed[0]}")
    print(f"  Y = {seed[1]}")
    print(f"  Z = {seed[2]}")

    print()
    print(f"Extracting local surface (radius={args.radius})...")

    points = extract_local_surface(
        surface,
        seed_zyx,
        args.radius,
    )

    print(f"Local surface points: {len(points):,}")

    if len(points) < MIN_AXIS_POINTS:
        raise RuntimeError("Too few surface points around the seed.")

    print()
    print("Estimating local tangent plane...")

    normal, tangent_a, tangent_b = find_local_tangent_plane(
        points,
        seed,
    )

    print("Surface normal:")
    print(" ", normal)

    print()
    print("Finding two local axes...")

    axis1, axis2, dot = find_axes(
        points,
        seed,
        normal,
    )

    print()
    print("=" * 60)
    print("Pipeline9 seed")
    print("=" * 60)

    print()
    print("Seed:")
    print(f"SCROLLREADING_SEED_X={seed[0]:.9f}")
    print(f"SCROLLREADING_SEED_Y={seed[1]:.9f}")
    print(f"SCROLLREADING_SEED_Z={seed[2]:.9f}")

    print()
    print("Axis 1:")
    print(f"SCROLLREADING_SEED_AXIS1_X={axis1[0]:.9f}")
    print(f"SCROLLREADING_SEED_AXIS1_Y={axis1[1]:.9f}")
    print(f"SCROLLREADING_SEED_AXIS1_Z={axis1[2]:.9f}")

    print()
    print("Axis 2:")
    print(f"SCROLLREADING_SEED_AXIS2_X={axis2[0]:.9f}")
    print(f"SCROLLREADING_SEED_AXIS2_Y={axis2[1]:.9f}")
    print(f"SCROLLREADING_SEED_AXIS2_Z={axis2[2]:.9f}")

    print()
    print("Axis dot product:")
    print(f"  {np.dot(axis1, axis2):.9f}")

    print()
    print("Surface normal:")
    print(f"  {normal[0]:.9f} " f"{normal[1]:.9f} " f"{normal[2]:.9f}")

    print()
    print("=" * 60)


if __name__ == "__main__":
    main()
