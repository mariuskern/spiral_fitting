"""Compare Graph and Scrollreading tifxyz patches in 3D or on CT slices."""

import argparse
from pathlib import Path
import sys
import warnings


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", type=Path, nargs="+", default=[], metavar="PATH",
                        help="Graph patch directories or roots searched recursively")
    parser.add_argument("--scrollreading", type=Path, nargs="+", default=[], metavar="PATH",
                        help="Scrollreading tifxyz exports or roots searched recursively")
    parser.add_argument("--match", default="*", help="Glob matched against each patch's relative path")
    parser.add_argument("--limit", type=int, help="Maximum number of matching patches per source")
    parser.add_argument("--ct", type=Path, help="Local CT Zarr group or array in ZYX order")
    parser.add_argument("--left-ct", action="store_true",
                        help="Also show the active CT slice in the left 3D view")
    parser.add_argument("--ct-dataset", default="0", help="Array inside the CT group (default: 0)")
    parser.add_argument("--ct-origin", type=float, nargs=3, default=(0, 0, 0), metavar=("X", "Y", "Z"),
                        help="Crop origin in voxels of the selected CT level")
    parser.add_argument("--ct-scale", type=float, default=1,
                        help="CT voxels per patch coordinate unit (e.g. 0.5 for 2x downsampling)")
    parser.add_argument("--axis", choices="xyz", default="z", help="Slice or projection normal (default: z)")
    parser.add_argument("--slice", type=int, help="Initial CT slice index in local array coordinates")
    parser.add_argument("--margin", type=int, default=32, help="CT padding around patches in voxels")
    parser.add_argument("--out", type=Path, help="Save the view as PNG, PDF, etc.")
    args = parser.parse_args(argv)
    if not (args.graph or args.scrollreading):
        parser.error("provide --graph and/or --scrollreading")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.margin < 0:
        parser.error("--margin must be nonnegative")
    if args.slice is not None and args.ct is None:
        parser.error("--slice requires --ct")
    if args.left_ct and args.ct is None:
        parser.error("--left-ct requires --ct")
    return args


def find_patches(roots, pattern):
    from fnmatch import fnmatchcase

    found = {}
    for root in roots:
        if not root.is_dir():
            raise ValueError(f"Patch directory does not exist: {root}")
        direct = (root / "x.tif").is_file()
        files = [root / "x.tif"] if direct else sorted(root.rglob("x.tif"))
        for file in files:
            path = file.parent
            name = root.name if direct else path.relative_to(root).as_posix()
            if fnmatchcase(name, pattern) and all((path / f"{axis}.tif").is_file() for axis in "yz"):
                found.setdefault(path.resolve(), name)
    return found


def load_patches(args, grid_triangles):
    import numpy as np
    import tifffile

    patches = []
    for source, roots, color in (("Graph", args.graph, "#29b6f6"),
                                 ("Scrollreading", args.scrollreading, "#ff9800")):
        found = find_patches(roots, args.match)
        if roots and not found:
            warnings.warn(f"No {source} tifxyz patches match {args.match!r}")
        count = 0
        for path, name in found.items():
            grid = np.stack([tifffile.imread(path / f"{axis}.tif") for axis in "xyz"], axis=-1)
            if grid.ndim == 3 and min(grid.shape[:2]) >= 2:
                triangles = grid_triangles(grid)
            else:
                triangles = []
            if not len(triangles):
                print(f"Skipping patch without valid mesh quads: {path}", flush=True)
                continue
            patches.append((source, color, triangles))
            print(f"{source}: {name}", flush=True)
            count += 1
            if count == args.limit:
                break
    if not patches:
        raise ValueError("No matching tifxyz patches with valid mesh quads")
    return patches


def show_meshes(ax, patches):
    import numpy as np
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    lower = np.min([mesh.min(axis=(0, 1)) for _, _, mesh in patches], axis=0)
    upper = np.max([mesh.max(axis=(0, 1)) for _, _, mesh in patches], axis=0)
    for _, color, mesh in patches:
        ax.add_collection3d(Poly3DCollection(mesh, facecolor=color, alpha=0.65))
    for axis, lo, hi in zip("xyz", lower, upper):
        if lo == hi:
            lo, hi = lo - 0.5, hi + 0.5
        getattr(ax, f"set_{axis}lim")(lo, hi)
        getattr(ax, f"set_{axis}label")(f"{axis.upper()} [patch voxels]")
    ax.set_box_aspect(np.maximum(upper - lower, 1))


def show_projection(ax, patches, axis):
    from matplotlib.collections import PolyCollection

    horizontal, vertical = [i for i in range(3) if "xyz"[i] != axis]
    for _, color, mesh in patches:
        ax.add_collection(PolyCollection(mesh[..., [horizontal, vertical]],
                                         facecolors=[color], alpha=0.65))
    ax.autoscale_view()
    ax.set_aspect("equal", adjustable="box")
    labels = "XYZ"[horizontal] + "XYZ"[vertical]
    ax.set(title=f"{labels} projection", xlabel=f"{labels[0]} [patch voxels]",
           ylabel=f"{labels[1]} [patch voxels]")


def show_ct(fig, ax, patches, args, intersect_triangles, slider_slot=None, spatial=None):
    import numpy as np
    import zarr
    from matplotlib.collections import LineCollection, PolyCollection
    from matplotlib.widgets import Slider

    ct = zarr.open(str(args.ct), mode="r")
    if not isinstance(ct, zarr.Array):
        ct = ct[args.ct_dataset]
    if not isinstance(ct, zarr.Array) or ct.ndim != 3 or not all(ct.shape):
        raise ValueError("CT must be a nonempty Zarr array in ZYX order")
    shape = np.array(ct.shape[::-1])
    normal = "xyz".index(args.axis)
    horizontal, vertical = [i for i in range(3) if i != normal]
    order = [horizontal, vertical, normal]
    patches = [(source, color, (mesh * args.ct_scale - args.ct_origin)[..., order])
               for source, color, mesh in patches]
    lower = np.min([mesh.min(axis=(0, 1)) for _, _, mesh in patches], axis=0)
    upper = np.max([mesh.max(axis=(0, 1)) for _, _, mesh in patches], axis=0)
    limits = shape[order]
    if np.any(upper < -0.5) or np.any(lower > limits - 0.5):
        raise ValueError("Patch bounds do not overlap the CT. Check --ct-origin and --ct-scale.")

    start = np.clip(np.floor(lower) - args.margin, 0, limits - 1).astype(int)
    stop = np.clip(np.ceil(upper) + args.margin + 1, 1, limits).astype(int)
    index = int(np.clip(round((lower[2] + upper[2]) / 2), 0, limits[2] - 1))
    if args.slice is not None:
        index = args.slice
        if not 0 <= index < limits[2]:
            raise ValueError(f"--slice must be between 0 and {limits[2] - 1}")
        start[2], stop[2] = min(start[2], index), max(stop[2], index + 1)

    def read_slice(position):
        selection = [slice(start[0], stop[0]), slice(start[1], stop[1]), int(position)]
        return np.asarray(ct[tuple(selection[order.index(i)] for i in (2, 1, 0))])

    data = read_slice(index)
    extent = (start[0] - 0.5, stop[0] - 0.5, stop[1] - 0.5, start[1] - 0.5)
    image = ax.imshow(data, extent=extent, cmap="gray", interpolation="nearest")
    ax.set(xlabel=f'{"XYZ"[horizontal]} [CT voxels]', ylabel=f'{"XYZ"[vertical]} [CT voxels]')
    lines, faces = [], []
    for _, color, _ in patches:
        lines.append(LineCollection([], colors=[color], linewidths=1.1))
        faces.append(PolyCollection([], facecolors=[color], alpha=0.35))
        ax.add_collection(lines[-1])
        ax.add_collection(faces[-1])

    ct_plane = None

    def update(position, data=None):
        nonlocal ct_plane
        data = read_slice(position) if data is None else data
        image.set_data(data)
        finite = data[np.isfinite(data)]
        lo, hi = np.percentile(finite, [1, 99.5]) if finite.size else (0, 1)
        image.set_clim(lo, hi if hi > lo else lo + 1)
        for (_, _, mesh), line, face in zip(patches, lines, faces):
            line.set_segments(intersect_triangles(mesh, position))
            coplanar = np.all(mesh[..., 2] == position, axis=1)
            face.set_verts(mesh[coplanar, :, :2])
        if spatial is not None:
            if ct_plane is not None:
                ct_plane.remove()
            # Bound the face count of the 3D preview while retaining the full
            # resolution and exact voxel extents in the right-hand panel.
            rows, cols = (min(size, 128) for size in data.shape)
            u = np.linspace(*extent[:2], cols + 1)
            v = np.linspace(extent[2], extent[3], rows + 1)
            uu, vv = np.meshgrid(u, v)
            coordinates = np.stack((uu, vv, np.full_like(uu, position)), axis=0)
            coordinates = coordinates[np.argsort(order)]
            coordinates = (coordinates + np.asarray(args.ct_origin)[:, None, None]) / args.ct_scale
            samples = data[np.ix_(np.linspace(0, data.shape[0] - 1, rows).astype(int),
                                  np.linspace(0, data.shape[1] - 1, cols).astype(int))]
            ct_plane = spatial.plot_surface(*coordinates, facecolors=image.to_rgba(samples),
                                            rstride=1, cstride=1, shade=False, alpha=0.45)
        ax.set_title(f"{args.axis.upper()} = {int(position)}")
        fig.canvas.draw_idle()

    update(index, data)
    if not args.out and stop[2] - start[2] > 1:
        slider = Slider(fig.add_subplot(slider_slot), args.axis.upper(),
                        int(start[2]), int(stop[2] - 1), valinit=index, valstep=1, valfmt="%d")
        slider.on_changed(update)
        return slider
    return None


def visualize(args):
    import matplotlib
    import numpy as np

    if args.out:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    # Allow direct invocation from utils/ while reusing the existing mesh geometry.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from spiral_fitting.visualize_meshes import grid_triangles, intersect_triangles

    if not np.isfinite([args.ct_scale, *args.ct_origin]).all() or args.ct_scale <= 0:
        raise ValueError("--ct-origin must be finite and --ct-scale must be positive and finite")
    patches = load_patches(args, grid_triangles)
    fig = plt.figure(figsize=(15, 8), layout="constrained")
    interactive_ct = args.ct and not args.out
    grid = fig.add_gridspec(2, 2, height_ratios=(1, 0.06)) if interactive_ct else fig.add_gridspec(1, 2)
    spatial = fig.add_subplot(grid[0, 0], projection="3d")
    planar = fig.add_subplot(grid[0, 1])
    try:
        # Keep the slider alive while the window is open.
        slider = None
        show_meshes(spatial, patches)
        spatial.set_title("3D patches")
        if args.ct:
            slider = show_ct(fig, planar, patches, args, intersect_triangles,
                             slider_slot=grid[1, 1] if interactive_ct else None,
                             spatial=spatial if args.left_ct else None)
        else:
            show_projection(planar, patches, args.axis)
        colors = {source: color for source, color, _ in patches}
        spatial.legend(handles=[Patch(color=color, label=source) for source, color in colors.items()])
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(args.out, dpi=160, bbox_inches="tight")
            print(f"Saved {args.out}")
        else:
            plt.show()
        return slider
    finally:
        plt.close(fig)


def main(argv=None):
    try:
        visualize(parse_args(argv))
    except (ValueError, KeyError, OSError, ImportError) as error:
        raise SystemExit(f"Error: {error}") from error


if __name__ == "__main__":
    main()
