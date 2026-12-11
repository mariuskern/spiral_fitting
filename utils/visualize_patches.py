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
    parser.add_argument("--left-downsample", type=int, default=1, metavar="N",
                        help="Coarsen only the left 3D rendering by N per grid axis (default: 1)")
    parser.add_argument("--ct", type=Path, help="Local CT Zarr group or array in ZYX order")
    parser.add_argument("--left-ct", action="store_true",
                        help="Show the slice plane on the left (already enabled with --ct)")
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
    if args.left_downsample < 1:
        parser.error("--left-downsample must be positive")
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


def preview_triangles(grid, factor):
    """Coarsen a display mesh, keeping grid edges and excluding blocks with holes."""
    import numpy as np

    rows, cols = [np.unique(np.r_[np.arange(0, size - 1, factor), size - 1])
                  for size in grid.shape[:2]]
    coarse = grid[np.ix_(rows, cols)]
    valid = np.isfinite(grid).all(-1) & ~(grid == -1).all(-1)
    quads = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1] & valid[1:, 1:]
    # Every original quad in a coarse block must be valid; do not bridge holes.
    quads = np.logical_and.reduceat(quads, rows[:-1], axis=0)
    quads = np.logical_and.reduceat(quads, cols[:-1], axis=1)
    tl, tr = coarse[:-1, :-1][quads], coarse[:-1, 1:][quads]
    bl, br = coarse[1:, :-1][quads], coarse[1:, 1:][quads]
    return np.concatenate((np.stack((bl, tl, tr), axis=1), np.stack((bl, tr, br), axis=1)))


def load_patches(args, grid_triangles):
    import numpy as np
    import tifffile

    patches, left_patches = [], []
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
            preview = triangles if args.left_downsample == 1 else preview_triangles(grid, args.left_downsample)
            if not len(preview):
                # Keep small or fragmented patches visible if no coarse block survives.
                preview = triangles
            left_patches.append((source, color, preview))
            print(f"{source}: {name}", flush=True)
            count += 1
            if count == args.limit:
                break
    if not patches:
        raise ValueError("No matching tifxyz patches with valid mesh quads")
    return patches, left_patches


def show_meshes(ax, patches, left_patches, source_artists=None):
    import numpy as np
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    lower = np.min([mesh.min(axis=(0, 1)) for _, _, mesh in patches], axis=0)
    upper = np.max([mesh.max(axis=(0, 1)) for _, _, mesh in patches], axis=0)
    for source, color, mesh in left_patches:
        collection = Poly3DCollection(mesh, facecolor=color, alpha=0.65)
        ax.add_collection3d(collection)
        if source_artists is not None:
            source_artists.setdefault(source, []).append(collection)
    for axis, lo, hi in zip("xyz", lower, upper):
        if lo == hi:
            lo, hi = lo - 0.5, hi + 0.5
        getattr(ax, f"set_{axis}lim")(lo, hi)
        getattr(ax, f"set_{axis}label")(f"{axis.upper()} [patch voxels]")
    ax.set_box_aspect(np.maximum(upper - lower, 1))


def show_projection(ax, patches, axis, source_artists=None):
    from matplotlib.collections import PolyCollection

    horizontal, vertical = [i for i in range(3) if "xyz"[i] != axis]
    for source, color, mesh in patches:
        collection = PolyCollection(mesh[..., [horizontal, vertical]], facecolors=[color], alpha=0.65)
        ax.add_collection(collection)
        if source_artists is not None:
            source_artists.setdefault(source, []).append(collection)
    ax.autoscale_view()
    ax.set_aspect("equal", adjustable="box")
    labels = "XYZ"[horizontal] + "XYZ"[vertical]
    ax.set(title=f"{labels} projection", xlabel=f"{labels[0]} [patch voxels]",
           ylabel=f"{labels[1]} [patch voxels]")


def show_ct(fig, ax, patches, args, intersect_triangles, slider_slot=None, spatial=None,
            source_artists=None, plane_artists=None):
    import numpy as np
    import zarr
    from matplotlib.collections import LineCollection, PolyCollection
    from matplotlib.widgets import Slider
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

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
    for source, color, _ in patches:
        lines.append(LineCollection([], colors=[color], linewidths=1.1))
        faces.append(PolyCollection([], facecolors=[color], alpha=0.35))
        ax.add_collection(lines[-1])
        ax.add_collection(faces[-1])
        if source_artists is not None:
            source_artists.setdefault(source, []).extend((lines[-1], faces[-1]))

    if plane_artists is None:
        plane_artists = []
    if spatial is not None:
        slice_plane = Poly3DCollection([], facecolors="#e040fb", alpha=0.12)
        spatial.add_collection3d(slice_plane, autolim=False)
        # A Line3D outline stays legible when 3D collection depth sorting puts
        # the translucent surface behind an entire patch collection.
        outline, = spatial.plot([], [], [], color="#c218e8", linewidth=2, zorder=10000)
        plane_artists.extend((slice_plane, outline))

    def update(position, data=None):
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
            corners = np.array([[extent[0], extent[2], position],
                                [extent[1], extent[2], position],
                                [extent[1], extent[3], position],
                                [extent[0], extent[3], position],
                                [extent[0], extent[2], position]])
            corners = (corners[:, np.argsort(order)] + args.ct_origin) / args.ct_scale
            slice_plane.set_verts([corners[:4]])
            outline.set_data_3d(*corners.T)
        ax.set_title(f"{args.axis.upper()} = {int(position)}")
        fig.canvas.draw_idle()

    update(index, data)
    if not args.out and stop[2] - start[2] > 1:
        slider = Slider(fig.add_subplot(slider_slot), args.axis.upper(),
                        int(start[2]), int(stop[2] - 1), valinit=index, valstep=1, valfmt="%d")
        slider.on_changed(update)
        return slider
    return None


def add_source_controls(fig, slot, source_artists):
    """Toggle each source in both panels without changing the view or CT image."""
    from matplotlib.widgets import CheckButtons

    labels = list(source_artists)
    controls = CheckButtons(fig.add_subplot(slot), labels, [True] * len(labels))

    def toggle(source):
        visible = controls.get_status()[labels.index(source)]
        for artist in source_artists[source]:
            artist.set_visible(visible)
        fig.canvas.draw_idle()

    controls.on_clicked(toggle)
    return controls


def add_rotation_control(fig, slot, spatial, plane_artists=None):
    """Lock mouse rotation to world Z, resetting the initial camera and limits."""
    from matplotlib.widgets import CheckButtons

    initial_angles = spatial.elev, spatial.azim, spatial.roll
    initial_limits = spatial.get_xlim(), spatial.get_ylim(), spatial.get_zlim()
    rotate_buttons = list(spatial._rotate_btn)
    pan_buttons, zoom_buttons = list(spatial._pan_btn), list(spatial._zoom_btn)
    labels, active = ["Z rotation only"], [False]
    if plane_artists:
        labels.append("Slice plane")
        active.append(True)
    controls = CheckButtons(fig.add_subplot(slot), labels, active)
    drag = None

    def toggle(_label):
        nonlocal drag
        if _label == "Slice plane":
            for artist in plane_artists:
                artist.set_visible(controls.get_status()[1])
            fig.canvas.draw_idle()
            return
        drag = None
        locked = controls.get_status()[0]
        spatial.mouse_init(rotate_btn=[] if locked else rotate_buttons,
                           pan_btn=pan_buttons, zoom_btn=zoom_buttons)
        if locked:
            spatial.view_init(elev=initial_angles[0], azim=initial_angles[1],
                              roll=initial_angles[2], vertical_axis="z")
            spatial.set_xlim(initial_limits[0])
            spatial.set_ylim(initial_limits[1])
            spatial.set_zlim(initial_limits[2])
        fig.canvas.draw_idle()

    def press(event):
        nonlocal drag
        if (controls.get_status()[0] and event.inaxes is spatial
                and event.button in rotate_buttons and spatial.get_navigate_mode() is None):
            drag = event.x, spatial.azim

    def move(event):
        if drag is None or event.inaxes is not spatial or spatial.get_navigate_mode() is not None:
            return
        start_x, start_azim = drag
        spatial.view_init(elev=initial_angles[0],
                          azim=start_azim - 180 * (event.x - start_x) / spatial.bbox.width,
                          roll=initial_angles[2], vertical_axis="z")
        fig.canvas.draw_idle()

    def release(_event):
        nonlocal drag
        drag = None

    controls.on_clicked(toggle)
    # Widget connections are disconnected with the widget and retained by its lifetime.
    controls.connect_event("button_press_event", press)
    controls.connect_event("motion_notify_event", move)
    controls.connect_event("button_release_event", release)
    return controls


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
    patches, left_patches = load_patches(args, grid_triangles)
    fig = plt.figure(figsize=(15, 8), layout="constrained")
    interactive = not args.out
    interactive_ct = args.ct and not args.out
    grid = fig.add_gridspec(2, 2, height_ratios=(1, 0.10)) if interactive else fig.add_gridspec(1, 2)
    spatial = fig.add_subplot(grid[0, 0], projection="3d")
    planar = fig.add_subplot(grid[0, 1])
    try:
        # Keep all widgets alive while the window is open.
        slider = None
        controls = None
        rotation_control = None
        source_artists = {}
        plane_artists = []
        show_meshes(spatial, patches, left_patches, source_artists)
        spatial.set_title("3D patches")
        if args.ct:
            slider = show_ct(fig, planar, patches, args, intersect_triangles,
                             slider_slot=grid[1, 1] if interactive_ct else None,
                             spatial=spatial, source_artists=source_artists,
                             plane_artists=plane_artists)
        else:
            show_projection(planar, patches, args.axis, source_artists)
        colors = {source: color for source, color, _ in patches}
        spatial.legend(handles=[Patch(color=color, label=source) for source, color in colors.items()],
                       loc="upper right")
        if interactive:
            control_slots = grid[1, 0].subgridspec(1, 2)
            controls = add_source_controls(fig, control_slots[0, 0], source_artists)
            rotation_control = add_rotation_control(fig, control_slots[0, 1], spatial, plane_artists)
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
