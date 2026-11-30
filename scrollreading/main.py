import os
import argparse
import json
import subprocess
import shutil
import sys
import signal
from concurrent.futures import CancelledError, ThreadPoolExecutor, wait, FIRST_COMPLETED
from dataclasses import dataclass
from functools import partial
from math import isfinite
from pathlib import Path
from threading import Event, Lock, local
from time import perf_counter

from dotenv import load_dotenv

if __package__:
    from .utils.get_axis import estimate_seed_axes, load_surface
    from .utils.progress import log, timed_stage
    from .utils.prepare_surface import validate_surface_zarr
else:
    from utils.get_axis import estimate_seed_axes, load_surface
    from utils.progress import log, timed_stage
    from utils.prepare_surface import validate_surface_zarr

ROOT = Path(__file__).resolve().parent
PIPELINE = ROOT / "pipeline"

SEED_SCRIPT = ROOT / "utils" / "get_seed_points.py"
SIM_PAPER = PIPELINE / "simpaper10"
BIN2CSV = PIPELINE / "bin2csv"
CSV2TIFXYZ = PIPELINE / "csv2tifxyz"


class SubprocessController:
    def __init__(self):
        self._stopped = Event()
        self._lock = Lock()
        self._processes = set()

    def check_cancelled(self):
        if self._stopped.is_set():
            raise CancelledError("Seed processing cancelled")

    def run(self, command, *, input_text=None, stdout=None, stderr=None, env=None):
        # Registration and cancellation share a lock: cancellation cannot miss a
        # child created between the stopped check and process registration.
        with self._lock:
            self.check_cancelled()
            process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE if input_text is not None else subprocess.DEVNULL,
                stdout=stdout,
                stderr=stderr,
                text=True,
                env=env,
                start_new_session=os.name != "nt",
            )
            self._processes.add(process)
        try:
            try:
                process.communicate(input=input_text)
            except BaseException:
                self.cancel()
                raise
            self.check_cancelled()
            if process.returncode:
                raise subprocess.CalledProcessError(process.returncode, command)
        finally:
            with self._lock:
                self._processes.discard(process)

    def cancel(self):
        self._stopped.set()
        with self._lock:
            processes = list(self._processes)
        for process in processes:
            if process.poll() is not None:
                continue
            try:
                if os.name == "nt":
                    subprocess.run(
                        ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        check=False,
                    )
                else:
                    os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        for process in processes:
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                try:
                    if os.name == "nt":
                        process.kill()
                    else:
                        os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()


class SeedGenerationError(RuntimeError):
    """A seed cannot be initialized or did not produce a source patch."""


def remove_failed_seed_output(seed_output, seeds_root):
    """Delete only a direct seed directory inside this run's working directory."""
    target = seed_output.resolve()
    if seed_output.is_symlink() or target.parent != seeds_root.resolve() or not target.name.startswith("seed_"):
        raise ValueError(f"Refusing to remove a path outside the seed working directory: {seed_output}")
    shutil.rmtree(target)


def run_command(
    command,
    *,
    input_text=None,
    stdout=None,
    stage=None,
    timings=None,
    verbose=False,
    env=None,
    control=None,
    label=None,
):
    """Run a command and raise an error if it fails."""
    executable = Path(command[0]).name
    mode = f" {command[1]}" if executable == SIM_PAPER.name else ""
    stage = stage or f"C++: {executable}{mode}"
    display_stage = f"Seed {label}: {stage}" if label else stage
    if verbose:
        log(f"{display_stage} command: {' '.join(map(str, command))}")
    # Quiet mode discards diagnostics even for failed seeds. Explicit stdout
    # destinations (the BIN-to-CSV data file) must always remain intact.
    diagnostics = None if verbose else subprocess.DEVNULL
    with timed_stage(stage, timings=timings, enabled=verbose, display_name=display_stage):
        destination = stdout if stdout is not None else diagnostics
        if control is None:
            subprocess.run(
                command,
                input=input_text,
                stdout=destination,
                stderr=diagnostics,
                text=True,
                check=True,
                env=env,
            )
        else:
            control.run(command, input_text=input_text, stdout=destination, stderr=diagnostics, env=env)


def find_seeds(
    input_tiff,
    output_dir,
    *,
    workers=2,
    timings=None,
    verbose=False,
    min_component_size=1,
    include_sizes=False,
):
    """Run the seed finder and load the resulting JSON."""
    if min_component_size < 1:
        raise ValueError("min_component_size must be at least 1")

    if verbose:
        log("Finding seeds in Python; C++ starts only after the seed finder finishes.")

    output_filename = "seeds.json"

    run_command(
        [
            sys.executable,
            "-u",
            str(SEED_SCRIPT),
            str(input_tiff),
            "--output_path",
            str(output_dir),
            "--output_filename",
            output_filename,
            "--workers",
            str(workers),
            # Input is uint8; C++ SetSeed accepts exactly 255, not just nonzero.
            "--threshold",
            "254",
        ],
        stage="Python: seed finder (streamed labeling + sampling)",
        timings=timings,
        verbose=verbose,
    )

    with timed_stage("Python: read seed JSON", timings=timings, enabled=verbose):
        with open(output_dir / output_filename, "r") as f:
            data = json.load(f)
        components = [d for d in data["seeds"] if d["size"] >= min_component_size]
        # Keep component counts already produced by the seed finder; no volume
        # reads are needed for the progress display. Deduplicate in input order.
        sizes_by_seed = {}
        for component in components:
            z, y, x = component["seed"]
            sizes_by_seed.setdefault((x, y, z), int(component["size"]))
        unique_seeds = list(sizes_by_seed)

    if not unique_seeds:
        if data["seeds"]:
            raise RuntimeError(
                f"No components with at least {min_component_size} foreground voxels. "
                "Lower --min-component-size to include smaller components."
            )
        raise RuntimeError(
            "No seed voxels with value 255 found. "
            "Convert binary 0/1 surfaces to 0/255 with utils/prepare_surface.py."
        )
    if len(components) < len(data["seeds"]):
        print(
            f"Component filter: {len(components)} kept, "
            f"{len(data['seeds']) - len(components)} below {min_component_size} voxels skipped.",
            flush=True,
        )

    if include_sizes:
        return [(*seed, sizes_by_seed[seed]) for seed in unique_seeds]
    return unique_seeds


def seed_output_path(seeds_root, index, seed):
    x, y, z, _ = seed
    return seeds_root / f"seed_{index:04d}_{x}_{y}_{z}"


@dataclass
class SeedResult:
    index: int
    seed: tuple
    component_size: int
    output: Path
    succeeded: bool
    elapsed: float
    timings: list


class SeedProcessor:
    """Run a complete seed pipeline, with thread-local input and timing state."""

    def __init__(self, input_zarr, seeds_root, args, total, control, cpp_threads):
        self.input_zarr = input_zarr
        self.seeds_root = seeds_root
        self.args = args
        self.total = total
        self.control = control
        self._local = local()
        self.env = None

        if cpp_threads is not None:
            self.env = dict(os.environ, OMP_NUM_THREADS=str(cpp_threads), OMP_THREAD_LIMIT=str(cpp_threads))

    def __call__(self, index, seed):
        self.control.check_cancelled()
        started = perf_counter()
        x, y, z, component_size = seed
        output = seed_output_path(self.seeds_root, index, seed)
        output.mkdir(exist_ok=False)
        timings = []
        succeeded = False
        label = f"{index}/{self.total}"
        run = partial(
            run_command,
            timings=timings,
            verbose=self.args.verbose,
            env=self.env,
            control=self.control,
            label=label,
        )

        if self.args.verbose:
            print(
                f"\n--> Seed {label}: ({x}, {y}, {z})\n"
                f"--> Component size: {component_size} voxels\n--> Output: {output}",
                flush=True,
            )

        try:
            command = [
                str(SIM_PAPER),
                "g",
                "--output-dir", str(output),
                "--seed", str(x), str(y), str(z),
            ]

            if self.args.auto_axes:
                if not hasattr(self._local, "surface"):
                    self._local.surface = load_surface(self.input_zarr, verbose=self.args.verbose)

                with timed_stage(
                    "Python: estimate seed axes",
                    timings=timings,
                    enabled=self.args.verbose,
                    display_name=f"Seed {label}: Python: estimate seed axes",
                ):
                    try:
                        axes = estimate_seed_axes(self._local.surface, (x, y, z), radius=self.args.axis_radius)
                    except ValueError as error:
                        raise SeedGenerationError(f"Cannot estimate seed axes: {error}") from error

                (output / "axes.json").write_text(json.dumps(axes, indent=2), encoding="utf-8")
                command.extend(["--axis1", *map(str, axes["axis1"]), "--axis2", *map(str, axes["axis2"])])

                if self.args.verbose:
                    log(f"Seed {label} axes: axis1={axes['axis1']}, axis2={axes['axis2']}")

            run(command)
            source_patch = output / "patches" / "patch_0.bin"

            if not source_patch.is_file() or source_patch.stat().st_size == 0:
                raise SeedGenerationError("No nonempty source patch generated; skipping further stages")

            # Stages within one seed depend on each other and remain sequential.
            for mode in ("c", "l", "v", "h"):
                run([str(SIM_PAPER), mode, "--output-dir", str(output)])

            run([str(SIM_PAPER), "f", "30", "--output-dir", str(output)], input_text="next\nq\n")

            bin_file, csv_file = output / "patch_0.bin", output / "patch_0.csv"

            if self.args.verbose:
                print(f"--> Converting BIN to CSV (Seed {label})...", flush=True)

            with csv_file.open("w") as csv:
                run([str(BIN2CSV), str(bin_file)], stdout=csv)

            if self.args.verbose:
                print(f"--> Converting CSV to TIF/XYZ (Seed {label})...", flush=True)

            run([str(CSV2TIFXYZ), str(csv_file), str(output / "patch_0")])
            succeeded = True
        except (subprocess.CalledProcessError, SeedGenerationError) as error:
            if self.args.verbose:
                detail = (
                    f"exit code {error.returncode}" if isinstance(error, subprocess.CalledProcessError) else str(error)
                )
                print(f"ERROR: Seed ({x}, {y}, {z}) failed: {detail}.", flush=True)
        finally:
            # Only this job's newly created directory can be removed, including
            # on cancellation. Previous results were rejected before scheduling.
            if not succeeded and not self.args.keep_failed:
                try:
                    remove_failed_seed_output(output, self.seeds_root)
                except (OSError, ValueError) as error:
                    print(
                        f"WARNING: Could not remove failed seed directory {output}: {error}",
                        file=sys.stderr,
                        flush=True,
                    )
        return SeedResult(index, (x, y, z), component_size, output, succeeded, perf_counter() - started, timings)


def iter_seed_results(seeds, processor, jobs, control):
    """Yield completed jobs and keep at most `jobs` futures in flight."""
    if jobs == 1:
        for index, seed in enumerate(seeds, 1):
            yield processor(index, seed)
        return

    pool = ThreadPoolExecutor(max_workers=jobs, thread_name_prefix="seed")
    pending = set()
    work = iter(enumerate(seeds, 1))

    try:
        for _ in range(jobs):
            item = next(work, None)
            if item is None:
                break
            pending.add(pool.submit(processor, *item))

        while pending:
            completed, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in completed:
                pending.remove(future)
                yield future.result()
                item = next(work, None)
                if item is not None:
                    pending.add(pool.submit(processor, *item))
    except BaseException:
        control.cancel()
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def main():
    load_dotenv(ROOT.parent / ".env")
    default_output = os.environ.get("SCROLLREADING_OUTPUT_DIR")

    if default_output:
        default_output = (ROOT / Path(os.path.expandvars(default_output)).expanduser()).resolve()
    else:
        default_output = ROOT / "out"

    parser = argparse.ArgumentParser(
        description="Find all seeds and generate patches for each."
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_output,
        help="Base directory for per-seed output",
    )

    parser.add_argument(
        "--seed-workers",
        type=int,
        default=2,
        help="Worker threads for the Python seed finder (default: 2)",
    )

    parser.add_argument(
        "--seed-jobs",
        type=int,
        default=1,
        help="Number of seed pipelines to process concurrently (default: 1)",
    )

    parser.add_argument(
        "--cpp-threads",
        type=int,
        default=None,
        help="OpenMP thread limit per C++ process (default: automatic, up to 4 with parallel seeds; "
        "inherit environment with one seed job)",
    )

    parser.add_argument(
        "--min-component-size",
        type=int,
        default=1,
        metavar="VOXELS",
        help="Minimum component size in voxels, independent of axis mode (default: 1 disables the size filter)",
    )

    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Show all Python/C++ diagnostics and stage timings (default: compact seed progress)",
    )

    parser.add_argument(
        "--keep-failed",
        action="store_true",
        help="Keep failed seed working directories for debugging (default: remove them)",
    )

    axis_mode = parser.add_mutually_exclusive_group()

    axis_mode.add_argument(
        "--auto-axes",
        dest="auto_axes",
        action="store_true",
        default=True,
        help="Estimate local tangent axes separately for each seed (default)",
    )

    axis_mode.add_argument(
        "--no-auto-axes",
        dest="auto_axes",
        action="store_false",
        help="Use the configured fixed axes instead of local estimation",
    )

    parser.add_argument(
        "--axis-radius",
        type=float,
        default=8.0,
        help="Local cube radius in voxels for --auto-axes (default: 8)",
    )

    args = parser.parse_args()

    if args.seed_workers < 1:
        parser.error("--seed-workers must be at least 1")

    if args.seed_jobs < 1:
        parser.error("--seed-jobs must be at least 1")

    if args.cpp_threads is not None and args.cpp_threads < 1:
        parser.error("--cpp-threads must be at least 1")

    if args.min_component_size < 1:
        parser.error("--min-component-size must be at least 1")

    if not isfinite(args.axis_radius) or args.axis_radius <= 0:
        parser.error("--axis-radius must be finite and positive")

    started = perf_counter()
    timings = []

    surface_path = os.environ.get("SCROLLREADING_SURFACE_ZARR")

    if not surface_path:
        parser.error("Set SCROLLREADING_SURFACE_ZARR to a local surface array in .env or the environment.")

    input_zarr = (ROOT / Path(os.path.expandvars(surface_path)).expanduser()).resolve()

    if not input_zarr.exists():
        parser.error(f"Input ZARR does not exist: {input_zarr}")

    try:
        validate_surface_zarr(input_zarr)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    for executable in (SIM_PAPER, BIN2CSV, CSV2TIFXYZ):
        if not executable.is_file():
            parser.error(f"Executable not found: {executable}")

    output_root = Path(args.output_dir).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    try:
        if not args.verbose:
            print("Finding seeds...", flush=True)
        seeds = find_seeds(
            input_zarr,
            output_root,
            workers=args.seed_workers,
            timings=timings,
            verbose=args.verbose,
            min_component_size=args.min_component_size,
            include_sizes=True,
        )
    except Exception as exc:
        sys.exit(f"ERROR while finding seeds: {exc}")

    print(f"\n--> Found {len(seeds)} unique seeds.", flush=True)
    seeds_root = output_root / "seeds"
    seeds_root.mkdir(parents=True, exist_ok=True)
    # Check every destination before launching any jobs. A later collision must
    # not leave half a run in progress or reuse a previous seed's data.
    for index, seed in enumerate(seeds, 1):
        destination = seed_output_path(seeds_root, index, seed)
        if destination.exists() or destination.is_symlink():
            parser.error(f"Seed output already exists: {destination}. Use a fresh --output-dir.")

    jobs = min(args.seed_jobs, len(seeds))
    cpp_threads = args.cpp_threads
    if cpp_threads is None and jobs > 1:
        cpp_threads = max(1, min(4, (os.cpu_count() or 1) // jobs))
    if jobs > 1 or cpp_threads is not None:
        print(f"Processing with {jobs} seed jobs; C++ thread limit: {cpp_threads} per process.", flush=True)
    control = SubprocessController()
    processor = SeedProcessor(input_zarr, seeds_root, args, len(seeds), control, cpp_threads)
    successful, failed = [], []
    successful_outputs = []
    completed_seed_seconds = 0.0
    processing_started = perf_counter() if jobs > 1 else None
    results = iter_seed_results(seeds, processor, jobs, control)
    try:
        for completed, result in enumerate(results, 1):
            timings.extend(result.timings)
            if result.succeeded:
                successful.append(result.seed)
                successful_outputs.append(result.output)
            else:
                failed.append(result.seed)
            completed_seed_seconds += result.elapsed
            remaining = len(seeds) - completed
            # Parallel ETA uses actual completion throughput, rather than
            # treating the sum of overlapping job durations as elapsed time.
            elapsed_for_eta = perf_counter() - processing_started if jobs > 1 else completed_seed_seconds
            eta_seconds = round(elapsed_for_eta / completed * remaining)
            eta_hours, eta_remainder = divmod(eta_seconds, 3600)
            eta_minutes, eta_seconds = divmod(eta_remainder, 60)
            eta = f"{eta_hours:02d}:{eta_minutes:02d}:{eta_seconds:02d}"
            status = "OK" if result.succeeded else "FAILED"
            done_text = f"{completed}/{len(seeds)} done | " if jobs > 1 else ""
            message = (
                f"Seed {result.index}/{len(seeds)}: {status} | {done_text}"
                f"{remaining} remaining | size={result.component_size} voxels | "
                f"{result.elapsed:.1f}s | ETA ~{eta}"
            )
            if args.verbose:
                log(message)
            else:
                print(message, flush=True)
    except KeyboardInterrupt:
        control.cancel()
        print("\nInterrupted; running seed subprocesses stopped.", file=sys.stderr, flush=True)
        raise SystemExit(130)
    except BaseException:
        control.cancel()
        raise
    finally:
        results.close()
    successful_outputs.sort()

    # Collect the TIF/XYZ files from this run's successful seeds.
    collected_dir = output_root / "patches"
    collected_dir.mkdir(parents=True, exist_ok=True)
    with timed_stage("Python: collect output files", timings=timings, enabled=args.verbose):
        for seed_output in successful_outputs:
            if args.verbose:
                log(f"Copying output files for {seed_output.name}")
            patch_dir = collected_dir / seed_output.name
            patch_dir.mkdir(parents=True, exist_ok=True)
            for filename in ("meta.json", "x.tif", "y.tif", "z.tif"):
                shutil.copy2(seed_output / "patch_0" / filename, patch_dir / filename)
    print(f"\n--> Collected patches: {collected_dir}")

    print("\n--> Processing finished.")
    print(f"Successful: {len(successful)}/{len(seeds)}")
    print(f"Failed:     {len(failed)}/{len(seeds)}")
    log(f"Total run time: {perf_counter() - started:.3f}s")
    if args.verbose:
        totals = {}
        for stage, elapsed in timings:
            totals[stage] = totals.get(stage, 0.0) + elapsed
        log("Timing summary (wall-clock seconds, summed across seeds; includes failed stages):")
        for stage, elapsed in totals.items():
            log(f"  {stage}: {elapsed:.3f}s")

    if failed:
        if args.verbose:
            print("\nFailed seeds:")
            for seed in failed:
                print(f"  {seed}")

        sys.exit(1)


if __name__ == "__main__":
    main()
