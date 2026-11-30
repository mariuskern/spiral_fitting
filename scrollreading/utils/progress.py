"""Flushed progress messages and wall-clock timings for the Python runner."""

from contextlib import contextmanager
from datetime import datetime
from threading import Event, Thread
from time import perf_counter


def log(message):
    print(f"[{datetime.now().astimezone().isoformat(timespec='seconds')}] {message}", flush=True)


@contextmanager
def timed_stage(name, *, timings=None, interval=30, enabled=True, display_name=None):
    """Report a stage's start, periodic heartbeat, and duration, including failures."""
    started = perf_counter()
    display_name = display_name or name
    stopped = Event()
    if enabled:
        log(f"START {display_name}")

    def report_wait():
        while not stopped.wait(interval):
            log(f"RUNNING {display_name}: {perf_counter() - started:.1f}s elapsed")

    reporter = Thread(target=report_wait, daemon=True) if enabled else None
    if reporter is not None:
        reporter.start()
    status = "FAILED"
    try:
        yield
        status = "DONE"
    finally:
        stopped.set()
        if reporter is not None:
            reporter.join()
        elapsed = perf_counter() - started
        if timings is not None:
            timings.append((name, elapsed))
        if enabled:
            log(f"{status} {display_name}: {elapsed:.3f}s")
