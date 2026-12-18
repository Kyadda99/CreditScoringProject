"""Times sequential, thread-pool and process-pool runs of two workloads.

CPU: decode and hash synthetic page images, the work `nn.page_hashes` does per
parquet file. I/O: tasks that block for a fixed time without holding the GIL,
as a socket read does while `nn.documents_data.download` waits on the
network. Run with:

    uv run python scripts/measure_pools.py
"""

from __future__ import annotations

import argparse
import io
import random
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass

from PIL import Image

from config import RANDOM_STATE
from nn.page_hashes import pixel_hash

ARMS = ("sequential", "threads", "processes")
PAGE_SIZE = (1000, 1300)


@dataclass(frozen=True)
class Timing:
    """Wall time of one workload under one arm."""

    workload: str
    arm: str
    seconds: float


def make_pages(count: int) -> list[bytes]:
    """PNG-encoded noise pages; noise keeps the decoder busy."""
    rng = random.Random(RANDOM_STATE)
    pages = []
    for _ in range(count):
        pixels = rng.randbytes(PAGE_SIZE[0] * PAGE_SIZE[1])
        buffer = io.BytesIO()
        Image.frombytes("L", PAGE_SIZE, pixels).save(
            buffer, format="PNG", compress_level=1
        )
        pages.append(buffer.getvalue())
    return pages


def wait_for_io(seconds: float) -> float:
    """Block for `seconds` the way a network read does, releasing the GIL."""
    time.sleep(seconds)
    return seconds


def run(
    arm: str, job: Callable[[object], object], items: Sequence[object], workers: int
) -> float:
    """Run `job` over `items` under one arm and return the wall time."""
    started = time.perf_counter()
    if arm == "sequential":
        for item in items:
            job(item)
    else:
        pool_cls = ThreadPoolExecutor if arm == "threads" else ProcessPoolExecutor
        with pool_cls(max_workers=workers) as pool:
            list(pool.map(job, items))
    return time.perf_counter() - started


def main(argv: list[str] | None = None) -> list[Timing]:
    """Measure both workloads under every arm and print a table."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--images", type=int, default=64)
    parser.add_argument("--files", type=int, default=16)
    parser.add_argument("--latency", type=float, default=0.25)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)

    workloads = (
        ("cpu", pixel_hash, make_pages(args.images)),
        ("io", wait_for_io, [args.latency] * args.files),
    )
    timings = [
        Timing(workload, arm, run(arm, job, items, args.workers))
        for workload, job, items in workloads
        for arm in ARMS
    ]

    print(f"{args.images} pages, {args.files} waits of {args.latency}s")
    print(f"{args.workers} workers per pool")
    print(f"{'workload':<9}{'arm':<12}{'seconds':>9}")
    for t in timings:
        print(f"{t.workload:<9}{t.arm:<12}{t.seconds:>9.2f}")
    return timings


if __name__ == "__main__":
    main()
