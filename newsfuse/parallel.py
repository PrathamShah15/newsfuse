"""Worker processes."""

from __future__ import annotations

import multiprocessing
from concurrent.futures import ProcessPoolExecutor


def process_pool(workers: int) -> ProcessPoolExecutor:
    """Workers are spawned, not forked: a fork taken after LightGBM started its threads would hang forever."""
    return ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"))
