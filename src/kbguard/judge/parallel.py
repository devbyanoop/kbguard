from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import TypeVar

T = TypeVar("T")
R = TypeVar("R")


def map_in_order(func: Callable[[T], R], items: Sequence[T], concurrency: int) -> Iterator[R]:
    """map() with up to `concurrency` calls in flight, for slow LLM calls.
    Results come back in input order. If one call raises, calls not yet
    started are cancelled, so a bad API key fails once, not once per item."""
    if concurrency <= 1 or len(items) <= 1:
        yield from map(func, items)
        return

    pool = ThreadPoolExecutor(max_workers=concurrency)
    try:
        yield from pool.map(func, items)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
