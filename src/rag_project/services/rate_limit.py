"""Tiny in-memory sliding-window rate limiter (per-process, MVP-grade)."""

import threading
import time
from collections import defaultdict, deque


class RateLimiter:
    def __init__(self) -> None:
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str, limit_per_minute: int, window_seconds: float = 60.0) -> bool:
        if limit_per_minute <= 0:
            return True
        now = time.monotonic()
        with self._lock:
            hits = self._hits[key]
            cutoff = now - window_seconds
            while hits and hits[0] <= cutoff:
                hits.popleft()
            if len(hits) >= limit_per_minute:
                return False
            hits.append(now)
            return True

    def _prune(self, window_seconds: float = 60.0) -> None:
        now = time.monotonic()
        cutoff = now - window_seconds
        with self._lock:
            empty = [
                k for k, hits in self._hits.items() if not hits or hits[-1] <= cutoff
            ]
            for k in empty:
                del self._hits[k]
