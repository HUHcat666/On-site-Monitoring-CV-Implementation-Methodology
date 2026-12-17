"""Capacity-1 hand-off between a camera thread and the inference loop.

The grabber overwrites, the inference loop takes. Whatever the inference loop
picks up is always the newest frame, so latency cannot pile up behind a queue:
a stalled camera only ever holds one stale frame, never a backlog.
"""
from __future__ import annotations

import threading
from typing import Any, NamedTuple


class Item(NamedTuple):
    seq: int
    timestamp: float
    frame: Any


class LatestFrameSlot:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._item: Item | None = None
        self._seq = 0
        self.put_count = 0
        self.overwritten = 0

    def put(self, frame: Any, timestamp: float) -> None:
        with self._lock:
            if self._item is not None:
                self.overwritten += 1
            self._seq += 1
            self.put_count += 1
            self._item = Item(self._seq, timestamp, frame)

    def take(self) -> Item | None:
        """Return the newest frame and empty the slot (None if nothing new arrived)."""
        with self._lock:
            item, self._item = self._item, None
            return item

    def peek(self) -> Item | None:
        with self._lock:
            return self._item
