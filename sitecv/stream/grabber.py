"""One grabber thread per camera.

The grabber only pulls the stream and keeps about `fps` frames per second.
Frames it does not need are skipped with grab() and never decoded into a
picture (retrieve() is the expensive colour conversion), so an idle camera
costs almost nothing. A broken stream is reopened after a short pause; it
never blocks the inference loop or the other cameras.

`open_source` returns any object with grab(), retrieve() and release(), for
example cv2.VideoCapture(url). Tests pass a fake.
"""
from __future__ import annotations

import threading
import time
from typing import Any, Callable, Protocol

from .slot import LatestFrameSlot


class Source(Protocol):
    def grab(self) -> bool: ...
    def retrieve(self) -> tuple[bool, Any]: ...
    def release(self) -> None: ...


class Grabber(threading.Thread):
    def __init__(self, name: str, open_source: Callable[[], Source], slot: LatestFrameSlot, fps: float = 2.0,
                 reopen_after_s: float = 2.0, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep, max_reads: int | None = None):
        super().__init__(name=f"grab-{name}", daemon=True)
        self.camera = name
        self.open_source = open_source
        self.slot = slot
        self.interval = 1.0 / fps if fps > 0 else 0.0
        self.reopen_after_s = reopen_after_s
        self.clock = clock
        self.sleep = sleep
        self.max_reads = max_reads  # for tests: stop after this many grab() calls
        self.stop_event = threading.Event()
        self.reads = 0
        self.kept = 0
        self.reopens = 0

    def stop(self) -> None:
        self.stop_event.set()

    def _done(self) -> bool:
        return self.stop_event.is_set() or (self.max_reads is not None and self.reads >= self.max_reads)

    def run(self) -> None:
        last_kept = -float("inf")
        while not self._done():
            source = self.open_source()
            try:
                while not self._done():
                    self.reads += 1
                    if not source.grab():
                        break  # stream ended or dropped: reopen
                    now = self.clock()
                    if now - last_kept < self.interval:
                        continue  # skipped frame: no decode, no colour conversion
                    ok, frame = source.retrieve()
                    if not ok:
                        break
                    last_kept = now
                    self.kept += 1
                    self.slot.put(frame, now)
            finally:
                source.release()
            if not self._done():
                self.reopens += 1
                self.sleep(self.reopen_after_s)
