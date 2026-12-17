"""One inference loop for all cameras, plus load control.

The loop visits the cameras in turn and takes the newest frame from each slot.
Cameras never wait for each other: a camera with nothing new is skipped.

Overload policy - protect the main job first: when the loop has been busier
than `busy_threshold` for `busy_streak` consecutive windows, secondary modules
run only every `degrade_every`-th time; the primary module never slows down.
Admission control refuses a new camera when the projected load would cross the
reject line, instead of letting every camera get slower.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from .slot import Item, LatestFrameSlot


@dataclass
class Module:
    name: str
    infer: Callable[[Any], Any]
    primary: bool = True


@dataclass
class Camera:
    name: str
    slot: LatestFrameSlot
    modules: list[Module]
    extra_turn: int = field(default=0, repr=False)


class InferenceLoop:
    def __init__(self, cameras: list[Camera], on_result: Callable[[str, str, Item, Any], None],
                 busy_threshold: float = 0.75, busy_streak: int = 3, window_s: float = 5.0,
                 degrade_every: int = 3, clock: Callable[[], float] = time.monotonic):
        self.cameras = cameras
        self.on_result = on_result
        self.busy_threshold = busy_threshold
        self.busy_streak = busy_streak
        self.window_s = window_s
        self.degrade_every = max(1, degrade_every)
        self.clock = clock
        self.degraded = False
        self.last_utilisation = 0.0
        self.processed = 0
        self.skipped_secondary = 0
        self._streak = 0
        self._window_start = clock()
        self._busy = 0.0

    def step(self) -> int:
        """One pass over all cameras; returns how many inferences ran."""
        ran = 0
        for cam in self.cameras:
            item = cam.slot.take()
            if item is None:
                continue
            for module in cam.modules:
                if not module.primary and self.degraded:
                    cam.extra_turn += 1
                    if cam.extra_turn % self.degrade_every:
                        self.skipped_secondary += 1
                        continue
                t0 = self.clock()
                result = module.infer(item.frame)
                self._busy += self.clock() - t0
                self.on_result(cam.name, module.name, item, result)
                ran += 1
        self.processed += ran
        self._close_window()
        return ran

    def _close_window(self) -> None:
        now = self.clock()
        span = now - self._window_start
        if span < self.window_s:
            return
        self.last_utilisation = self._busy / span if span > 0 else 0.0
        if self.last_utilisation > self.busy_threshold:
            self._streak += 1
            if self._streak >= self.busy_streak:
                self.degraded = True
        else:
            self._streak = 0
            self.degraded = False
        self._window_start, self._busy = now, 0.0

    def run(self, stop: threading.Event, idle_sleep_s: float = 0.005) -> None:
        while not stop.is_set():
            if self.step() == 0:
                time.sleep(idle_sleep_s)


def estimate_load(cameras: Iterable[tuple[float, Iterable[float]]]) -> float:
    """Projected share of one inference thread.

    Each camera is (fps, [per-frame inference ms of each module]); the result is
    sum(fps x seconds per frame), e.g. 16 cameras x 2 fps x 13 ms = 0.416.
    """
    return sum(fps * sum(ms) / 1000.0 for fps, ms in cameras)


def admit(current_load: float, added_load: float, warn_at: float = 0.60, reject_at: float = 0.70) -> str:
    """'ok', 'warn' or 'reject' for adding a camera with `added_load`."""
    projected = current_load + added_load
    if projected >= reject_at:
        return "reject"
    if projected >= warn_at:
        return "warn"
    return "ok"
