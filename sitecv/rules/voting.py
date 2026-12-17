"""Temporal voting: alert only when a condition holds in k of the last n frames.

A single frame is noisy (motion blur, occlusion, a worker turning around).
Requiring, say, 6 of the last 10 frames filters one-frame flickers, and a
cooldown keeps the same hazard from flooding the alarm channel.
"""
from __future__ import annotations

from collections import deque
from typing import Hashable


class Voter:
    """k-of-n voting with cooldown, one sliding window per key."""

    def __init__(self) -> None:
        self._windows: dict[Hashable, deque] = {}
        self._last_fire: dict[Hashable, float] = {}

    def update(self, key: Hashable, hit: bool, k: int, n: int, now: float, cooldown_s: float) -> bool:
        """Record this frame's result and return True if an alert should fire now."""
        window = self._windows.get(key)
        if window is None or window.maxlen != n:
            window = deque(maxlen=n)
            self._windows[key] = window
        window.append(bool(hit))
        if not hit or sum(window) < k:
            return False
        last = self._last_fire.get(key)
        if last is not None and now - last < cooldown_s:
            return False
        self._last_fire[key] = now
        return True

    def votes(self, key: Hashable) -> tuple[int, int]:
        window = self._windows.get(key)
        return (sum(window), len(window)) if window else (0, 0)

    def reset(self, key: Hashable | None = None) -> None:
        if key is None:
            self._windows.clear()
            self._last_fire.clear()
        else:
            self._windows.pop(key, None)
            self._last_fire.pop(key, None)
