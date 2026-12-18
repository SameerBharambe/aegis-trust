"""Separate online and offline admission lanes so batch jobs cannot starve chat traffic."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager

LANES = ("online", "offline")


class LaneBusyError(RuntimeError):
    """Raised when a non-blocking lane slot is not available."""


class LaneController:
    """Independent bounded semaphores for interactive online and heavy offline work."""

    def __init__(self, online_limit: int = 8, offline_limit: int = 2) -> None:
        self._limits = {
            "online": max(1, int(online_limit)),
            "offline": max(1, int(offline_limit)),
        }
        self._gates = {
            "online": threading.BoundedSemaphore(self._limits["online"]),
            "offline": threading.BoundedSemaphore(self._limits["offline"]),
        }
        self._active = {"online": 0, "offline": 0}
        self._lock = threading.Lock()

    @staticmethod
    def _validate(lane: str) -> str:
        if lane not in LANES:
            raise ValueError(f"unknown lane {lane!r}; expected one of {LANES}")
        return lane

    def acquire(self, lane: str, blocking: bool = False) -> bool:
        lane = self._validate(lane)
        acquired = self._gates[lane].acquire(blocking=blocking)
        if acquired:
            with self._lock:
                self._active[lane] += 1
        return acquired

    def release(self, lane: str) -> None:
        lane = self._validate(lane)
        with self._lock:
            if self._active[lane] > 0:
                self._active[lane] -= 1
        self._gates[lane].release()

    @contextmanager
    def slot(self, lane: str, blocking: bool = False) -> Iterator[None]:
        lane = self._validate(lane)
        if not self.acquire(lane, blocking=blocking):
            raise LaneBusyError(f"{lane} lane is busy")
        try:
            yield
        finally:
            self.release(lane)

    def stats(self) -> dict[str, dict[str, int]]:
        with self._lock:
            return {
                lane: {
                    "limit": self._limits[lane],
                    "active": self._active[lane],
                    "available": max(0, self._limits[lane] - self._active[lane]),
                }
                for lane in LANES
            }


__all__ = ["LANES", "LaneBusyError", "LaneController"]
