"""Deterministic FIFO admission lock used to serialize batch accounting.

A plain :class:`threading.Lock` grants release to whichever thread the OS schedules
next, so concurrent batch submissions can settle in an arbitrary order. This lock
hands the critical section to waiters strictly in request-arrival (ticket) order,
which makes concurrent posting produce exactly the same weights and residuals as
posting the same batches one at a time in receipt order.
"""

from __future__ import annotations

import threading
from collections import deque


class FifoTicketLock:
    """Reentrant FIFO mutex: waiters enter in the order they called ``acquire``."""

    def __init__(self) -> None:
        self._cond = threading.Condition(threading.Lock())
        self._owner: int | None = None
        self._depth = 0
        self._waiters: deque[int] = deque()
        self._counter = 0

    def acquire(self) -> None:
        ident = threading.get_ident()
        with self._cond:
            if self._owner == ident:
                self._depth += 1
                return
            ticket = self._counter
            self._counter += 1
            self._waiters.append(ticket)
            while self._owner is not None or self._waiters[0] != ticket:
                self._cond.wait()
            self._waiters.popleft()
            self._owner = ident
            self._depth = 1

    def release(self) -> None:
        ident = threading.get_ident()
        with self._cond:
            if self._owner != ident:
                raise RuntimeError("release() called by a thread that does not hold the lock")
            self._depth -= 1
            if self._depth == 0:
                self._owner = None
                self._cond.notify_all()

    def __enter__(self) -> "FifoTicketLock":
        self.acquire()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()
