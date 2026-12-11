"""Unit tests for the deterministic FIFO admission lock."""

from __future__ import annotations

import threading
import time
import unittest

from ferrite_coerc_eq.ferrite_ckpt.ordering import FifoTicketLock


class TestFifoTicketLock(unittest.TestCase):
    def test_admits_waiters_in_arrival_order(self) -> None:
        lock = FifoTicketLock()
        order: list[str] = []
        first_holds = threading.Event()
        release_first = threading.Event()

        def first() -> None:
            with lock:
                order.append("first")
                first_holds.set()
                release_first.wait()
                time.sleep(0.01)

        def second() -> None:
            with lock:
                order.append("second")

        t1 = threading.Thread(target=first)
        t2 = threading.Thread(target=second)
        t1.start()
        self.assertTrue(first_holds.wait(timeout=2))
        t2.start()
        time.sleep(0.05)  # second is now queued behind the still-running first
        release_first.set()
        t1.join(timeout=2)
        t2.join(timeout=2)
        self.assertEqual(order, ["first", "second"])

    def test_reentrant_for_same_owner(self) -> None:
        lock = FifoTicketLock()
        with lock:
            with lock:
                pass  # same owner re-enters without blocking
        # Lock is released afterwards and can be re-acquired.
        with lock:
            pass

    def test_release_without_ownership_raises(self) -> None:
        lock = FifoTicketLock()
        with self.assertRaises(RuntimeError):
            lock.release()

    def test_concurrent_mutual_exclusion(self) -> None:
        lock = FifoTicketLock()
        inside = {"active": 0, "max_active": 0}
        guard = threading.Lock()

        def worker() -> None:
            with lock:
                with guard:
                    inside["active"] += 1
                    inside["max_active"] = max(inside["max_active"], inside["active"])
                time.sleep(0.005)
                with guard:
                    inside["active"] -= 1

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5)
        self.assertEqual(inside["max_active"], 1)
        self.assertEqual(inside["active"], 0)


if __name__ == "__main__":
    unittest.main()
