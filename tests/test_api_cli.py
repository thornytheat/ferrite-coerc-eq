"""Integration tests for HTTP API routes, live server smoke, and CLI subcommands."""

from __future__ import annotations

import json
import threading
import unittest
import urllib.request

from ferrite_coerc_eq.cli import run_cli
from ferrite_coerc_eq.flux_replay.service import generate_kiln_lots
from ferrite_coerc_eq.http_api import REGISTERED_ROUTES, FerriteApiRouter, create_http_server
from ferrite_coerc_eq.pipeline import FerriteCoercivityPipeline


class TestApiAndCli(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = FerriteCoercivityPipeline(":memory:")
        self.router = FerriteApiRouter(self.pipeline)
        self.sample_dicts = [r.to_dict() for r in generate_kiln_lots(20, seed=303, include_edge_cases=True)]

    def tearDown(self) -> None:
        self.pipeline.close()

    def test_healthz_and_routes_endpoints(self) -> None:
        st_h, body_h = self.router.dispatch("GET", "/healthz")
        st_r, body_r = self.router.dispatch("GET", "/routes")
        self.assertEqual(st_h, 200)
        self.assertEqual(body_h["status"], "ok")
        self.assertEqual(st_r, 200)
        self.assertEqual(tuple(body_r["routes"]), REGISTERED_ROUTES)

    def test_align_idempotency_and_optimistic_lock_conflict(self) -> None:
        req = json.dumps({"batch_key": "api-lot-1", "chunk_size": 5, "records": self.sample_dicts}).encode("utf-8")
        st1, b1 = self.router.dispatch("POST", "/ferrite/calcine/align", req)
        self.assertEqual(st1, 200)
        self.assertFalse(b1["idempotent_replay"])
        self.assertEqual(b1["checkpoint"]["revision"], 1)

        rev_req = json.dumps({"batch_key": "api-lot-1", "chunk_size": 3, "records": list(reversed(self.sample_dicts))}).encode("utf-8")
        st2, b2 = self.router.dispatch("POST", "/ferrite/calcine/align", rev_req)
        self.assertEqual(st2, 200)
        self.assertTrue(b2["idempotent_replay"])

        stale_req = json.dumps({"batch_key": "api-lot-2", "expected_revision": 0, "records": self.sample_dicts}).encode("utf-8")
        st3, _ = self.router.dispatch("POST", "/ferrite/calcine/align", stale_req)
        self.assertEqual(st3, 409)

    def test_checkpoints_and_retract_shard_endpoints(self) -> None:
        req = json.dumps({"batch_key": "api-lot-r1", "records": self.sample_dicts[:10]}).encode("utf-8")
        self.router.dispatch("POST", "/ferrite/calcine/align", req)

        st_c, body_c = self.router.dispatch("GET", "/ferrite/checkpoints?limit=5")
        self.assertEqual(st_c, 200)
        self.assertEqual(len(body_c["receipts"]), 1)

        st_rb, body_rb = self.router.dispatch("POST", "/ferrite/shards/retract", json.dumps({"batch_key": "api-lot-r1", "reason": "retest"}).encode("utf-8"))
        self.assertEqual(st_rb, 200)
        self.assertEqual(body_rb["checkpoint"]["accum_samples"], 0)

        st_404, _ = self.router.dispatch("POST", "/ferrite/shards/retract", json.dumps({"batch_key": "nonexistent"}).encode("utf-8"))
        self.assertEqual(st_404, 404)

    def test_rules_endpoint_activates_new_rule_and_clears_state(self) -> None:
        req = json.dumps({"batch_key": "api-lot-pre", "records": self.sample_dicts[:8]}).encode("utf-8")
        self.router.dispatch("POST", "/ferrite/calcine/align", req)

        rule_body = json.dumps({"rule_version": "kiln-rule-2026.09", "learning_rate": 0.06, "ridge_lambda": 0.025}).encode("utf-8")
        st, body = self.router.dispatch("POST", "/ferrite/rules", rule_body)
        self.assertEqual(st, 200)
        self.assertEqual(body["rule"]["rule_version"], "kiln-rule-2026.09")
        self.assertEqual(body["checkpoint"]["accum_samples"], 0)

    def test_live_threading_http_server_smoke(self) -> None:
        server = create_http_server("127.0.0.1", 0, self.pipeline)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_cli_demo_bench_and_fault_replay(self) -> None:
        c_demo, d_demo = run_cli(["demo"])
        self.assertEqual(c_demo, 0)
        self.assertTrue(d_demo["five_mode_equivalent"])
        self.assertTrue(d_demo["retract_weights_match_lot1"])

        c_bench, d_bench = run_cli(["bench", "--lots", "80", "--chunk-size", "16"])
        self.assertEqual(c_bench, 0)
        self.assertGreater(d_bench["throughput_lots_per_sec"], 0.0)
        self.assertGreater(d_bench["peak_kb"], 0.0)

        c_fault, d_fault = run_cli(["fault-replay"])
        self.assertEqual(c_fault, 0)
        self.assertTrue(d_fault["all_passed"])


if __name__ == "__main__":
    unittest.main()
