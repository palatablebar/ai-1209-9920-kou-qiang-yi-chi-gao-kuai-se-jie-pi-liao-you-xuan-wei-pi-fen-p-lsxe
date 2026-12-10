from __future__ import annotations

import json
import threading
import unittest
from urllib.request import urlopen

from zirconia_puck_align.arch_case_loader import build_synthetic_arch_batch
from zirconia_puck_align.cli import run_cli
from zirconia_puck_align.coordinator import DentalPuckCoordinator
from zirconia_puck_align.http_api import DentalHttpRouter, create_http_server


class TestCliAndHttpApi(unittest.TestCase):
    def setUp(self) -> None:
        self.coordinator = DentalPuckCoordinator(":memory:")
        self.router = DentalHttpRouter(self.coordinator)

    def tearDown(self) -> None:
        self.coordinator.close()

    def test_cli_demo_bench_and_fault_replay_subcommands(self) -> None:
        code_demo, payload_demo = run_cli(["demo"])
        self.assertEqual(code_demo, 0)
        assert payload_demo is not None
        self.assertTrue(payload_demo["parity_all_passed"])
        self.assertEqual(payload_demo["active_rule_version"], "vita-v1")

        code_bench, payload_bench = run_cli(["bench", "--items", "160", "--batches", "4"])
        self.assertEqual(code_bench, 0)
        assert payload_bench is not None
        self.assertEqual(payload_bench["total_items"], 160)

        code_fault, payload_fault = run_cli(["fault-replay", "--seed", "19"])
        self.assertEqual(code_fault, 0)
        assert payload_fault is not None
        self.assertTrue(payload_fault["all_passed"])

    def test_http_healthz_routes_and_404(self) -> None:
        st_h, body_h = self.router.dispatch("GET", "/healthz")
        self.assertEqual(st_h, 200)
        self.assertEqual(body_h["status"], "ok")
        self.assertEqual(body_h["active_rule_version"], "vita-v1")

        st_r, body_r = self.router.dispatch("GET", "/routes")
        self.assertEqual(st_r, 200)
        paths = {r["path"] for r in body_r["routes"]}
        self.assertIn("/api/v1/dental/pucks", paths)
        self.assertIn("/api/v1/dental/rollback", paths)

        st_404, body_404 = self.router.dispatch("GET", "/api/v1/dental/unknown")
        self.assertEqual(st_404, 404)
        self.assertEqual(body_404["error"], "not_found")

    def test_http_post_pucks_state_and_audit_workflow(self) -> None:
        batch = build_synthetic_arch_batch(batch_id="http-b1", count=12, seed=9)
        req_body = json.dumps(
            {
                "batch_id": batch.batch_id,
                "commit_key": batch.commit_key,
                "shard_id": batch.shard_id,
                "watermark_ts": batch.watermark_ts,
                "candidates": [c.to_dict() for c in batch.candidates],
            }
        ).encode("utf-8")
        st_post, res_post = self.router.dispatch("POST", "/api/v1/dental/pucks", req_body)
        self.assertEqual(st_post, 200)
        self.assertFalse(res_post["replayed"])
        self.assertEqual(res_post["masked_count"], 2)
        self.assertEqual(res_post["future_fenced_count"], 1)

        st_dup, res_dup = self.router.dispatch("POST", "/api/v1/dental/pucks", req_body)
        self.assertEqual(st_dup, 200)
        self.assertTrue(res_dup["replayed"])

        st_state, res_state = self.router.dispatch("GET", "/api/v1/dental/state")
        self.assertEqual(st_state, 200)
        self.assertEqual(res_state["fold_digest"], res_post["fold_digest"])

        st_audit, res_audit = self.router.dispatch("GET", "/api/v1/dental/audit?limit=10")
        self.assertEqual(st_audit, 200)
        self.assertEqual(res_audit["total_commits"], 1)

    def test_http_rollback_propagates_version_and_discards_pending_micro_batch(self) -> None:
        batch = build_synthetic_arch_batch(batch_id="stage-b1", count=9, seed=3, include_anomalies=False)
        req_stage = json.dumps(
            {
                "batch_id": batch.batch_id,
                "commit_key": "ck-stage-1",
                "watermark_ts": batch.watermark_ts,
                "commit_grad_step": False,
                "candidates": [c.to_dict() for c in batch.candidates],
            }
        ).encode("utf-8")
        st1, res1 = self.router.dispatch("POST", "/api/v1/dental/pucks", req_stage)
        self.assertEqual(st1, 200)
        self.assertEqual(res1["pending_micro_batches"], 1)

        rb_body = json.dumps({"target_version": "vita-v2", "expected_lock_seq": res1["lock_seq"]}).encode("utf-8")
        st_rb, res_rb = self.router.dispatch("POST", "/api/v1/dental/rollback", rb_body)
        self.assertEqual(st_rb, 200)
        self.assertEqual(res_rb["active_version"], "vita-v2")
        self.assertEqual(res_rb["discarded_stale_batches"], 1)

    def test_http_optimistic_lock_conflict_returns_409(self) -> None:
        rb_bad = json.dumps({"target_version": "vita-v2", "expected_lock_seq": 999}).encode("utf-8")
        st, body = self.router.dispatch("POST", "/api/v1/dental/rollback", rb_bad)
        self.assertEqual(st, 409)
        self.assertEqual(body["error"], "optimistic_lock_conflict")

    def test_http_bad_payload_returns_400(self) -> None:
        st1, _ = self.router.dispatch("POST", "/api/v1/dental/pucks", b"{not-json")
        st2, _ = self.router.dispatch("POST", "/api/v1/dental/pucks", b'{"candidates": "bad"}')
        st3, _ = self.router.dispatch("POST", "/api/v1/dental/rollback", b"{}")
        self.assertEqual(st1, 400)
        self.assertEqual(st2, 400)
        self.assertEqual(st3, 400)

    def test_ephemeral_localhost_http_server_smoke(self) -> None:
        server = create_http_server("127.0.0.1", 0, self.coordinator)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
