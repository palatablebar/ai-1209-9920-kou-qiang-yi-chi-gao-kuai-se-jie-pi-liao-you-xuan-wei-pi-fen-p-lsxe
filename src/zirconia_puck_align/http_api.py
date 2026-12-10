from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any
from urllib.parse import parse_qs, urlparse

from .arch_case_loader import ArchCaseBatch, PuckCandidate
from .coordinator import DentalPuckCoordinator
from .dental_ckpt_ledger import OptimisticLockError

REGISTERED_ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "description": "Service health and active shade rule"},
    {"method": "GET", "path": "/routes", "description": "Registered HTTP API route table"},
    {"method": "POST", "path": "/api/v1/dental/pucks", "description": "Ingest and align candidate puck batch"},
    {"method": "GET", "path": "/api/v1/dental/state", "description": "Query active weights, watermark, and digest"},
    {"method": "GET", "path": "/api/v1/dental/audit", "description": "Query commits, retractions, and rule versions"},
    {"method": "POST", "path": "/api/v1/dental/rollback", "description": "Rollback or switch active shade rule version"},
)


class DentalHttpRouter:
    """Pure-stdlib JSON router supporting both direct in-process testing and ThreadingHTTPServer."""

    def __init__(self, coordinator: DentalPuckCoordinator) -> None:
        self._coordinator = coordinator

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body: bytes = b"",
    ) -> tuple[int, dict[str, Any]]:
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        upper_method = method.upper()

        if upper_method == "GET" and path == "/healthz":
            state = self._coordinator.get_state()
            return 200, {
                "status": "ok",
                "service": "zirconia_puck_align",
                "active_rule_version": state["active_rule"]["version_id"],
                "lock_seq": state["active_rule"]["lock_seq"],
            }

        if upper_method == "GET" and path == "/routes":
            return 200, {"routes": list(REGISTERED_ROUTES)}

        if upper_method == "GET" and path == "/api/v1/dental/state":
            return 200, self._coordinator.get_state()

        if upper_method == "GET" and path == "/api/v1/dental/audit":
            limit_raw = query.get("limit", ["25"])[0]
            try:
                limit = max(1, min(200, int(limit_raw)))
            except ValueError:
                return 400, {"error": "invalid_query", "detail": "limit must be an integer"}
            return 200, self._coordinator.get_audit(limit=limit)

        if upper_method == "POST" and path == "/api/v1/dental/pucks":
            return self._handle_post_pucks(body)

        if upper_method == "POST" and path == "/api/v1/dental/rollback":
            return self._handle_post_rollback(body)

        return 404, {"error": "not_found", "path": path, "method": upper_method}

    def _parse_json_body(self, body: bytes) -> tuple[dict[str, Any] | None, tuple[int, dict[str, Any]] | None]:
        if not body:
            return None, (400, {"error": "empty_body", "detail": "JSON payload is required"})
        try:
            decoded = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return None, (400, {"error": "invalid_json", "detail": str(exc)})
        if not isinstance(decoded, dict):
            return None, (400, {"error": "invalid_payload", "detail": "JSON root must be an object"})
        return decoded, None

    def _handle_post_pucks(self, body: bytes) -> tuple[int, dict[str, Any]]:
        payload, err = self._parse_json_body(body)
        if err is not None or payload is None:
            return err  # type: ignore[return-value]

        raw_candidates = payload.get("candidates")
        if not isinstance(raw_candidates, list):
            return 400, {"error": "invalid_payload", "detail": "candidates must be a list"}
        try:
            candidates = tuple(PuckCandidate.from_dict(item) for item in raw_candidates)
            batch_id = str(payload.get("batch_id", "api-batch"))
            commit_key = str(payload.get("commit_key", f"ck-{batch_id}"))
            shard_id = str(payload.get("shard_id", "api-s0"))
            watermark_ts = int(payload.get("watermark_ts", 1735600000))
            expected_lock = payload.get("expected_lock_seq")
            lock_seq = int(expected_lock) if expected_lock is not None else None
            commit_grad = bool(payload.get("commit_grad_step", True))
        except (KeyError, TypeError, ValueError) as exc:
            return 400, {"error": "validation_error", "detail": str(exc)}

        batch = ArchCaseBatch(
            batch_id=batch_id,
            commit_key=commit_key,
            shard_id=shard_id,
            watermark_ts=watermark_ts,
            candidates=candidates,
        )
        try:
            result = self._coordinator.ingest_batch(
                batch=batch,
                expected_lock_seq=lock_seq,
                commit_grad_step=commit_grad,
            )
            return 200, result
        except OptimisticLockError as exc:
            return 409, {"error": "optimistic_lock_conflict", "detail": str(exc)}
        except ValueError as exc:
            return 400, {"error": "domain_error", "detail": str(exc)}

    def _handle_post_rollback(self, body: bytes) -> tuple[int, dict[str, Any]]:
        payload, err = self._parse_json_body(body)
        if err is not None or payload is None:
            return err  # type: ignore[return-value]

        target_version = payload.get("target_version")
        if not isinstance(target_version, str) or not target_version.strip():
            return 400, {"error": "validation_error", "detail": "target_version is required"}
        expected_lock = payload.get("expected_lock_seq")
        try:
            lock_seq = int(expected_lock) if expected_lock is not None else None
        except (TypeError, ValueError) as exc:
            return 400, {"error": "validation_error", "detail": str(exc)}

        try:
            result = self._coordinator.rollback_rule_version(
                target_version=target_version.strip(),
                expected_lock_seq=lock_seq,
            )
            return 200, result
        except OptimisticLockError as exc:
            return 409, {"error": "optimistic_lock_conflict", "detail": str(exc)}
        except KeyError as exc:
            return 404, {"error": "unknown_version", "detail": str(exc)}


def create_http_server(
    host: str,
    port: int,
    coordinator: DentalPuckCoordinator,
) -> ThreadingHTTPServer:
    router = DentalHttpRouter(coordinator)

    class _Handler(BaseHTTPRequestHandler):
        def _respond(self, status: int, data: dict[str, Any]) -> None:
            encoded = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:  # noqa: N802
            status, data = router.dispatch("GET", self.path)
            self._respond(status, data)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b""
            status, data = router.dispatch("POST", self.path, raw)
            self._respond(status, data)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    return ThreadingHTTPServer((host, port), _Handler)
