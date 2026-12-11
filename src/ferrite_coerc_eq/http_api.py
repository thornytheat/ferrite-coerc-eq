"""Standard-library HTTP API using http.server.ThreadingHTTPServer."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from ferrite_coerc_eq.ferrite_ckpt.contracts import (
    IdempotencyConflictError,
    LotNotFoundError,
    RevisionConflictError,
    RuleVersionConflictError,
)
from ferrite_coerc_eq.pipeline import FerriteCoercivityPipeline

REGISTERED_ROUTES: tuple[str, ...] = (
    "GET /healthz",
    "GET /routes",
    "POST /ferrite/calcine/align",
    "GET /ferrite/checkpoints",
    "POST /ferrite/shards/retract",
    "POST /ferrite/rules",
)


class FerriteApiRouter:
    """Stateless HTTP request dispatcher backed by FerriteCoercivityPipeline."""

    def __init__(self, pipeline: FerriteCoercivityPipeline) -> None:
        self._pipeline = pipeline

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body: bytes = b"",
    ) -> tuple[int, dict[str, Any]]:
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        verb = method.upper()

        try:
            if verb == "GET" and path == "/healthz":
                return HTTPStatus.OK, self._pipeline.health_status()

            if verb == "GET" and path == "/routes":
                return HTTPStatus.OK, {"routes": list(REGISTERED_ROUTES)}

            if verb == "GET" and path == "/ferrite/checkpoints":
                limit_vals = query.get("limit", ["20"])
                limit = max(1, min(200, int(limit_vals[0])))
                return HTTPStatus.OK, self._pipeline.inspect_checkpoints(limit=limit)

            if verb == "POST" and path == "/ferrite/calcine/align":
                payload = self._decode_json(body)
                if "records" not in payload or not isinstance(payload["records"], list):
                    return HTTPStatus.BAD_REQUEST, {"error": "records must be a JSON array"}
                result = self._pipeline.align_batch(
                    batch_key=str(payload.get("batch_key", "")),
                    raw_records=payload["records"],
                    chunk_size=int(payload.get("chunk_size", 16)),
                    cutoff_ts=int(payload["cutoff_ts"]) if payload.get("cutoff_ts") is not None else None,
                    window_start_ts=(
                        int(payload["window_start_ts"]) if payload.get("window_start_ts") is not None else None
                    ),
                    expected_revision=(
                        int(payload["expected_revision"]) if payload.get("expected_revision") is not None else None
                    ),
                    pad_tail=bool(payload.get("pad_tail", False)),
                )
                return HTTPStatus.OK, result

            if verb == "POST" and path == "/ferrite/shards/retract":
                payload = self._decode_json(body)
                batch_key = str(payload.get("batch_key", "")).strip()
                if not batch_key:
                    return HTTPStatus.BAD_REQUEST, {"error": "batch_key is required"}
                reason = str(payload.get("reason", "late_kiln_lot_retraction"))
                return HTTPStatus.OK, self._pipeline.retract_shard(batch_key, reason=reason)

            if verb == "POST" and path == "/ferrite/rules":
                payload = self._decode_json(body)
                return HTTPStatus.OK, self._pipeline.activate_rule(payload)

            return HTTPStatus.NOT_FOUND, {"error": f"Route not found: {verb} {path}"}

        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": str(exc)}
        except (RevisionConflictError, IdempotencyConflictError, RuleVersionConflictError) as exc:
            return HTTPStatus.CONFLICT, {"error": str(exc)}
        except LotNotFoundError as exc:
            return HTTPStatus.NOT_FOUND, {"error": str(exc)}

    def _decode_json(self, body: bytes) -> dict[str, Any]:
        if not body:
            raise ValueError("Request body must be a JSON object")
        decoded = json.loads(body.decode("utf-8"))
        if not isinstance(decoded, dict):
            raise ValueError("Request body must be a JSON object")
        return decoded


def create_http_server(
    host: str,
    port: int,
    pipeline: FerriteCoercivityPipeline,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer wired to FerriteApiRouter."""
    router = FerriteApiRouter(pipeline)

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            status, payload = router.dispatch("GET", self.path)
            self._write_json(status, payload)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b""
            status, payload = router.dispatch("POST", self.path, raw)
            self._write_json(status, payload)

        def _write_json(self, status: int, payload: dict[str, Any]) -> None:
            encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
            self.send_response(int(status))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    return ThreadingHTTPServer((host, port), _Handler)
