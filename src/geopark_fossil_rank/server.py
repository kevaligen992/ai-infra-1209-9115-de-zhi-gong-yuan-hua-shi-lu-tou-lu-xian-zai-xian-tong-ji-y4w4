"""Standard-library ThreadingHTTPServer JSON API and pure-Python request dispatcher."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Mapping
from urllib.parse import parse_qs, urlparse

from .fossil_rank_journal.contracts import JournalTamperError
from .geologist_pref_prep.contracts import LeaderPrepError
from .geopark_policy_vault.contracts import (
    PolicyConflictError,
    PolicyNotFoundError,
    PolicyValidationError,
)
from .litho_div_mix.contracts import LithoDivError
from .outcrop_match_ranker.contracts import OutcropRankerError
from .pipeline import GeoparkRankingPipeline
from .rockfall_win_rerank.contracts import RockfallRerankError
from .stratum_ranking_eval.contracts import StratumEvalError
from .stratum_welford_norm.contracts import StratumNormError


ROUTE_CATALOG: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Service health and active policy hash"},
    {"method": "GET", "path": "/api/v1/geopark/routes", "summary": "List available JSON API endpoints"},
    {"method": "POST", "path": "/api/v1/geopark/expeditions/rank", "summary": "Rank fossil outcrop itinerary"},
    {"method": "GET", "path": "/api/v1/geopark/policy/current", "summary": "Inspect active policy and caches"},
    {"method": "POST", "path": "/api/v1/geopark/policy/publish", "summary": "Publish policy with expected_version"},
    {"method": "POST", "path": "/api/v1/geopark/policy/rollback", "summary": "Roll back policy to target_version"},
    {"method": "GET", "path": "/api/v1/geopark/journal/verify", "summary": "Verify SHA-256 journal integrity"},
    {"method": "POST", "path": "/api/v1/geopark/journal/export", "summary": "Atomically export ranking journal JSON"},
    {"method": "POST", "path": "/api/v1/geopark/eval/run", "summary": "Run offline NDCG/MRR/ILD/closure eval"},
)


class GeoparkHTTPApp:
    """In-process JSON router backing both ThreadingHTTPServer and direct unit tests."""

    def __init__(
        self,
        db_path: str | os.PathLike[str] | None = None,
        config_dir: str | os.PathLike[str] | None = None,
    ) -> None:
        self.pipeline = GeoparkRankingPipeline(db_path=db_path, config_dir=config_dir)

    def dispatch(
        self,
        method: str,
        raw_path: str,
        payload: Mapping[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Route an HTTP method and path cleanly to the underlying ranking pipeline."""
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query_params = {k: v[0] for k, v in parse_qs(parsed.query).items() if v}
        verb = method.upper()
        body = dict(payload or {})

        try:
            if verb == "GET" and path == "/healthz":
                active = self.pipeline.vault.get_active_policy()
                return 200, {
                    "status": "ok",
                    "service": "geopark-fossil-rank",
                    "active_version": active.version_num,
                    "config_hash": active.config_hash,
                    "db_fallback_active": self.pipeline.db_status["fallback_active"],
                }

            if verb == "GET" and path in {"/routes", "/api/v1/geopark/routes"}:
                return 200, {"routes": list(ROUTE_CATALOG)}

            if verb == "GET" and path == "/api/v1/geopark/policy/current":
                return 200, self.pipeline.get_active_policy_status()

            if verb == "POST" and path == "/api/v1/geopark/expeditions/rank":
                req_obj = body.get("query", body)
                outcrops = body.get("outcrops")
                closures = body.get("closures")
                record_journal = bool(body.get("record_journal", True))
                result = self.pipeline.rank_expedition(
                    req_obj,
                    outcrops=outcrops,
                    extra_closures=closures,
                    record_journal=record_journal,
                )
                return 200, result

            if verb == "POST" and path == "/api/v1/geopark/policy/publish":
                if "expected_version" not in body or "payload" not in body:
                    return 400, {"error": "VALIDATION_ERROR", "detail": "expected_version and payload are required."}
                res = self.pipeline.publish_policy(
                    expected_version=int(body["expected_version"]),
                    payload=body["payload"],
                    author=str(body.get("author", "api_operator")),
                    change_note=str(body.get("change_note", "api_publish")),
                )
                return 200, res

            if verb == "POST" and path == "/api/v1/geopark/policy/rollback":
                if "expected_version" not in body or "target_version" not in body:
                    return 400, {"error": "VALIDATION_ERROR", "detail": "expected_version and target_version are required."}
                res = self.pipeline.rollback_policy(
                    expected_version=int(body["expected_version"]),
                    target_version=int(body["target_version"]),
                    author=str(body.get("author", "api_operator")),
                    reason=str(body.get("reason", "api_rollback")),
                )
                return 200, res

            if verb == "GET" and path == "/api/v1/geopark/journal/verify":
                use_cache = query_params.get("cached", "").lower() == "true"
                report = self.pipeline.journal.verify_chain(use_cache=use_cache)
                return 200, asdict(report)

            if verb == "POST" and path == "/api/v1/geopark/journal/export":
                dest = str(body.get("destination_path", "")).strip()
                if not dest:
                    return 400, {"error": "VALIDATION_ERROR", "detail": "destination_path is required."}
                receipt = self.pipeline.journal.export_atomic_json(dest)
                return 200, asdict(receipt)

            if verb == "POST" and path == "/api/v1/geopark/eval/run":
                report = self.pipeline.evaluate_benchmark(body)
                return 200, report

            return 404, {"error": "NOT_FOUND", "detail": f"No route matches {verb} {path}"}
        except PolicyConflictError as exc:
            return 409, {"error": "POLICY_VERSION_CONFLICT", "detail": str(exc)}
        except PolicyNotFoundError as exc:
            return 404, {"error": "POLICY_NOT_FOUND", "detail": str(exc)}
        except JournalTamperError as exc:
            return 422, {"error": "JOURNAL_TAMPER_DETECTED", "detail": str(exc)}
        except (
            LeaderPrepError,
            StratumNormError,
            OutcropRankerError,
            LithoDivError,
            RockfallRerankError,
            PolicyValidationError,
            StratumEvalError,
            TypeError,
            ValueError,
        ) as exc:
            return 400, {"error": "BAD_REQUEST", "detail": str(exc)}

    def close(self) -> None:
        """Close backing pipeline resources."""
        self.pipeline.close()


def create_app(
    db_path: str | os.PathLike[str] | None = None,
    config_dir: str | os.PathLike[str] | None = None,
) -> GeoparkHTTPApp:
    """Factory creating an in-process GeoparkHTTPApp instance."""
    return GeoparkHTTPApp(db_path=db_path, config_dir=config_dir)


def make_handler_class(app: GeoparkHTTPApp) -> type[BaseHTTPRequestHandler]:
    """Create a ThreadingHTTPServer handler bound to the provided GeoparkHTTPApp."""

    class GeoparkRequestHandler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, body: dict[str, Any]) -> None:
            encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:
            status_code, resp = app.dispatch("GET", self.path)
            self._send_json(status_code, resp)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(raw.decode("utf-8")) if raw.strip() else {}
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": "INVALID_JSON", "detail": str(exc)})
                return
            if not isinstance(payload, dict):
                self._send_json(400, {"error": "INVALID_JSON", "detail": "JSON body must be an object."})
                return
            status_code, resp = app.dispatch("POST", self.path, payload=payload)
            self._send_json(status_code, resp)

        def log_message(self, format: str, *args: Any) -> None:
            return

    return GeoparkRequestHandler


def main(argv: list[str] | None = None) -> int:
    """Run ThreadingHTTPServer serving the geopark fossil outcrop ranking JSON API."""
    parser = argparse.ArgumentParser(description="Geopark Fossil Outcrop Ranking HTTP JSON Server")
    parser.add_argument("--host", default=os.environ.get("GEOPARK_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("GEOPARK_PORT", "8000")))
    parser.add_argument("--db", default=os.environ.get("GEOPARK_DB_PATH", ":memory:"))
    parser.add_argument("--config-dir", default=os.environ.get("GEOPARK_CONFIG_DIR"))
    args = parser.parse_args(argv)

    app = create_app(db_path=args.db, config_dir=args.config_dir)
    server = ThreadingHTTPServer((args.host, args.port), make_handler_class(app))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        app.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
