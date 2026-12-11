"""Command-line interface for demo, benchmark, fault-replay, and HTTP server."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Sequence

from ferrite_coerc_eq.flux_replay.service import FluxReplayService
from ferrite_coerc_eq.http_api import create_http_server
from ferrite_coerc_eq.magnet_gate.service import load_gate_policy
from ferrite_coerc_eq.oxide_norm.service import load_default_rule
from ferrite_coerc_eq.pipeline import FerriteCoercivityPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ferrite_coerc_eq",
        description="Ferrite rotary kiln coercivity shard aggregation and alignment CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run multi-zone kiln alignment demonstration")
    p_demo.add_argument("--db", default=":memory:", help="SQLite checkpoint path (default :memory:)")

    p_bench = sub.add_parser("bench", help="Run linear throughput, P95 latency, and memory benchmark")
    p_bench.add_argument("--lots", type=int, default=600, help="Number of kiln boat records")
    p_bench.add_argument("--chunk-size", type=int, default=32, help="Microbatch chunk size")
    p_bench.add_argument("--seed", type=int, default=1415, help="Deterministic RNG seed")

    sub.add_parser("fault-replay", help="Run adversarial equivalence, boundary, and rollback replay")

    p_serve = sub.add_parser("serve", help="Start HTTP API server")
    p_serve.add_argument("--host", default="0.0.0.0", help="Bind host address")
    p_serve.add_argument("--port", type=int, default=8080, help="Bind port")
    p_serve.add_argument(
        "--db",
        default=os.environ.get("FERRITE_DB_PATH", "data/ferrite_coerc.db"),
        help="SQLite WAL database path",
    )
    return parser


def run_cli(argv: Sequence[str] | None = None) -> tuple[int, dict]:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "demo":
        pipe = FerriteCoercivityPipeline(db_path=args.db)
        try:
            result = pipe.run_demo()
        finally:
            pipe.close()
        return 0, result

    if args.command == "bench":
        replay = FluxReplayService()
        rule = load_default_rule()
        policy = load_gate_policy()
        metrics = replay.run_linear_benchmark(
            lots=max(1, args.lots),
            chunk_size=max(1, args.chunk_size),
            rule=rule,
            policy=policy,
            seed=args.seed,
        )
        return 0, metrics.to_dict()

    if args.command == "fault-replay":
        pipe = FerriteCoercivityPipeline(db_path=":memory:")
        try:
            result = pipe.run_fault_replay()
        finally:
            pipe.close()
        code = 0 if result.get("all_passed") else 1
        return code, result

    if args.command == "serve":
        pipe = FerriteCoercivityPipeline(db_path=args.db)
        server = create_http_server(args.host, args.port, pipe)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            pipe.close()
        return 0, {"status": "stopped"}

    return 2, {"error": f"Unknown command: {args.command}"}


def main(argv: Sequence[str] | None = None) -> int:
    code, payload = run_cli(argv)
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    return code


if __name__ == "__main__":
    sys.exit(main())
