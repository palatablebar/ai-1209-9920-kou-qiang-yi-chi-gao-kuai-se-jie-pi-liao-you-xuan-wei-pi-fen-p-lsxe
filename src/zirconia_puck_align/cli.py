from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Sequence

from .coordinator import DentalPuckCoordinator
from .http_api import create_http_server


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="zirconia-puck-align",
        description="Batch-invariant zirconia puck shade alignment and checkpoint ledger CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_p = sub.add_parser("demo", aliases=["run"], help="Run end-to-end dental puck alignment demo")
    demo_p.add_argument("--db-path", default=":memory:", help="SQLite ledger file path or :memory:")

    bench_p = sub.add_parser("bench", help="Measure throughput, P95 latency, and O(N) memory scaling")
    bench_p.add_argument("--items", type=int, default=600, help="Total candidate records to stream")
    bench_p.add_argument("--batches", type=int, default=12, help="Number of streaming batches")

    fault_p = sub.add_parser(
        "fault-replay",
        aliases=["fuzz"],
        help="Verify five-mode batch invariance and fault injection replay",
    )
    fault_p.add_argument("--seed", type=int, default=42, help="Deterministic seed for replay")

    serve_p = sub.add_parser("serve", help="Start pure-stdlib ThreadingHTTPServer")
    serve_p.add_argument("--host", default="127.0.0.1", help="Bind host address")
    serve_p.add_argument("--port", type=int, default=8000, help="Bind port number")
    serve_p.add_argument(
        "--db-path",
        default=os.environ.get("ZIRCONIA_DB_PATH", ":memory:"),
        help="SQLite ledger path",
    )
    return parser


def run_cli(argv: Sequence[str] | None = None) -> tuple[int, dict[str, object] | None]:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command in ("demo", "run"):
        coord = DentalPuckCoordinator(db_path=args.db_path)
        try:
            payload = coord.run_demo()
            return (0 if payload.get("parity_all_passed") else 1), payload
        finally:
            coord.close()

    if args.command == "bench":
        coord = DentalPuckCoordinator(db_path=":memory:")
        try:
            payload = coord.run_bench(items=args.items, batches=args.batches)
            return 0, payload
        finally:
            coord.close()

    if args.command in ("fault-replay", "fuzz"):
        coord = DentalPuckCoordinator(db_path=":memory:")
        try:
            payload = coord.run_fault_replay(seed=args.seed)
            return (0 if payload.get("all_passed") else 1), payload
        finally:
            coord.close()

    if args.command == "serve":
        coord = DentalPuckCoordinator(db_path=args.db_path)
        server = create_http_server(args.host, args.port, coord)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            coord.close()
        return 0, None

    return 2, {"error": f"unsupported command: {args.command}"}


def main(argv: Sequence[str] | None = None) -> int:
    code, payload = run_cli(argv)
    if payload is not None:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    return code


if __name__ == "__main__":
    sys.exit(main())
