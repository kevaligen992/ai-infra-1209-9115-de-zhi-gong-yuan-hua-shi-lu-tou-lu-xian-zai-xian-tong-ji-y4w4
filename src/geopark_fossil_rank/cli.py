"""Command-line interface for geopark fossil outcrop ranking, policy management, and eval."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from .pipeline import GeoparkRankingPipeline


def _load_json(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_parser() -> argparse.ArgumentParser:
    """Create structured CLI argument parser for geopark_fossil_rank subcommands."""
    parser = argparse.ArgumentParser(
        prog="geopark_fossil_rank",
        description="Geopark fossil outcrop route ranking, lithology diversification, and rockfall reranking CLI",
    )
    parser.add_argument("--db", default=":memory:", help="SQLite WAL database path (default :memory:)")
    parser.add_argument("--config-dir", default=None, help="Directory holding policy and outcrop seed JSONs")

    sub = parser.add_subparsers(dest="command", required=True)

    rank_cmd = sub.add_parser("rank", help="Rank outcrops for a field-trip leader request JSON")
    rank_cmd.add_argument("--query", required=True, help="Path to field-trip request JSON")
    rank_cmd.add_argument("--outcrops", default=None, help="Optional path to outcrop candidates JSON")
    rank_cmd.add_argument("--closures", default=None, help="Optional path to rockfall closures JSON")

    sub.add_parser("demo", help="Run sample queries and dirty rockfall closure demonstration")

    pub_cmd = sub.add_parser("policy-publish", help="Publish updated trail policy with optimistic lock")
    pub_cmd.add_argument("--expected-version", type=int, required=True)
    pub_cmd.add_argument("--policy-file", required=True)
    pub_cmd.add_argument("--author", default="cli_operator")
    pub_cmd.add_argument("--note", default="cli_policy_publish")

    rb_cmd = sub.add_parser("policy-rollback", help="Roll back trail policy to a previous version")
    rb_cmd.add_argument("--expected-version", type=int, required=True)
    rb_cmd.add_argument("--target-version", type=int, required=True)
    rb_cmd.add_argument("--author", default="cli_operator")
    rb_cmd.add_argument("--reason", default="cli_rollback")

    sub.add_parser("policy-status", help="Inspect active policy version, config_hash, and cache status")
    sub.add_parser("journal-verify", help="Verify SHA-256 hash chain integrity of ranking journal")

    exp_cmd = sub.add_parser("journal-export", help="Atomically export hash-chained journal JSON")
    exp_cmd.add_argument("--output", required=True, help="Destination JSON file path")

    eval_cmd = sub.add_parser("eval", help="Run offline NDCG@k / MRR / ILD / closure safety evaluation")
    eval_cmd.add_argument("--bench", required=True, help="Path to benchmark suite JSON")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint executing the selected geopark ranking subcommand."""
    parser = build_parser()
    args = parser.parse_args(argv)
    pipeline = GeoparkRankingPipeline(db_path=args.db, config_dir=args.config_dir)
    try:
        repo_root = Path(__file__).resolve().parents[2]
        if args.command == "rank":
            query_data = _load_json(args.query)
            outcrops = _load_json(args.outcrops).get("outcrops") if args.outcrops else None
            closures = _load_json(args.closures).get("closures") if args.closures else None
            result = pipeline.rank_expedition(query_data, outcrops=outcrops, extra_closures=closures)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0

        if args.command == "demo":
            sample_dir = repo_root / "sample_data"
            queries_doc = _load_json(str(sample_dir / "fieldtrip_route_queries.json"))
            closures_doc = _load_json(str(sample_dir / "rockfall_dirty_closures.json"))
            outputs = [
                pipeline.rank_expedition(q, extra_closures=closures_doc.get("closures"))
                for q in queries_doc.get("queries", [])
            ]
            print(json.dumps({"runs": outputs, "journal_valid": pipeline.journal.verify_chain().valid}, ensure_ascii=False, indent=2))
            return 0

        if args.command == "policy-publish":
            payload = _load_json(args.policy_file)
            res = pipeline.publish_policy(
                expected_version=args.expected_version,
                payload=payload,
                author=args.author,
                change_note=args.note,
            )
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return 0

        if args.command == "policy-rollback":
            res = pipeline.rollback_policy(
                expected_version=args.expected_version,
                target_version=args.target_version,
                author=args.author,
                reason=args.reason,
            )
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return 0

        if args.command == "policy-status":
            print(json.dumps(pipeline.get_active_policy_status(), ensure_ascii=False, indent=2))
            return 0

        if args.command == "journal-verify":
            report = pipeline.journal.verify_chain()
            print(json.dumps({
                "valid": report.valid,
                "total_entries": report.total_entries,
                "head_digest": report.head_digest,
                "broken_seq": report.broken_seq,
                "reason": report.reason,
            }, ensure_ascii=False, indent=2))
            return 0 if report.valid else 2

        if args.command == "journal-export":
            receipt = pipeline.journal.export_atomic_json(args.output)
            print(json.dumps({
                "export_path": receipt.export_path,
                "entry_count": receipt.entry_count,
                "head_digest": receipt.head_digest,
                "active_config_hash": receipt.active_config_hash,
                "bytes_written": receipt.bytes_written,
                "chain_valid": receipt.chain_valid,
            }, ensure_ascii=False, indent=2))
            return 0

        if args.command == "eval":
            bench_doc = _load_json(args.bench)
            report = pipeline.evaluate_benchmark(bench_doc)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0

        parser.error(f"Unknown command: {args.command}")
        return 2
    finally:
        pipeline.close()


if __name__ == "__main__":
    sys.exit(main())
