"""Command-line interface for geopark fossil outcrop ranking, policy management, and eval."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Sequence

from .geologist_pref_prep.contracts import AgeTier
from .outcrop_match_ranker import OutcropScoreInput
from .stratum_welford_norm import TerrainFeatureFrame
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

    bench_cmd = sub.add_parser("bench", help="Benchmark locked-baseline normalization+ranking throughput")
    bench_cmd.add_argument("--observations", type=int, default=100_000)
    bench_cmd.add_argument("--seed-size", type=int, default=500)

    fuzz_cmd = sub.add_parser("fuzz", help="Fuzz invariance: units, elevation shift, batch composition")
    fuzz_cmd.add_argument("--cases", type=int, default=200)
    fuzz_cmd.add_argument("--seed", type=int, default=20260615)

    fault_cmd = sub.add_parser(
        "fault-replay",
        help="Replay adversarial admission payloads (revoked/pending/borrowed/red-line/bad-unit)",
    )
    fault_cmd.add_argument("--cases", type=int, default=120)
    fault_cmd.add_argument("--seed", type=int, default=424242)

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

        if args.command == "bench":
            report = _run_benchmark(
                pipeline, observations=args.observations, seed_size=args.seed_size
            )
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0

        if args.command == "fuzz":
            report = _run_invariance_fuzz(pipeline, cases=args.cases, seed=args.seed)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0 if report["violations"] == 0 else 1

        if args.command == "fault-replay":
            report = _run_fault_replay(pipeline, cases=args.cases, seed=args.seed)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0 if report["violations"] == 0 else 1

        parser.error(f"Unknown command: {args.command}")
        return 2
    finally:
        pipeline.close()


def _run_benchmark(pipeline: GeoparkRankingPipeline, observations: int, seed_size: int) -> dict:
    """Measure the locked-baseline compact normalization+ranking path at scale."""
    rng = random.Random(12345)
    seed_frames = [
        TerrainFeatureFrame(
            f"B{i}",
            15.0 + rng.random() * 40.0,
            10.0 + rng.random() * 20.0,
            300.0 + rng.random() * 700.0,
            0.1 + rng.random() * 0.4,
        )
        for i in range(seed_size)
    ]
    normalizer = pipeline.normalizer
    normalizer.unlock_baseline()
    normalizer.lock_baseline(seed_frames)

    frames = [
        TerrainFeatureFrame(
            f"O{i}",
            15.0 + rng.random() * 40.0,
            10.0 + rng.random() * 20.0,
            300.0 + rng.random() * 700.0,
            0.1 + rng.random() * 0.4,
        )
        for i in range(observations)
    ]
    intent = pipeline._pref_service.prepare_request(
        {
            "leader_id": "BENCH",
            "group_size": 20,
            "age_tier": "university",
            "target_horizon": "jurassic_limestone",
            "inspection_utc": "2026-06-15T20:00:00Z",
            "top_k": 5,
        }
    )
    t0 = time.perf_counter()
    compact = normalizer.transform_compact(frames)
    t_norm = time.perf_counter() - t0

    ranker = pipeline.ranker
    inputs = [
        OutcropScoreInput(
            f"O{i}", f"name{i}", "shale", "cambrian", "x", 0.8, 0.9, True,
            (2.0, 1.0, 0.5), compact[i],
        )
        for i in range(observations)
    ]
    t1 = time.perf_counter()
    result = ranker.rank_batch(inputs, intent=intent, config_hash="bench-locked")
    t_rank = time.perf_counter() - t1

    return {
        "observations": observations,
        "baseline_seed_size": seed_size,
        "normalization_seconds": round(t_norm, 4),
        "ranking_seconds": round(t_rank, 4),
        "total_seconds": round(t_norm + t_rank, 4),
        "throughput_observations_per_second": round(observations / (t_norm + t_rank), 1),
        "scored": len(result.scored_candidates),
        "ood_rejected": len(result.ood_rejected),
        "locked_baseline": normalizer.has_locked_baseline,
        "cache_status": result.cache_status,
    }


def _run_invariance_fuzz(pipeline: GeoparkRankingPipeline, cases: int, seed: int) -> dict:
    """Randomized checks for unit, shift, and batch-composition invariance."""
    rng = random.Random(seed)
    base_outcrops = list(pipeline._seed_outcrops)
    query = {
        "leader_id": "FUZZ",
        "group_size": 20,
        "age_tier": "university",
        "target_horizon": "jurassic_ammonite_limestone",
        "inspection_utc": "2026-06-15T20:00:00Z",
        "top_k": 8,
    }

    def score_map(outcrops):
        res = pipeline.rank_expedition(query, outcrops=outcrops, record_journal=False)
        return {s["stop_id"]: s["composite_score"] for s in res["selected_stops"]}

    violations: list[dict] = []
    baseline = score_map(base_outcrops)
    for case_idx in range(cases):
        mode = rng.choice(("unit", "shift", "batch", "combined"))
        mutated = json.loads(json.dumps(base_outcrops))
        if mode in ("unit", "combined"):
            for o in mutated:
                if rng.random() < 0.5:
                    o["slope_dip_deg"] = math.radians(o["slope_dip_deg"])
                    o["slope_dip_unit"] = "radian"
                if rng.random() < 0.5:
                    o["cliff_moisture_pct"] = o["cliff_moisture_pct"] / 100.0
                    o["cliff_moisture_unit"] = "fraction"
        if mode in ("shift", "combined"):
            offset = rng.choice((1e3, 1e4, 1e5, 1e6))
            for o in mutated:
                o["trail_elevation_m"] += offset
        if mode == "batch":
            rng.shuffle(mutated)
            keep = rng.randint(max(2, len(mutated) // 2), len(mutated))
            mutated = mutated[:keep]
        observed = score_map(mutated)
        if mode == "batch":
            # Subset batch: shared outcrops must keep identical absolute scores.
            for sid, val in observed.items():
                if sid in baseline and abs(val - baseline[sid]) > 1e-9:
                    violations.append({"case": case_idx, "mode": mode, "stop_id": sid,
                                       "drift": abs(val - baseline[sid])})
        else:
            for sid, val in baseline.items():
                if sid not in observed or abs(val - observed[sid]) > 1e-9:
                    violations.append({"case": case_idx, "mode": mode, "stop_id": sid,
                                       "drift": abs(val - observed.get(sid, float("nan")))})
    return {"cases": cases, "seed": seed, "violations": len(violations), "details": violations[:20]}


def _run_fault_replay(pipeline: GeoparkRankingPipeline, cases: int, seed: int) -> dict:
    """Replay randomized adversarial payloads and assert the admission gate blocks them."""
    rng = random.Random(seed)
    gate = pipeline.admission_gate
    base_outcrops = list(pipeline._seed_outcrops)
    expected_codes = (
        "RECON_RECORD_REVOKED",
        "RECON_SIGNATURE_PENDING",
        "BORROWED_VALLEY_READING",
        "SLOPE_RED_LINE_EXCEEDED",
        "UNSUPPORTED_MEASUREMENT_UNIT",
        "MALFORMED_ADMISSION_RECORD",
    )
    violations: list[dict] = []
    blocked = 0
    for case_idx in range(cases):
        template = json.loads(json.dumps(rng.choice(base_outcrops)))
        template["stop_id"] = f"FAULT-{case_idx}"
        code = rng.choice(expected_codes)
        if code == "RECON_RECORD_REVOKED":
            template["recon_status"] = rng.choice(("revoked", "withdrawn", "撤回"))
        elif code == "RECON_SIGNATURE_PENDING":
            template["signature_status"] = rng.choice(("pending", "unsigned", "待签"))
        elif code == "BORROWED_VALLEY_READING":
            template["data_provenance"] = rng.choice(("borrowed", "neighbor_valley", "邻谷"))
            template["outcrop_valley_id"] = "LOCAL-V"
            template["measurement_valley_id"] = "OTHER-V"
        elif code == "SLOPE_RED_LINE_EXCEEDED":
            template["slope_dip_deg"] = 66.0 + rng.random() * 20.0
        elif code == "UNSUPPORTED_MEASUREMENT_UNIT":
            template["slope_dip_unit"] = "furlong"
        else:
            del template["cliff_moisture_pct"]
        verdict = gate.evaluate(template, AgeTier.RESEARCH)
        if verdict.admitted or verdict.rejection is None or verdict.rejection.reason_code != code:
            violations.append({
                "case": case_idx,
                "expected": code,
                "got": None if verdict.rejection is None else verdict.rejection.reason_code,
            })
        else:
            blocked += 1
    return {"cases": cases, "seed": seed, "blocked": blocked,
            "violations": len(violations), "details": violations[:20]}


if __name__ == "__main__":
    sys.exit(main())
