"""End-to-end orchestration pipeline connecting all eight geopark ranking subsystems."""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from .fossil_rank_journal.service import FossilRankJournal
from .geologist_pref_prep.service import GeologistPrefService
from .geopark_policy_vault.contracts import PolicyPublishRequest, PolicyRollbackRequest, PolicySnapshot
from .geopark_policy_vault.service import GeoparkPolicyVault
from .geopark_wal_db import GeoparkWalDatabase
from .litho_div_mix.contracts import LithologyQuotaRule
from .litho_div_mix.service import LithoDivMixer
from .outcrop_admission import AdmissionGateReport, OutcropAdmissionGate
from .outcrop_match_ranker.contracts import OutcropScoreInput, RankerModelWeights
from .outcrop_match_ranker.service import OutcropMatchRanker
from .rockfall_win_rerank.service import RockfallWinReranker
from .stratum_ranking_eval.contracts import EvalQueryCase
from .stratum_ranking_eval.service import StratumRankingEvaluator
from .stratum_welford_norm.contracts import TerrainFeatureFrame
from .stratum_welford_norm.service import StratumWelfordNormalizer


def _default_policy_dict() -> dict[str, Any]:
    return {
        "policy_name": "geopark_standard_trail_v1",
        "version": 1,
        "temperature": 1.25,
        "ood_energy_threshold": -0.35,
        "ood_feature_norm_limit": 4.2,
        "sliding_window_size": 3,
        "max_lithology_per_window": 1,
        "max_consecutive_era": 2,
        "lithology_target_ratios": {
            "shale": 0.35,
            "limestone": 0.35,
            "sandstone": 0.20,
            "dolostone": 0.10,
        },
        "post_rain_buffer_minutes": 15,
        "default_top_k": 6,
        "welford_eps": 1e-8,
        "feature_weights": {
            "horizon_alignment": 2.4,
            "visibility_bonus": 1.6,
            "slope_dip_penalty": -0.85,
            "moisture_penalty": -0.75,
            "elevation_comfort": -0.35,
            "scree_penalty": -1.15,
        },
    }


def _resolve_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


class GeoparkRankingPipeline:
    """Coordinates query preparation, Welford normalization, ranking, hazard filtering, and audit."""

    def __init__(
        self,
        db_path: str | os.PathLike[str] | None = None,
        config_dir: str | os.PathLike[str] | None = None,
    ) -> None:
        env_db = os.environ.get("GEOPARK_DB_PATH")
        resolved_db = db_path if db_path is not None else (env_db or ":memory:")
        env_cfg = os.environ.get("GEOPARK_CONFIG_DIR")
        if config_dir is not None:
            self._config_dir = Path(config_dir)
        elif env_cfg:
            self._config_dir = Path(env_cfg)
        else:
            self._config_dir = _resolve_repo_root() / "configs"

        self._db = GeoparkWalDatabase(resolved_db)
        self._seed_policy, self._seed_outcrops = self._load_seed_configs()

        self._pref_service = GeologistPrefService()
        self._admission_gate = OutcropAdmissionGate()
        self._normalizer = StratumWelfordNormalizer(
            eps=float(self._seed_policy.get("welford_eps", 1e-8))
        )
        self._ranker = OutcropMatchRanker(self._weights_from_policy(self._seed_policy))
        self._mixer = LithoDivMixer()
        self._rockfall_reranker = RockfallWinReranker(
            post_rain_buffer_minutes=int(self._seed_policy.get("post_rain_buffer_minutes", 15))
        )
        self._journal = FossilRankJournal(self._db)
        self._vault = GeoparkPolicyVault(
            self._db,
            ranker=self._ranker,
            rockfall_reranker=self._rockfall_reranker,
            journal=self._journal,
        )
        self._evaluator = StratumRankingEvaluator()

        active = self._vault.ensure_bootstrap_policy(self._seed_policy)
        self._sync_subsystems_from_snapshot(active)
        # Lock the seed outcrop population as the immutable Welford scoring baseline.
        # Every subsequent query, single lookup, or concurrent batch is standardized
        # against these frozen statistics, eliminating batch-composition drift.
        self._baseline_outcrops = list(self._seed_outcrops)
        self._rebaseline_normalizer(self._baseline_outcrops)

    def _rebaseline_normalizer(self, outcrops: Sequence[Mapping[str, Any]]) -> None:
        """Refit and lock Welford statistics from canonicalized seed telemetry."""
        if not outcrops:
            return
        frames: list[TerrainFeatureFrame] = []
        for item in outcrops:
            try:
                frames.append(
                    TerrainFeatureFrame(
                        stop_id=str(item.get("stop_id", "BASE")),
                        slope_dip_deg=float(item["slope_dip_deg"]),
                        cliff_moisture_pct=float(item["cliff_moisture_pct"]),
                        trail_elevation_m=float(item["trail_elevation_m"]),
                        scree_index=float(item.get("scree_index", 0.2)),
                    )
                )
            except (KeyError, TypeError, ValueError):
                # Malformed seed rows cannot participate in the locked baseline.
                continue
        if frames:
            self._normalizer.unlock_baseline()
            self._normalizer.lock_baseline(frames)

    @property
    def admission_gate(self) -> OutcropAdmissionGate:
        """Expose the hard outcrop admission gate."""
        return self._admission_gate

    @property
    def normalizer(self) -> StratumWelfordNormalizer:
        """Expose the Welford normalizer (locked baseline diagnostics)."""
        return self._normalizer

    def _load_seed_configs(self) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        policy_path = self._config_dir / "geopark_trail_policy.json"
        if policy_path.is_file():
            policy_data = json.loads(policy_path.read_text(encoding="utf-8"))
        else:
            policy_data = _default_policy_dict()

        seed_path = self._config_dir / "fossil_outcrop_seed.json"
        if seed_path.is_file():
            seed_data = json.loads(seed_path.read_text(encoding="utf-8"))
            outcrops = list(seed_data.get("outcrops") or [])
        else:
            outcrops = []
        return policy_data, outcrops

    @staticmethod
    def _weights_from_policy(payload: Mapping[str, Any]) -> RankerModelWeights:
        fw = payload.get("feature_weights") or {}
        return RankerModelWeights(
            horizon_alignment=float(fw.get("horizon_alignment", 2.4)),
            visibility_bonus=float(fw.get("visibility_bonus", 1.6)),
            slope_dip_penalty=float(fw.get("slope_dip_penalty", -0.85)),
            moisture_penalty=float(fw.get("moisture_penalty", -0.75)),
            elevation_comfort=float(fw.get("elevation_comfort", -0.35)),
            scree_penalty=float(fw.get("scree_penalty", -1.15)),
            temperature=float(payload.get("temperature", 1.25)),
            ood_energy_threshold=float(payload.get("ood_energy_threshold", -0.35)),
            ood_feature_norm_limit=float(payload.get("ood_feature_norm_limit", 4.2)),
        )

    def _sync_subsystems_from_snapshot(self, snapshot: PolicySnapshot) -> None:
        payload = snapshot.payload
        weights = self._weights_from_policy(payload)
        self._ranker.update_weights(weights, snapshot.config_hash)
        self._rockfall_reranker.update_buffer(
            int(payload.get("post_rain_buffer_minutes", 15)),
            snapshot.config_hash,
        )
        self._journal.invalidate_cache(snapshot.config_hash)

    @property
    def db_status(self) -> dict[str, Any]:
        """Return underlying SQLite WAL and fallback status."""
        return asdict(self._db.status)

    @property
    def vault(self) -> GeoparkPolicyVault:
        """Expose policy vault service."""
        return self._vault

    @property
    def journal(self) -> FossilRankJournal:
        """Expose ranking journal service."""
        return self._journal

    @property
    def ranker(self) -> OutcropMatchRanker:
        """Expose outcrop match ranker service."""
        return self._ranker

    @property
    def rockfall_reranker(self) -> RockfallWinReranker:
        """Expose rockfall hazard window reranker service."""
        return self._rockfall_reranker

    def get_active_policy_status(self) -> dict[str, Any]:
        """Return active policy snapshot, invalidation history, and subsystem cache stats."""
        active = self._vault.get_active_policy()
        return {
            "active_policy": asdict(active),
            "revisions_count": len(self._vault.list_revisions()),
            "invalidation_events": [asdict(e) for e in self._vault.list_invalidation_events()],
            "ranker_cache": self._ranker.cache_stats,
            "rockfall_cache": self._rockfall_reranker.cache_stats,
            "journal_active_config_hash": self._journal.active_config_hash,
            "db_status": self.db_status,
        }

    def publish_policy(
        self,
        expected_version: int,
        payload: Mapping[str, Any],
        author: str = "geopark_admin",
        change_note: str = "policy_update",
    ) -> dict[str, Any]:
        """Publish a new policy revision with optimistic lock and broadcast invalidations."""
        outcome = self._vault.publish_policy(
            PolicyPublishRequest(
                expected_version=expected_version,
                payload=dict(payload),
                author=author,
                change_note=change_note,
            )
        )
        self._sync_subsystems_from_snapshot(outcome.snapshot)
        return {
            "snapshot": asdict(outcome.snapshot),
            "previous_version": outcome.previous_version,
            "previous_config_hash": outcome.previous_config_hash,
            "invalidations": [asdict(item) for item in outcome.invalidations],
        }

    def rollback_policy(
        self,
        expected_version: int,
        target_version: int,
        author: str = "geopark_admin",
        reason: str = "manual_rollback",
    ) -> dict[str, Any]:
        """Roll back to a prior policy version with optimistic lock and broadcast invalidations."""
        outcome = self._vault.rollback_policy(
            PolicyRollbackRequest(
                expected_version=expected_version,
                target_version=target_version,
                author=author,
                reason=reason,
            )
        )
        self._sync_subsystems_from_snapshot(outcome.snapshot)
        return {
            "snapshot": asdict(outcome.snapshot),
            "previous_version": outcome.previous_version,
            "previous_config_hash": outcome.previous_config_hash,
            "invalidations": [asdict(item) for item in outcome.invalidations],
        }

    def rank_expedition(
        self,
        query_payload: Mapping[str, Any],
        outcrops: Sequence[Mapping[str, Any]] | None = None,
        extra_closures: Sequence[Mapping[str, Any]] | None = None,
        record_journal: bool = True,
    ) -> dict[str, Any]:
        """Execute full 8-stage expedition ranking pipeline and persist hash-chained journal."""
        active = self._vault.get_active_policy()
        policy = active.payload
        raw_outcrops = list(outcrops) if outcrops is not None else list(self._seed_outcrops)

        strict_cap = bool(query_payload.get("strict_capacity_filter", True))
        intent = self._pref_service.prepare_request(query_payload)

        # Stage 0 — hard admission gate. Runs before any scoring so that revoked
        # recon, unsigned records, borrowed neighbor-valley telemetry, unknown
        # units, and over-red-line slopes can never be rescued by a soft penalty.
        admission_report: AdmissionGateReport = self._admission_gate.evaluate_batch(
            raw_outcrops, intent.age_tier
        )
        admitted_ids = {v.stop_id for v in admission_report.admitted}
        clearance_by_id = {v.stop_id: v for v in admission_report.admitted}
        # Canonicalized telemetry replaces raw unit-tagged values for downstream stages.
        canonical_outcrops: list[Mapping[str, Any]] = []
        for item in raw_outcrops:
            sid = str(item.get("stop_id", "")).strip()
            if sid not in admitted_ids:
                continue
            verdict = clearance_by_id[sid]
            normalized_item = dict(item)
            normalized_item["slope_dip_deg"] = verdict.slope_dip_deg
            normalized_item["cliff_moisture_pct"] = verdict.cliff_moisture_pct
            normalized_item["trail_elevation_m"] = verdict.trail_elevation_m
            normalized_item["_admission_basis"] = list(verdict.release_basis)
            canonical_outcrops.append(normalized_item)

        parsed_candidates, prep_rejected = self._pref_service.parse_candidates(
            intent,
            canonical_outcrops,
            strict_capacity_filter=strict_cap,
        )
        gate_rejected = [
            {
                "stop_id": rej.stop_id,
                "reason": f"{rej.reason_code}: {rej.detail}",
                "field_name": rej.field_name,
            }
            for rej in admission_report.rejected
        ]

        if not parsed_candidates:
            empty_entry = None
            if record_journal:
                q_fp = self._journal.compute_query_fingerprint(dict(query_payload))
                entry = self._journal.append_entry(
                    config_hash=active.config_hash,
                    policy_version=active.version_num,
                    query_fingerprint=q_fp,
                    selected_stop_ids=[],
                    excluded_stop_ids=[r["stop_id"] for r in prep_rejected]
                    + [r["stop_id"] for r in gate_rejected],
                )
                empty_entry = asdict(entry)
            return {
                "config_hash": active.config_hash,
                "policy_version": active.version_num,
                "intent": asdict(intent),
                "selected_stops": [],
                "excluded_by_rockfall": [],
                "quarantined_closures": [],
                "ood_rejected": [],
                "admission_rejected": gate_rejected,
                "admission_clearances": [
                    self._clearance_dict(v) for v in admission_report.admitted
                ],
                "prep_rejected": prep_rejected,
                "quota_report": None,
                "diversity_metrics": {"max_lithology_streak": 0, "max_era_streak": 0, "lithology_ild": 0.0},
                "normalization_baseline": self._baseline_diagnostics(),
                "journal_entry": empty_entry,
                "db_status": self.db_status,
            }

        # Standardization always uses the locked seed baseline; fit_transform only
        # transforms here because the baseline lock makes the fit a no-op.
        frames = [
            TerrainFeatureFrame(
                stop_id=c.stop_id,
                slope_dip_deg=c.slope_dip_deg,
                cliff_moisture_pct=c.cliff_moisture_pct,
                trail_elevation_m=c.trail_elevation_m,
                scree_index=c.scree_index,
            )
            for c in parsed_candidates
        ]
        std_rows, norm_diag = self._normalizer.fit_transform(frames)
        std_by_id = {row.stop_id: row for row in std_rows}

        score_inputs = [
            OutcropScoreInput(
                stop_id=c.stop_id,
                outcrop_name=c.outcrop_name,
                lithology=c.lithology,
                geologic_era=c.geologic_era,
                fossil_horizon=c.fossil_horizon,
                horizon_alignment=c.horizon_alignment,
                visibility_score=c.visibility_score,
                safety_fit=c.safety_fit,
                aspect_logits=c.aspect_logits,
                terrain_row=std_by_id[c.stop_id],
            )
            for c in parsed_candidates
        ]
        rank_result = self._ranker.rank_batch(
            score_inputs,
            intent=intent,
            config_hash=active.config_hash,
        )

        merged_closures: list[dict[str, Any]] = []
        for cand in parsed_candidates:
            for cl in cand.closures:
                row = dict(cl)
                row.setdefault("stop_id", cand.stop_id)
                merged_closures.append(row)
        if extra_closures:
            for cl in extra_closures:
                merged_closures.append(dict(cl))

        rerank_result = self._rockfall_reranker.filter_and_rerank(
            rank_result.scored_candidates,
            inspection_utc=intent.inspection_utc,
            closure_records=merged_closures,
            config_hash=active.config_hash,
        )

        quota_rule = LithologyQuotaRule(
            target_ratios=dict(policy.get("lithology_target_ratios") or {"shale": 0.5, "limestone": 0.5}),
            sliding_window_size=int(policy.get("sliding_window_size", 3)),
            max_lithology_per_window=int(policy.get("max_lithology_per_window", 1)),
            max_consecutive_era=int(policy.get("max_consecutive_era", 2)),
        )
        if rerank_result.safe_candidates:
            mix_plan = self._mixer.diversify(
                rerank_result.safe_candidates,
                top_k=intent.top_k,
                rule=quota_rule,
            )
            selected_stops = [asdict(s) for s in mix_plan.selected_stops]
            quota_report = asdict(mix_plan.quota_report)
            div_metrics = {
                "max_lithology_streak": mix_plan.max_lithology_streak,
                "max_era_streak": mix_plan.max_era_streak,
                "lithology_ild": mix_plan.lithology_ild,
                "relaxed_positions": list(mix_plan.relaxed_positions),
            }
        else:
            selected_stops = []
            quota_report = None
            div_metrics = {
                "max_lithology_streak": 0,
                "max_era_streak": 0,
                "lithology_ild": 0.0,
                "relaxed_positions": [],
            }

        journal_entry_dict = None
        if record_journal:
            q_fp = self._journal.compute_query_fingerprint(dict(query_payload))
            excluded_ids = (
                [a.stop_id for a in rerank_result.excluded_assessments]
                + [o.stop_id for o in rank_result.ood_rejected]
                + [r["stop_id"] for r in gate_rejected]
            )
            entry = self._journal.append_entry(
                config_hash=active.config_hash,
                policy_version=active.version_num,
                query_fingerprint=q_fp,
                selected_stop_ids=[s["stop_id"] for s in selected_stops],
                excluded_stop_ids=excluded_ids,
            )
            journal_entry_dict = asdict(entry)

        return {
            "config_hash": active.config_hash,
            "policy_version": active.version_num,
            "ranker_cache_status": rank_result.cache_status,
            "rockfall_cache_status": rerank_result.cache_status,
            "intent": asdict(intent),
            "selected_stops": selected_stops,
            "excluded_by_rockfall": [asdict(a) for a in rerank_result.excluded_assessments],
            "quarantined_closures": [asdict(q) for q in rerank_result.quarantined_closures],
            "ood_rejected": [asdict(o) for o in rank_result.ood_rejected],
            "admission_rejected": gate_rejected,
            "admission_clearances": [
                self._clearance_dict(clearance_by_id[c.stop_id]) for c in parsed_candidates
                if c.stop_id in clearance_by_id
            ],
            "prep_rejected": prep_rejected,
            "quota_report": quota_report,
            "diversity_metrics": div_metrics,
            "normalization_diagnostics": {
                "sample_count": norm_diag.sample_count,
                "eps": norm_diag.eps,
                "zero_variance_features": list(norm_diag.zero_variance_features),
                "locked_baseline": self._normalizer.has_locked_baseline,
            },
            "normalization_baseline": self._baseline_diagnostics(),
            "journal_entry": journal_entry_dict,
            "db_status": self.db_status,
        }

    @staticmethod
    def _clearance_dict(verdict: Any) -> dict[str, Any]:
        """Serialize an admission clearance including the auditable release basis."""
        return {
            "stop_id": verdict.stop_id,
            "admitted": verdict.admitted,
            "slope_dip_deg": verdict.slope_dip_deg,
            "cliff_moisture_pct": verdict.cliff_moisture_pct,
            "trail_elevation_m": verdict.trail_elevation_m,
            "slope_unit_resolved": verdict.slope_unit_resolved,
            "moisture_unit_resolved": verdict.moisture_unit_resolved,
            "elevation_unit_resolved": verdict.elevation_unit_resolved,
            "recon_status": verdict.recon_status,
            "signature_status": verdict.signature_status,
            "provenance": verdict.provenance,
            "measurement_valley_id": verdict.measurement_valley_id,
            "outcrop_valley_id": verdict.outcrop_valley_id,
            "release_basis": list(verdict.release_basis),
        }

    def _baseline_diagnostics(self) -> dict[str, Any]:
        """Expose the locked Welford baseline fingerprint for audit/debug responses."""
        if not self._normalizer.has_locked_baseline:
            return {"locked": False}
        snap = self._normalizer.export_snapshot()
        compact = {
            key: {
                "count": stats["count"],
                "mean": round(float(stats["mean"]), 9),
                "variance": round(float(stats["variance"]), 12),
            }
            for key, stats in snap.items()
        }
        return {"locked": True, "stats_by_feature": compact}

    def evaluate_benchmark(self, benchmark_payload: Mapping[str, Any]) -> dict[str, Any]:
        """Run end-to-end ranking on benchmark queries and aggregate offline IR metrics."""
        queries = benchmark_payload.get("queries") or []
        outcrops_override = benchmark_payload.get("outcrops")
        closures_override = benchmark_payload.get("closures")

        eval_cases: list[EvalQueryCase] = []
        for idx, item in enumerate(queries):
            query_id = str(item.get("query_id", f"Q-{idx + 1}"))
            query_req = item.get("request") or item
            relevance = {str(k): float(v) for k, v in (item.get("relevance_grades") or {}).items()}
            res = self.rank_expedition(
                query_req,
                outcrops=outcrops_override,
                extra_closures=closures_override,
                record_journal=False,
            )
            selected = res["selected_stops"]
            ranked_ids = tuple(s["stop_id"] for s in selected)
            lith_map = {s["stop_id"]: s["lithology"] for s in selected}
            era_map = {s["stop_id"]: s["geologic_era"] for s in selected}
            conf_map = {s["stop_id"]: float(s["calibrated_confidence"]) for s in selected}
            closed_ids = tuple(e["stop_id"] for e in res["excluded_by_rockfall"] if e["is_excluded"])
            eval_cases.append(
                EvalQueryCase(
                    query_id=query_id,
                    ranked_stop_ids=ranked_ids,
                    relevance_grades=relevance,
                    lithologies_by_stop=lith_map,
                    eras_by_stop=era_map,
                    closed_stop_ids=closed_ids,
                    confidences_by_stop=conf_map,
                    top_k=int(query_req.get("top_k", 6)),
                )
            )

        report = self._evaluator.evaluate_suite(eval_cases)
        return asdict(report)

    def close(self) -> None:
        """Close backing database connection."""
        self._db.close()
