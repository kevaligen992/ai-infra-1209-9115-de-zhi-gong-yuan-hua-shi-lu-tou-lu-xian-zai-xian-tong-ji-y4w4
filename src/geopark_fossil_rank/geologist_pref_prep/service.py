"""Geologist field-trip preference parser, horizon resolver, and candidate validator."""

from __future__ import annotations

import math
import re
from typing import Any, Mapping, Sequence

from .contracts import (
    AGE_TIER_LIMITS,
    AgeTier,
    FossilHorizonSpec,
    LeaderFieldRequest,
    LeaderPrepError,
    ParsedOutcropCandidate,
    PrefValidationDiagnostic,
    PreparedFieldIntent,
)


_AGE_TIER_ALIASES: dict[str, AgeTier] = {
    "elementary": AgeTier.ELEMENTARY,
    "primary": AgeTier.ELEMENTARY,
    "kids": AgeTier.ELEMENTARY,
    "小学": AgeTier.ELEMENTARY,
    "小学生": AgeTier.ELEMENTARY,
    "middle": AgeTier.MIDDLE_SCHOOL,
    "middle_school": AgeTier.MIDDLE_SCHOOL,
    "junior": AgeTier.MIDDLE_SCHOOL,
    "high_school": AgeTier.MIDDLE_SCHOOL,
    "中学": AgeTier.MIDDLE_SCHOOL,
    "初中": AgeTier.MIDDLE_SCHOOL,
    "高中": AgeTier.MIDDLE_SCHOOL,
    "university": AgeTier.UNIVERSITY,
    "undergrad": AgeTier.UNIVERSITY,
    "college": AgeTier.UNIVERSITY,
    "大学": AgeTier.UNIVERSITY,
    "本科": AgeTier.UNIVERSITY,
    "research": AgeTier.RESEARCH,
    "graduate": AgeTier.RESEARCH,
    "expert": AgeTier.RESEARCH,
    "科考": AgeTier.RESEARCH,
    "科研": AgeTier.RESEARCH,
}

_ERA_KEYWORDS: tuple[tuple[str, str], ...] = (
    ("cambrian", "cambrian"),
    ("寒武", "cambrian"),
    ("ordovician", "ordovician"),
    ("奥陶", "ordovician"),
    ("silurian", "silurian"),
    ("志留", "silurian"),
    ("devonian", "devonian"),
    ("泥盆", "devonian"),
    ("carboniferous", "carboniferous"),
    ("石炭", "carboniferous"),
    ("permian", "permian"),
    ("二叠", "permian"),
    ("triassic", "triassic"),
    ("三叠", "triassic"),
    ("jurassic", "jurassic"),
    ("侏罗", "jurassic"),
    ("cretaceous", "cretaceous"),
    ("白垩", "cretaceous"),
)

_LITHOLOGY_KEYWORDS: tuple[tuple[str, str], ...] = (
    ("shale", "shale"),
    ("页岩", "shale"),
    ("limestone", "limestone"),
    ("灰岩", "limestone"),
    ("石灰岩", "limestone"),
    ("sandstone", "sandstone"),
    ("砂岩", "sandstone"),
    ("dolostone", "dolostone"),
    ("dolomite", "dolostone"),
    ("白云岩", "dolostone"),
    ("mudstone", "mudstone"),
    ("泥岩", "mudstone"),
    ("siltstone", "siltstone"),
    ("粉砂岩", "siltstone"),
)

_TAXON_KEYWORDS: tuple[tuple[str, str], ...] = (
    ("trilobite", "trilobite"),
    ("三叶虫", "trilobite"),
    ("ammonite", "ammonite"),
    ("菊石", "ammonite"),
    ("crinoid", "crinoid"),
    ("海百合", "crinoid"),
    ("stromatolite", "stromatolite"),
    ("叠层石", "stromatolite"),
    ("brachiopod", "brachiopod"),
    ("腕足", "brachiopod"),
    ("graptolite", "graptolite"),
    ("笔石", "graptolite"),
    ("flora", "flora"),
    ("植物", "flora"),
    ("coral", "coral"),
    ("珊瑚", "coral"),
)

_MAX_GROUP_SIZE = 150
_MAX_TOP_K = 24


class GeologistPrefService:
    """Parses leader field-trip queries and standardizes raw outcrop candidate records."""

    def resolve_age_tier(self, raw_tier: str) -> AgeTier:
        """Resolve an age tier string or localized alias to a canonical AgeTier."""
        normalized = str(raw_tier or "").strip().lower().replace("-", "_").replace(" ", "_")
        if normalized in _AGE_TIER_ALIASES:
            return _AGE_TIER_ALIASES[normalized]
        raise LeaderPrepError(f"Unsupported field-trip age tier: {raw_tier!r}")

    def parse_fossil_horizon(self, raw_horizon: str) -> FossilHorizonSpec:
        """Extract canonical geologic era, lithology, and target taxon from a horizon string."""
        cleaned = str(raw_horizon or "").strip()
        if not cleaned:
            raise LeaderPrepError("Target fossil horizon must not be empty.")
        lowered = cleaned.lower()

        era = "mixed_era"
        for token, canonical in _ERA_KEYWORDS:
            if token in lowered:
                era = canonical
                break

        lithology = "mixed_lithology"
        for token, canonical in _LITHOLOGY_KEYWORDS:
            if token in lowered:
                lithology = canonical
                break

        taxon = "general_fossil"
        for token, canonical in _TAXON_KEYWORDS:
            if token in lowered:
                taxon = canonical
                break

        slug = re.sub(r"[^a-z0-9]+", "_", lowered).strip("_")
        horizon_code = slug if slug else f"{era}_{taxon}_{lithology}"
        return FossilHorizonSpec(
            horizon_code=horizon_code,
            geologic_era=era,
            lithology=lithology,
            target_taxon=taxon,
        )

    def normalize_lithology(self, raw_lithology: str) -> str:
        """Normalize lithology names across English and Chinese geological terms."""
        lowered = str(raw_lithology or "").strip().lower()
        for token, canonical in _LITHOLOGY_KEYWORDS:
            if token in lowered:
                return canonical
        return lowered or "unknown"

    def prepare_request(self, payload: LeaderFieldRequest | Mapping[str, Any]) -> PreparedFieldIntent:
        """Validate and canonicalize a field-trip leader request into PreparedFieldIntent."""
        if isinstance(payload, LeaderFieldRequest):
            req = payload
        elif isinstance(payload, Mapping):
            raw_prefs = payload.get("preferred_lithologies") or ()
            req = LeaderFieldRequest(
                leader_id=str(payload.get("leader_id", "")).strip(),
                group_size=int(payload.get("group_size", 0)),
                age_tier=str(payload.get("age_tier", "")),
                target_horizon=str(payload.get("target_horizon", "")),
                inspection_utc=str(payload.get("inspection_utc", "")).strip(),
                top_k=int(payload.get("top_k", 6)),
                preferred_lithologies=tuple(str(item) for item in raw_prefs),
                strict_capacity_filter=bool(payload.get("strict_capacity_filter", True)),
                metadata=dict(payload.get("metadata") or {}),
            )
        else:
            raise LeaderPrepError("Request payload must be a mapping or LeaderFieldRequest.")

        if not req.leader_id:
            raise LeaderPrepError("leader_id is required.")
        if req.group_size < 1 or req.group_size > _MAX_GROUP_SIZE:
            raise LeaderPrepError(
                f"group_size must be between 1 and {_MAX_GROUP_SIZE}, got {req.group_size}."
            )
        if req.top_k < 1 or req.top_k > _MAX_TOP_K:
            raise LeaderPrepError(f"top_k must be between 1 and {_MAX_TOP_K}, got {req.top_k}.")
        if not req.inspection_utc:
            raise LeaderPrepError("inspection_utc is required.")

        age_tier = self.resolve_age_tier(req.age_tier)
        profile = AGE_TIER_LIMITS[age_tier]
        horizon_spec = self.parse_fossil_horizon(req.target_horizon)

        diagnostics: list[PrefValidationDiagnostic] = []
        split_recommended = req.group_size > profile.recommended_max_group
        cohort_count = 1
        if split_recommended:
            cohort_count = math.ceil(req.group_size / profile.recommended_max_group)
            diagnostics.append(
                PrefValidationDiagnostic(
                    code="COHORT_SPLIT_RECOMMENDED",
                    message=(
                        f"Group size {req.group_size} exceeds recommended limit "
                        f"{profile.recommended_max_group} for {age_tier.value}; "
                        f"split into {cohort_count} supervised cohorts."
                    ),
                    field_name="group_size",
                )
            )

        normalized_prefs = tuple(
            dict.fromkeys(
                self.normalize_lithology(item)
                for item in req.preferred_lithologies
                if str(item).strip()
            )
        )
        if not normalized_prefs and horizon_spec.lithology != "mixed_lithology":
            normalized_prefs = (horizon_spec.lithology,)

        return PreparedFieldIntent(
            leader_id=req.leader_id,
            group_size=req.group_size,
            age_tier=age_tier,
            tier_profile=profile,
            horizon_spec=horizon_spec,
            inspection_utc=req.inspection_utc,
            top_k=req.top_k,
            preferred_lithologies=normalized_prefs,
            split_cohort_recommended=split_recommended,
            cohort_count=cohort_count,
            diagnostics=tuple(diagnostics),
        )

    def compute_horizon_alignment(
        self,
        intent: PreparedFieldIntent,
        candidate_horizon: FossilHorizonSpec,
        candidate_lithology: str,
        candidate_era: str,
    ) -> float:
        """Score lexical and stratigraphic alignment between target intent and candidate outcrop."""
        score = 0.0
        target = intent.horizon_spec
        if target.geologic_era != "mixed_era" and candidate_era == target.geologic_era:
            score += 0.45
        if target.lithology != "mixed_lithology" and candidate_lithology == target.lithology:
            score += 0.30
        elif candidate_lithology in intent.preferred_lithologies:
            score += 0.20
        if target.target_taxon != "general_fossil" and candidate_horizon.target_taxon == target.target_taxon:
            score += 0.25
        return round(min(1.0, score), 6)

    def parse_candidates(
        self,
        intent: PreparedFieldIntent,
        raw_outcrops: Sequence[Mapping[str, Any]],
        strict_capacity_filter: bool = True,
    ) -> tuple[list[ParsedOutcropCandidate], list[dict[str, str]]]:
        """Validate candidate outcrop payloads and compute alignment/safety flags."""
        parsed: list[ParsedOutcropCandidate] = []
        rejected: list[dict[str, str]] = []

        for idx, item in enumerate(raw_outcrops):
            stop_id = str(item.get("stop_id", f"IDX-{idx}")).strip()
            try:
                outcrop_name = str(item.get("outcrop_name", "")).strip()
                if not stop_id or not outcrop_name:
                    raise LeaderPrepError("stop_id and outcrop_name are required.")
                lithology = self.normalize_lithology(str(item.get("lithology", "")))
                era = str(item.get("geologic_era", "")).strip().lower() or "unknown"
                horizon_raw = str(item.get("fossil_horizon", f"{era}_{lithology}")).strip()
                horizon_spec = self.parse_fossil_horizon(horizon_raw)
                diff_tier = self.resolve_age_tier(str(item.get("difficulty_tier", "middle_school")))
                max_cap = int(item.get("max_group_capacity", 0))
                slope_dip = float(item["slope_dip_deg"])
                moisture = float(item["cliff_moisture_pct"])
                elevation = float(item["trail_elevation_m"])
                scree = float(item.get("scree_index", 0.2))
                visibility = float(item.get("visibility_score", 0.5))
                logits = tuple(float(v) for v in item.get("aspect_logits", (1.0, 0.5, 0.0)))
                if not logits:
                    raise LeaderPrepError("aspect_logits must be non-empty.")
                for val in (slope_dip, moisture, elevation, scree, visibility, *logits):
                    if not math.isfinite(val):
                        raise LeaderPrepError("Non-finite telemetry value encountered.")
            except (KeyError, TypeError, ValueError, LeaderPrepError) as exc:
                rejected.append({"stop_id": stop_id, "reason": f"MALFORMED_CANDIDATE: {exc}"})
                continue

            diff_profile = AGE_TIER_LIMITS[diff_tier]
            capacity_fit = max_cap >= intent.group_size
            safety_fit = (
                diff_profile.rank_level <= intent.tier_profile.rank_level
                and slope_dip <= intent.tier_profile.max_slope_dip_deg
                and scree <= intent.tier_profile.max_scree_index
            )
            if strict_capacity_filter and not capacity_fit:
                rejected.append(
                    {
                        "stop_id": stop_id,
                        "reason": f"CAPACITY_EXCEEDED: group={intent.group_size} > max={max_cap}",
                    }
                )
                continue

            alignment = self.compute_horizon_alignment(intent, horizon_spec, lithology, era)
            closures = tuple(dict(c) for c in (item.get("closures") or ()))
            parsed.append(
                ParsedOutcropCandidate(
                    stop_id=stop_id,
                    outcrop_name=outcrop_name,
                    lithology=lithology,
                    geologic_era=era,
                    fossil_horizon=horizon_spec.horizon_code,
                    difficulty_tier=diff_tier,
                    max_group_capacity=max_cap,
                    slope_dip_deg=slope_dip,
                    cliff_moisture_pct=moisture,
                    trail_elevation_m=elevation,
                    scree_index=scree,
                    visibility_score=visibility,
                    aspect_logits=logits,
                    horizon_alignment=alignment,
                    capacity_fit=capacity_fit,
                    safety_fit=safety_fit,
                    closures=closures,
                )
            )

        return parsed, rejected
