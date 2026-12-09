"""Half-open UTC [start, end) post-rain rockfall hazard window exclusion and cache service."""

from __future__ import annotations

import hashlib
import json
import threading
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping, Sequence

from ..outcrop_match_ranker.contracts import CalibratedOutcropScore
from .contracts import (
    ClosureWindow,
    OutcropHazardAssessment,
    QuarantinedClosureRecord,
    RockfallRerankError,
    RockfallRerankResult,
)


class RockfallWinReranker:
    """Excludes outcrops inside active [closure_start_utc, closure_end_utc) rockfall windows."""

    def __init__(self, post_rain_buffer_minutes: int = 0) -> None:
        if post_rain_buffer_minutes < 0:
            raise RockfallRerankError("post_rain_buffer_minutes must be >= 0.")
        self._buffer_minutes = int(post_rain_buffer_minutes)
        self._active_config_hash = "bootstrap"
        self._cache: dict[str, RockfallRerankResult] = {}
        self._cache_hits = 0
        self._cache_misses = 0
        self._invalidations = 0
        self._lock = threading.RLock()

    @property
    def buffer_minutes(self) -> int:
        """Return active post-rain safety buffer applied to closure end timestamps."""
        return self._buffer_minutes

    @property
    def cache_stats(self) -> dict[str, int | str]:
        """Return cache telemetry for parsed closure schedules and reranked outputs."""
        return {
            "active_config_hash": self._active_config_hash,
            "buffer_minutes": self._buffer_minutes,
            "cache_entries": len(self._cache),
            "cache_hits": self._cache_hits,
            "cache_misses": self._cache_misses,
            "invalidations": self._invalidations,
        }

    def update_buffer(self, buffer_minutes: int, config_hash: str) -> None:
        """Update post-rain safety buffer and invalidate cached closure evaluations."""
        if buffer_minutes < 0:
            raise RockfallRerankError("post_rain_buffer_minutes must be >= 0.")
        with self._lock:
            self._buffer_minutes = int(buffer_minutes)
            self.invalidate_cache(config_hash)

    def invalidate_cache(self, new_config_hash: str) -> int:
        """Clear closure schedule cache when upstream geopark policy changes."""
        with self._lock:
            cleared = len(self._cache)
            self._cache.clear()
            self._active_config_hash = new_config_hash
            self._invalidations += 1
            return cleared

    @staticmethod
    def parse_utc_timestamp(raw_ts: str) -> datetime:
        """Parse an ISO-8601 timestamp string and normalize it strictly to UTC."""
        text = str(raw_ts or "").strip()
        if not text:
            raise RockfallRerankError("Timestamp string must not be empty.")
        if text.endswith("Z") or text.endswith("z"):
            text = text[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(text)
        except ValueError as exc:
            raise RockfallRerankError(f"Invalid ISO-8601 timestamp: {raw_ts!r}") from exc
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)

    @staticmethod
    def is_timestamp_in_half_open_window(
        inspect_dt: datetime,
        start_dt: datetime,
        end_dt: datetime,
    ) -> bool:
        """Return True iff inspect_dt falls within the half-open interval [start_dt, end_dt)."""
        return start_dt <= inspect_dt < end_dt

    def parse_closures(
        self,
        closure_records: Sequence[Mapping[str, Any]],
        buffer_minutes: int | None = None,
    ) -> tuple[dict[str, list[ClosureWindow]], list[QuarantinedClosureRecord], set[str]]:
        """Normalize raw closure dicts into UTC half-open windows and quarantine dirty entries."""
        eff_buffer = self._buffer_minutes if buffer_minutes is None else int(buffer_minutes)
        if eff_buffer < 0:
            raise RockfallRerankError("buffer_minutes must be >= 0.")

        windows_by_stop: dict[str, list[ClosureWindow]] = {}
        quarantined: list[QuarantinedClosureRecord] = []
        corrupt_stops: set[str] = set()

        for item in closure_records:
            stop_id = str(item.get("stop_id", "")).strip()
            raw_start = str(item.get("closure_start_utc", "")).strip()
            raw_end = str(item.get("closure_end_utc", "")).strip()
            reason = str(item.get("reason", "post_rain_rockfall")).strip() or "post_rain_rockfall"
            source = str(item.get("source", "park_sensor")).strip() or "park_sensor"

            if not stop_id:
                quarantined.append(
                    QuarantinedClosureRecord(
                        stop_id="UNKNOWN",
                        raw_start=raw_start,
                        raw_end=raw_end,
                        diagnostic_code="MISSING_STOP_ID",
                        detail="Closure entry missing stop_id.",
                    )
                )
                continue

            try:
                start_dt = self.parse_utc_timestamp(raw_start)
                end_dt = self.parse_utc_timestamp(raw_end)
            except RockfallRerankError as exc:
                corrupt_stops.add(stop_id)
                quarantined.append(
                    QuarantinedClosureRecord(
                        stop_id=stop_id,
                        raw_start=raw_start,
                        raw_end=raw_end,
                        diagnostic_code="MALFORMED_TIMESTAMP",
                        detail=str(exc),
                    )
                )
                continue

            if end_dt <= start_dt:
                corrupt_stops.add(stop_id)
                quarantined.append(
                    QuarantinedClosureRecord(
                        stop_id=stop_id,
                        raw_start=raw_start,
                        raw_end=raw_end,
                        diagnostic_code="INVERTED_OR_EMPTY_INTERVAL",
                        detail=f"closure_end_utc ({raw_end}) <= closure_start_utc ({raw_start}).",
                    )
                )
                continue

            buffered_end = end_dt + timedelta(minutes=eff_buffer)
            windows_by_stop.setdefault(stop_id, []).append(
                ClosureWindow(
                    stop_id=stop_id,
                    start_utc=start_dt,
                    end_utc=buffered_end,
                    reason=reason,
                    source=source,
                )
            )

        for stop_windows in windows_by_stop.values():
            stop_windows.sort(key=lambda w: (w.start_utc, w.end_utc))
        return windows_by_stop, quarantined, corrupt_stops

    def _build_cache_key(
        self,
        config_hash: str,
        inspect_iso: str,
        candidates: Sequence[CalibratedOutcropScore],
        closure_records: Sequence[Mapping[str, Any]],
        fail_safe_on_corrupt: bool,
    ) -> str:
        payload = {
            "config_hash": config_hash,
            "buffer_minutes": self._buffer_minutes,
            "inspect_iso": inspect_iso,
            "fail_safe": fail_safe_on_corrupt,
            "stop_ids": [c.stop_id for c in candidates],
            "closures": [dict(r) for r in closure_records],
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def filter_and_rerank(
        self,
        candidates: Sequence[CalibratedOutcropScore],
        inspection_utc: str,
        closure_records: Sequence[Mapping[str, Any]],
        config_hash: str | None = None,
        fail_safe_on_corrupt: bool = True,
    ) -> RockfallRerankResult:
        """Exclude candidates inside active [start, end) closures and return safe ranked pool."""
        effective_hash = config_hash or self._active_config_hash
        with self._lock:
            if effective_hash != self._active_config_hash:
                self.invalidate_cache(effective_hash)

            inspect_dt = self.parse_utc_timestamp(inspection_utc)
            inspect_iso = inspect_dt.isoformat().replace("+00:00", "Z")

            cache_key = self._build_cache_key(
                effective_hash,
                inspect_iso,
                candidates,
                closure_records,
                fail_safe_on_corrupt,
            )
            cached = self._cache.get(cache_key)
            if cached is not None:
                self._cache_hits += 1
                return RockfallRerankResult(
                    config_hash=cached.config_hash,
                    cache_status="HIT",
                    inspection_utc=cached.inspection_utc,
                    safe_candidates=cached.safe_candidates,
                    excluded_assessments=cached.excluded_assessments,
                    quarantined_closures=cached.quarantined_closures,
                )

            self._cache_misses += 1
            windows_by_stop, quarantined, corrupt_stops = self.parse_closures(closure_records)

            safe: list[CalibratedOutcropScore] = []
            excluded: list[OutcropHazardAssessment] = []

            for cand in candidates:
                active_hit: ClosureWindow | None = None
                for win in windows_by_stop.get(cand.stop_id, ()):
                    if self.is_timestamp_in_half_open_window(inspect_dt, win.start_utc, win.end_utc):
                        active_hit = win
                        break

                if active_hit is not None:
                    excluded.append(
                        OutcropHazardAssessment(
                            stop_id=cand.stop_id,
                            is_excluded=True,
                            reason_code=active_hit.reason,
                            matched_window_start=active_hit.start_utc.isoformat().replace("+00:00", "Z"),
                            matched_window_end=active_hit.end_utc.isoformat().replace("+00:00", "Z"),
                            effective_buffer_minutes=self._buffer_minutes,
                        )
                    )
                elif fail_safe_on_corrupt and cand.stop_id in corrupt_stops:
                    excluded.append(
                        OutcropHazardAssessment(
                            stop_id=cand.stop_id,
                            is_excluded=True,
                            reason_code="corrupt_closure_fail_safe",
                            effective_buffer_minutes=self._buffer_minutes,
                        )
                    )
                else:
                    safe.append(cand)

            result = RockfallRerankResult(
                config_hash=effective_hash,
                cache_status="MISS",
                inspection_utc=inspect_iso,
                safe_candidates=tuple(safe),
                excluded_assessments=tuple(excluded),
                quarantined_closures=tuple(quarantined),
            )
            self._cache[cache_key] = result
            return result
