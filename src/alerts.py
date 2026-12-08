"""Failure alerting, cooldown tracking, and recovery notifications for feed runs."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import html
import json
import logging
from pathlib import Path
import time
from typing import Any

from src.dedup import atomic_write_json

logger = logging.getLogger(__name__)

_TAIPEI_TZ = timezone(timedelta(hours=8))
DEFAULT_FAILURE_THRESHOLD = 2
DEFAULT_COOLDOWN_SECONDS = 21600
_TELEGRAM_MAX_LEN = 4096
_ERROR_SNIPPET_MAX_CHARS = 200


@dataclass(frozen=True)
class FeedOutcome:
    """Execution result for a single monitored feed in one check cycle."""

    name: str
    url: str
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


@dataclass(frozen=True)
class AlertCandidate:
    """A feed failure that should trigger an alert notification."""

    name: str
    url: str
    consecutive_failures: int
    error: str


@dataclass(frozen=True)
class RecoveryCandidate:
    """A previously alerted feed that succeeded in the current cycle."""

    name: str
    url: str
    prior_failures: int


def _format_taipei_ts(now_ts: float | None = None) -> str:
    ts = time.time() if now_ts is None else now_ts
    return datetime.fromtimestamp(ts, tz=_TAIPEI_TZ).strftime("%Y-%m-%d %H:%M:%S (UTC+8)")


def _truncate_line(text: str, max_chars: int = _ERROR_SNIPPET_MAX_CHARS) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_chars:
        return cleaned
    return f"{cleaned[:max_chars].rstrip()}…"


def format_alert_message(
    alerts: Sequence[AlertCandidate],
    now_ts: float | None = None,
) -> str:
    """Format one or more feed failure alerts into an HTML-safe Telegram message."""
    if not alerts:
        raise ValueError("alerts must be non-empty.")

    lines = ["<b>⚠️ RSS / 爬蟲異常告警</b>"]
    for alert in alerts:
        safe_name = html.escape(alert.name, quote=False)
        safe_error = html.escape(_truncate_line(alert.error), quote=False)
        lines.append(
            f"• <b>{safe_name}</b>（連續失敗 {alert.consecutive_failures} 次）\n"
            f"  <code>{safe_error}</code>"
        )
    lines.append(f"🕒 {_format_taipei_ts(now_ts)}")

    message = "\n".join(lines)
    if len(message) <= _TELEGRAM_MAX_LEN:
        return message
    return f"{message[: _TELEGRAM_MAX_LEN - 1]}…"


def format_recovery_message(
    recoveries: Sequence[RecoveryCandidate],
    now_ts: float | None = None,
) -> str:
    """Format recovered feeds into an HTML-safe Telegram message."""
    if not recoveries:
        raise ValueError("recoveries must be non-empty.")

    lines = ["<b>✅ RSS / 爬蟲已恢復正常</b>"]
    for recovery in recoveries:
        safe_name = html.escape(recovery.name, quote=False)
        lines.append(
            f"• <b>{safe_name}</b>（先前連續失敗 {recovery.prior_failures} 次，現已恢復）"
        )
    lines.append(f"🕒 {_format_taipei_ts(now_ts)}")

    message = "\n".join(lines)
    if len(message) <= _TELEGRAM_MAX_LEN:
        return message
    return f"{message[: _TELEGRAM_MAX_LEN - 1]}…"


class AlertStateStore:
    """Persistent store tracking per-feed consecutive failures and alert cooldowns."""

    SCHEMA_VERSION = 1

    def __init__(
        self,
        file_path: str | Path = "alert_state.json",
        failure_threshold: int = DEFAULT_FAILURE_THRESHOLD,
        cooldown_seconds: int = DEFAULT_COOLDOWN_SECONDS,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be at least 1.")
        if cooldown_seconds < 0:
            raise ValueError("cooldown_seconds must be non-negative.")

        self.file_path = Path(file_path)
        self.failure_threshold = failure_threshold
        self.cooldown_seconds = cooldown_seconds
        self.last_dispatch_ok = True
        self._feeds: dict[str, dict[str, Any]] = {}
        self.load()

    def load(self) -> None:
        """Load alert state from disk, resetting safely if missing or invalid."""
        if not self.file_path.exists():
            self._feeds = {}
            return

        raw_text = self.file_path.read_text(encoding="utf-8").strip()
        if not raw_text:
            self._feeds = {}
            return

        try:
            payload = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            logger.warning("Corrupt alert state file %s (%s); resetting.", self.file_path, exc)
            self._feeds = {}
            return

        if not isinstance(payload, dict) or not isinstance(payload.get("feeds"), dict):
            logger.warning("Unexpected schema in %s; resetting alert state.", self.file_path)
            self._feeds = {}
            return

        parsed: dict[str, dict[str, Any]] = {}
        for name, state in payload["feeds"].items():
            if isinstance(name, str) and name.strip() and isinstance(state, dict):
                parsed[name.strip()] = dict(state)
        self._feeds = parsed

    def evaluate(
        self,
        outcomes: Sequence[FeedOutcome],
        now_ts: float | None = None,
    ) -> tuple[list[AlertCandidate], list[RecoveryCandidate]]:
        """Update failure counters from outcomes and return alerts/recoveries to send."""
        ts = time.time() if now_ts is None else now_ts
        alerts: list[AlertCandidate] = []
        recoveries: list[RecoveryCandidate] = []

        for outcome in outcomes:
            existing = self._feeds.get(outcome.name)

            if outcome.ok:
                if existing and existing.get("alerted") is True:
                    recoveries.append(
                        RecoveryCandidate(
                            name=outcome.name,
                            url=outcome.url,
                            prior_failures=int(existing.get("consecutive_failures") or 0),
                        )
                    )
                elif existing is not None:
                    # Had transient failures below threshold; clear quietly on recovery.
                    self._feeds.pop(outcome.name, None)
                continue

            prev_failures = int(existing.get("consecutive_failures") or 0) if existing else 0
            failures = prev_failures + 1
            was_alerted = bool(existing.get("alerted")) if existing else False
            last_alert_at = existing.get("last_alert_at") if existing else None
            error_text = outcome.error or "Unknown error"

            self._feeds[outcome.name] = {
                "url": outcome.url,
                "consecutive_failures": failures,
                "alerted": was_alerted,
                "last_alert_at": last_alert_at,
                "last_error": error_text,
                "last_failure_at": ts,
            }

            if failures < self.failure_threshold:
                continue

            cooldown_elapsed = (
                not was_alerted
                or last_alert_at is None
                or (ts - float(last_alert_at)) >= self.cooldown_seconds
            )
            if cooldown_elapsed:
                alerts.append(
                    AlertCandidate(
                        name=outcome.name,
                        url=outcome.url,
                        consecutive_failures=failures,
                        error=error_text,
                    )
                )

        return alerts, recoveries

    def mark_alerts_sent(
        self,
        feed_names: Sequence[str],
        now_ts: float | None = None,
    ) -> None:
        """Record that alert notifications succeeded for the given feeds."""
        ts = time.time() if now_ts is None else now_ts
        for name in feed_names:
            entry = self._feeds.get(name)
            if entry is not None:
                entry["alerted"] = True
                entry["last_alert_at"] = ts

    def mark_recoveries_sent(self, feed_names: Sequence[str]) -> None:
        """Clear alert state for recovered feeds after recovery notification succeeds."""
        for name in feed_names:
            self._feeds.pop(name, None)

    def save(self) -> None:
        """Atomically persist alert state to disk."""
        payload = {
            "version": self.SCHEMA_VERSION,
            "feeds": self._feeds,
        }
        atomic_write_json(self.file_path, payload)

    def __len__(self) -> int:
        return len(self._feeds)
