"""Deduplication store backed by seen_posts.json."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, TypeVar
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

logger = logging.getLogger(__name__)

T = TypeVar("T")

_FB_TRACKING_PARAMS = frozenset(
    {
        "fbclid",
        "__tn__",
        "ref",
        "mibextid",
        "rdid",
        "share_url",
    }
)


def _is_tracking_param(name: str) -> bool:
    return name in _FB_TRACKING_PARAMS or name.startswith("__cft__")


def normalize_post_key(
    post_id: str | None = None,
    post_url: str | None = None,
) -> str:
    """Return a canonical deduplication key from a post ID or URL."""
    if post_id and post_id.strip():
        return post_id.strip()

    if post_url and post_url.strip():
        parsed = urlparse(post_url.strip())
        if parsed.scheme and parsed.netloc:
            clean_query = [
                (k, v)
                for k, v in parse_qsl(parsed.query, keep_blank_values=False)
                if not _is_tracking_param(k)
            ]
            clean_path = parsed.path.rstrip("/") or "/"
            return urlunparse(
                (
                    parsed.scheme.lower(),
                    parsed.netloc.lower(),
                    clean_path,
                    "",
                    urlencode(clean_query, doseq=True),
                    "",
                )
            )
        return post_url.strip()

    raise ValueError("Either post_id or post_url must be provided and non-empty.")


def atomic_write_json(file_path: Path, payload: dict[str, Any]) -> None:
    """Atomically write a JSON dictionary to disk."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=file_path.parent,
            prefix=f".{file_path.stem}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = tmp_file.name
            json.dump(payload, tmp_file, ensure_ascii=False, indent=2)
            tmp_file.write("\n")
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, file_path)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


class SeenPostsStore:
    """Persistent store for tracking already-notified Facebook posts."""

    SCHEMA_VERSION = 1

    def __init__(
        self,
        file_path: str | Path = "seen_posts.json",
        max_entries: int = 500,
    ) -> None:
        if max_entries <= 0:
            raise ValueError("max_entries must be a positive integer.")
        self.file_path = Path(file_path)
        self.max_entries = max_entries
        self._seen: dict[str, dict[str, Any]] = {}
        self.load()

    def load(self) -> None:
        """Load seen post records from disk, safely handling missing or corrupt files."""
        if not self.file_path.exists():
            self._seen = {}
            return

        raw_text = self.file_path.read_text(encoding="utf-8").strip()
        if not raw_text:
            self._seen = {}
            return

        try:
            payload = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            self._backup_corrupt_file()
            logger.warning(
                "Corrupt seen posts file %s (%s); backed up and reset.",
                self.file_path,
                exc,
            )
            self._seen = {}
            return

        self._seen = self._parse_payload(payload)
        self._prune_if_needed()

    def _backup_corrupt_file(self) -> None:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup_path = self.file_path.with_name(
            f"{self.file_path.name}.corrupt.{timestamp}.bak"
        )
        try:
            shutil.copy2(self.file_path, backup_path)
        except OSError as exc:
            logger.warning("Failed to back up corrupt file %s: %s", self.file_path, exc)

    def _parse_payload(self, payload: Any) -> dict[str, dict[str, Any]]:
        if isinstance(payload, dict) and isinstance(payload.get("seen"), dict):
            parsed: dict[str, dict[str, Any]] = {}
            for key, meta in payload["seen"].items():
                if isinstance(key, str) and key.strip():
                    parsed[key.strip()] = meta if isinstance(meta, dict) else {}
            return parsed

        # Support legacy list format (e.g. ["post_1", "post_2"])
        if isinstance(payload, list):
            return {
                item.strip(): {"migrated_from_list": True}
                for item in payload
                if isinstance(item, str) and item.strip()
            }

        logger.warning(
            "Unexpected schema in %s; resetting seen posts state.",
            self.file_path,
        )
        return {}

    def _prune_if_needed(self) -> None:
        overflow = len(self._seen) - self.max_entries
        if overflow <= 0:
            return
        for oldest_key in list(self._seen.keys())[:overflow]:
            del self._seen[oldest_key]

    def is_seen(
        self,
        post_id: str | None = None,
        post_url: str | None = None,
    ) -> bool:
        """Return True if the post key is already recorded."""
        key = normalize_post_key(post_id=post_id, post_url=post_url)
        return key in self._seen

    def get_record(
        self,
        post_id: str | None = None,
        post_url: str | None = None,
    ) -> dict[str, Any] | None:
        """Return the stored metadata dictionary for a post key, if present."""
        key = normalize_post_key(post_id=post_id, post_url=post_url)
        record = self._seen.get(key)
        return dict(record) if record is not None else None

    def filter_unseen(
        self,
        posts: Iterable[T],
        key_fn: Callable[[T], tuple[str | None, str | None]],
    ) -> list[T]:
        """Return unseen posts while also deduplicating within the current batch."""
        unseen: list[T] = []
        batch_keys: set[str] = set()
        for post in posts:
            post_id, post_url = key_fn(post)
            key = normalize_post_key(post_id=post_id, post_url=post_url)
            if key in self._seen or key in batch_keys:
                continue
            batch_keys.add(key)
            unseen.append(post)
        return unseen

    def mark_seen(
        self,
        post_id: str | None = None,
        post_url: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Record a post as seen in memory and enforce max_entries."""
        key = normalize_post_key(post_id=post_id, post_url=post_url)
        record: dict[str, Any] = {
            "seen_at": datetime.now(timezone.utc).isoformat(),
        }
        if post_url:
            record["url"] = post_url
        if metadata:
            record.update(metadata)

        # Refresh insertion order so recently seen keys are kept on prune.
        self._seen.pop(key, None)
        self._seen[key] = record
        self._prune_if_needed()
        return key

    def save(self) -> None:
        """Atomically persist seen posts to disk."""
        payload = {
            "version": self.SCHEMA_VERSION,
            "seen": self._seen,
        }
        atomic_write_json(self.file_path, payload)

    def __len__(self) -> int:
        return len(self._seen)
