"""Main entrypoint and orchestration loop for fb_tg_notifier."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import time

from dotenv import load_dotenv
import requests

from src.dedup import SeenPostsStore
from src.fb_fetcher import DEFAULT_RSS_URL, FacebookFetchError, FacebookRssFetcher
from src.telegram_notifier import (
    DEFAULT_EXCERPT_MAX_CHARS,
    TelegramNotificationError,
    TelegramNotifier,
    excerpt_text,
    format_post_message,
)

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FEEDS_FILENAME = "feeds.json"
DEFAULT_MAX_POST_AGE_DAYS = 3.0
SECONDS_PER_DAY = 86400


def is_post_expired(
    creation_time: int | None,
    max_age_days: float | None,
    now_ts: float | None = None,
) -> bool:
    """Return True when a post was published at least max_age_days ago."""
    if creation_time is None or max_age_days is None or max_age_days <= 0:
        return False
    reference_ts = time.time() if now_ts is None else now_ts
    return (reference_ts - creation_time) >= (max_age_days * SECONDS_PER_DAY)


@dataclass(frozen=True)
class FeedSource:
    """Single RSS feed source monitored by the notifier."""

    name: str
    rss_url: str
    enabled: bool = True
    chat_id: str | None = None


def load_feeds_from_file(path: Path) -> list[FeedSource]:
    """Load RSS feed definitions from a JSON array file."""
    raw_text = path.read_text(encoding="utf-8")
    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in feeds config {path}: {exc}") from exc

    if not isinstance(payload, list):
        raise ValueError(f"Feeds config {path} must contain a JSON array.")

    feeds: list[FeedSource] = []
    for index, entry in enumerate(payload):
        if not isinstance(entry, dict):
            raise ValueError(f"Feed entry #{index + 1} in {path} must be a JSON object.")

        name = str(entry.get("name", "")).strip()
        rss_url = str(entry.get("rss_url", "")).strip()
        if not name or not rss_url:
            raise ValueError(
                f"Feed entry #{index + 1} in {path} must define non-empty 'name' and 'rss_url'."
            )

        raw_enabled = entry.get("enabled", True)
        if not isinstance(raw_enabled, bool):
            raise ValueError(
                f"Feed entry #{index + 1} in {path} has non-boolean 'enabled' value."
            )

        raw_chat_id = entry.get("chat_id")
        chat_id = str(raw_chat_id).strip() if raw_chat_id is not None else None
        if chat_id == "":
            chat_id = None

        feeds.append(
            FeedSource(
                name=name,
                rss_url=rss_url,
                enabled=raw_enabled,
                chat_id=chat_id,
            )
        )

    return feeds


@dataclass(frozen=True)
class AppConfig:
    """Application settings loaded from environment variables and feeds config."""

    fb_rss_url: str
    fb_page_name: str
    feeds: tuple[FeedSource, ...]
    feeds_file: Path | None
    check_interval_seconds: int
    seen_posts_file: Path
    seen_posts_max_entries: int
    excerpt_max_chars: int
    max_post_age_days: float
    telegram_bot_token: str
    telegram_chat_id: str
    request_timeout_seconds: float

    @classmethod
    def from_env(cls, require_notify_secrets: bool = True) -> AppConfig:
        load_dotenv(PROJECT_ROOT / ".env")

        def _get_int(name: str, default: int) -> int:
            raw = os.getenv(name, "").strip()
            return int(raw) if raw else default

        def _get_float(name: str, default: float) -> float:
            raw = os.getenv(name, "").strip()
            return float(raw) if raw else default

        fb_rss_url = os.getenv("FB_RSS_URL", DEFAULT_RSS_URL).strip()
        fb_page_name = os.getenv("FB_PAGE_NAME", "[#KCG臉書]").strip()

        feeds_env = os.getenv("FEEDS_FILE", "").strip()
        default_feeds_path = PROJECT_ROOT / DEFAULT_FEEDS_FILENAME
        feeds_file: Path | None = None
        if feeds_env:
            candidate = Path(feeds_env)
            feeds_file = candidate if candidate.is_absolute() else PROJECT_ROOT / candidate
            if not feeds_file.exists():
                raise FileNotFoundError(f"Feeds config file not found: {feeds_file}")
            feeds = tuple(load_feeds_from_file(feeds_file))
        elif default_feeds_path.exists():
            feeds_file = default_feeds_path
            feeds = tuple(load_feeds_from_file(feeds_file))
        else:
            feeds = (FeedSource(name=fb_page_name, rss_url=fb_rss_url),)

        tg_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
        tg_chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()

        if require_notify_secrets:
            missing: list[str] = []
            if not tg_token:
                missing.append("TELEGRAM_BOT_TOKEN")
            needs_default_chat = any(f.enabled and not f.chat_id for f in feeds) or not feeds
            if needs_default_chat and not tg_chat_id:
                missing.append("TELEGRAM_CHAT_ID")
            if missing:
                raise ValueError(
                    f"Missing required environment variable(s): {', '.join(missing)}"
                )

        seen_raw = Path(os.getenv("SEEN_POSTS_FILE", "seen_posts.json").strip())
        seen_path = seen_raw if seen_raw.is_absolute() else PROJECT_ROOT / seen_raw
        excerpt_max_chars = _get_int("EXCERPT_MAX_CHARS", DEFAULT_EXCERPT_MAX_CHARS)
        if excerpt_max_chars <= 0:
            raise ValueError("EXCERPT_MAX_CHARS must be a positive integer.")
        max_post_age_days = _get_float("MAX_POST_AGE_DAYS", DEFAULT_MAX_POST_AGE_DAYS)
        if max_post_age_days < 0:
            raise ValueError("MAX_POST_AGE_DAYS must be non-negative.")

        return cls(
            fb_rss_url=fb_rss_url,
            fb_page_name=fb_page_name,
            feeds=feeds,
            feeds_file=feeds_file,
            check_interval_seconds=_get_int("CHECK_INTERVAL_SECONDS", 3600),
            seen_posts_file=seen_path,
            seen_posts_max_entries=_get_int("SEEN_POSTS_MAX_ENTRIES", 500),
            excerpt_max_chars=excerpt_max_chars,
            max_post_age_days=max_post_age_days,
            telegram_bot_token=tg_token,
            telegram_chat_id=tg_chat_id,
            request_timeout_seconds=_get_float("REQUEST_TIMEOUT_SECONDS", 15.0),
        )


def run_once(
    fetcher: FacebookRssFetcher,
    store: SeenPostsStore,
    notifier: TelegramNotifier | None,
    page_name: str,
    excerpt_max_chars: int = DEFAULT_EXCERPT_MAX_CHARS,
    max_post_age_days: float | None = DEFAULT_MAX_POST_AGE_DAYS,
    now_ts: float | None = None,
    dry_run: bool = False,
    seed_only: bool = False,
) -> int:
    """Fetch latest posts, excerpt unseen ones, and send Telegram notifications."""
    posts = fetcher.fetch_latest_posts()
    unseen_posts = store.filter_unseen(posts, lambda p: (p.post_id, p.url))

    if not unseen_posts:
        logger.info("[%s] No new posts found.", page_name)
        return 0

    if seed_only:
        for post in unseen_posts:
            store.mark_seen(
                post_id=post.post_id,
                post_url=post.url,
                metadata={
                    "published_at": post.published_at,
                    "feed": page_name,
                    "seeded": True,
                },
            )
        store.save()
        logger.info("[%s] Seeded %d existing post(s) as seen.", page_name, len(unseen_posts))
        return len(unseen_posts)

    reference_ts = time.time() if now_ts is None else now_ts
    notified_count = 0
    for post in unseen_posts:
        skip_reason: str | None = None
        if not post.text or not post.text.strip():
            skip_reason = "empty_text"
        elif is_post_expired(post.creation_time, max_post_age_days, now_ts=reference_ts):
            skip_reason = "too_old"

        if skip_reason is not None:
            logger.info(
                "[%s] Skipping post %s (%s, published_at=%s)",
                page_name,
                post.post_id,
                skip_reason,
                post.published_at,
            )
            if dry_run:
                print(
                    f"[DRY-RUN] [{page_name}] Skipping ({skip_reason}) "
                    f"post_id={post.post_id} | published_at={post.published_at}"
                )
            else:
                store.mark_seen(
                    post_id=post.post_id,
                    post_url=post.url,
                    metadata={
                        "published_at": post.published_at,
                        "feed": page_name,
                        "skipped": skip_reason,
                    },
                )
                store.save()
            continue

        excerpt = excerpt_text(post.text, max_chars=excerpt_max_chars)

        if dry_run or notifier is None:
            preview = format_post_message(
                content=post.text,
                post_url=post.url,
                page_name=page_name,
                published_at=post.published_at,
                excerpt_max_chars=excerpt_max_chars,
            )
            print(
                f"[DRY-RUN] [{page_name}] post_id={post.post_id} | published_at={post.published_at}"
            )
            print(f"  url: {post.url}")
            print(f"  excerpt ({len(excerpt)} chars):\n{excerpt}")
            print(f"  telegram_preview:\n{preview}")
            notified_count += 1
            continue

        notifier.send_post_notification(
            content=post.text,
            post_url=post.url,
            page_name=page_name,
            published_at=post.published_at,
            excerpt_max_chars=excerpt_max_chars,
            disable_web_page_preview=True,
        )
        store.mark_seen(
            post_id=post.post_id,
            post_url=post.url,
            metadata={"published_at": post.published_at, "feed": page_name},
        )
        store.save()
        notified_count += 1
        logger.info("[%s] Notified and recorded post %s", page_name, post.post_id)

    return notified_count


def run_feeds_once(
    feeds: Sequence[FeedSource],
    store: SeenPostsStore,
    notifier: TelegramNotifier | None,
    excerpt_max_chars: int = DEFAULT_EXCERPT_MAX_CHARS,
    max_post_age_days: float | None = DEFAULT_MAX_POST_AGE_DAYS,
    now_ts: float | None = None,
    timeout_seconds: float = 20.0,
    dry_run: bool = False,
    seed_only: bool = False,
    http_session: requests.Session | None = None,
    notifier_factory: Callable[[str], TelegramNotifier] | None = None,
) -> tuple[int, int]:
    """Process all enabled feeds once, isolating errors per feed."""
    enabled_feeds = [feed for feed in feeds if feed.enabled]
    if not enabled_feeds:
        logger.warning("No enabled feeds configured.")
        return 0, 0

    own_session = http_session is None
    session = http_session or requests.Session()
    notifiers_by_chat: dict[str, TelegramNotifier] = {}
    if notifier is not None:
        notifiers_by_chat[notifier.chat_id] = notifier

    total_processed = 0
    failure_count = 0
    try:
        for feed in enabled_feeds:
            feed_notifier = notifier
            if not (dry_run or seed_only) and feed.chat_id:
                feed_notifier = notifiers_by_chat.get(feed.chat_id)
                if feed_notifier is None and notifier_factory is not None:
                    feed_notifier = notifier_factory(feed.chat_id)
                    notifiers_by_chat[feed.chat_id] = feed_notifier

            fetcher = FacebookRssFetcher(
                rss_url=feed.rss_url,
                timeout_seconds=timeout_seconds,
                session=session,
            )
            try:
                count = run_once(
                    fetcher=fetcher,
                    store=store,
                    notifier=feed_notifier,
                    page_name=feed.name,
                    excerpt_max_chars=excerpt_max_chars,
                    max_post_age_days=max_post_age_days,
                    now_ts=now_ts,
                    dry_run=dry_run,
                    seed_only=seed_only,
                )
                total_processed += count
            except (FacebookFetchError, TelegramNotificationError) as exc:
                failure_count += 1
                logger.error("Feed [%s] (%s) failed: %s", feed.name, feed.rss_url, exc)
            except Exception:
                failure_count += 1
                logger.exception("Unexpected error on feed [%s] (%s).", feed.name, feed.rss_url)
    finally:
        if own_session:
            session.close()

    return total_processed, failure_count


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Track multiple RSS feeds (Facebook pages & websites) and notify via Telegram."
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run a single check cycle across all enabled feeds and exit.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Fetch and preview excerpts without sending Telegram messages or updating seen_posts.json.",
    )
    parser.add_argument(
        "--fetch-only",
        action="store_true",
        help="Only test fetching configured RSS feeds (no Telegram credentials required).",
    )
    parser.add_argument(
        "--init-seen",
        action="store_true",
        help="Mark all current items in enabled feeds as seen without sending Telegram notifications.",
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=None,
        help="Polling interval in seconds (overrides CHECK_INTERVAL_SECONDS).",
    )
    return parser


def _configure_logging() -> None:
    """Log to both console and a rotating file under logs/ for background runs."""
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "fb_tg_notifier.log"

    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    file_handler = RotatingFileHandler(
        log_file,
        maxBytes=1_000_000,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)

    handlers: list[logging.Handler] = [logging.StreamHandler(), file_handler]
    logging.basicConfig(level=logging.INFO, handlers=handlers, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")


def main() -> int:
    _configure_logging()
    args = _build_arg_parser().parse_args()

    if args.fetch_only:
        config = AppConfig.from_env(require_notify_secrets=False)
        enabled_feeds = [f for f in config.feeds if f.enabled]
        failures = 0
        with requests.Session() as session:
            for feed in enabled_feeds:
                print(f"=== {feed.name} ({feed.rss_url}) ===")
                fetcher = FacebookRssFetcher(
                    rss_url=feed.rss_url,
                    timeout_seconds=max(config.request_timeout_seconds, 20.0),
                    session=session,
                )
                try:
                    posts = fetcher.fetch_latest_posts()
                except FacebookFetchError as exc:
                    failures += 1
                    print(f"[ERROR] {exc}\n{'=' * 40}")
                    continue
                for post in posts:
                    print(f"post_id: {post.post_id}")
                    print(f"published_at: {post.published_at}")
                    print(f"url: {post.url}")
                    print(f"text:\n{post.text}\n{'-' * 40}")
        return 1 if failures else 0

    skip_notify = args.dry_run or args.init_seen
    config = AppConfig.from_env(require_notify_secrets=not skip_notify)
    interval = args.interval if args.interval is not None else config.check_interval_seconds
    if interval <= 0:
        raise ValueError("Polling interval must be a positive integer.")

    store = SeenPostsStore(
        file_path=config.seen_posts_file,
        max_entries=config.seen_posts_max_entries,
    )
    fetch_timeout = max(config.request_timeout_seconds, 20.0)

    with requests.Session() as session:
        notifier = (
            None
            if skip_notify or not (config.telegram_bot_token and config.telegram_chat_id)
            else TelegramNotifier(
                bot_token=config.telegram_bot_token,
                chat_id=config.telegram_chat_id,
                timeout_seconds=config.request_timeout_seconds,
                session=session,
            )
        )

        def _make_notifier(chat_id: str) -> TelegramNotifier:
            return TelegramNotifier(
                bot_token=config.telegram_bot_token,
                chat_id=chat_id,
                timeout_seconds=config.request_timeout_seconds,
                session=session,
            )

        if args.once or args.dry_run or args.init_seen:
            processed, failures = run_feeds_once(
                feeds=config.feeds,
                store=store,
                notifier=notifier,
                excerpt_max_chars=config.excerpt_max_chars,
                max_post_age_days=config.max_post_age_days,
                timeout_seconds=fetch_timeout,
                dry_run=args.dry_run,
                seed_only=args.init_seen,
                http_session=session,
                notifier_factory=_make_notifier,
            )
            if args.init_seen:
                print(f"Seeded {processed} unseen item(s) across configured feeds.")
            return 1 if failures else 0

        enabled_count = sum(1 for f in config.feeds if f.enabled)
        logger.info(
            "Starting fb_tg_notifier loop for %d enabled feed(s) (interval=%ds)",
            enabled_count,
            interval,
        )
        while True:
            _, failures = run_feeds_once(
                feeds=config.feeds,
                store=store,
                notifier=notifier,
                excerpt_max_chars=config.excerpt_max_chars,
                max_post_age_days=config.max_post_age_days,
                timeout_seconds=fetch_timeout,
                dry_run=False,
                seed_only=False,
                http_session=session,
                notifier_factory=_make_notifier,
            )
            if failures:
                logger.warning("Cycle completed with %d feed failure(s).", failures)
            time.sleep(interval)


if __name__ == "__main__":
    raise SystemExit(main())
