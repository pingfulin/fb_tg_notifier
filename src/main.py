"""Main entrypoint and orchestration loop for fb_tg_notifier."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import time

from dotenv import load_dotenv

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


@dataclass(frozen=True)
class AppConfig:
    """Application settings loaded from environment variables."""

    fb_rss_url: str
    fb_page_name: str
    check_interval_seconds: int
    seen_posts_file: Path
    seen_posts_max_entries: int
    excerpt_max_chars: int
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

        tg_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
        tg_chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()

        if require_notify_secrets:
            missing = [
                k
                for k, v in (
                    ("TELEGRAM_BOT_TOKEN", tg_token),
                    ("TELEGRAM_CHAT_ID", tg_chat_id),
                )
                if not v
            ]
            if missing:
                raise ValueError(
                    f"Missing required environment variable(s): {', '.join(missing)}"
                )

        seen_raw = Path(os.getenv("SEEN_POSTS_FILE", "seen_posts.json").strip())
        seen_path = seen_raw if seen_raw.is_absolute() else PROJECT_ROOT / seen_raw
        excerpt_max_chars = _get_int("EXCERPT_MAX_CHARS", DEFAULT_EXCERPT_MAX_CHARS)
        if excerpt_max_chars <= 0:
            raise ValueError("EXCERPT_MAX_CHARS must be a positive integer.")

        return cls(
            fb_rss_url=os.getenv("FB_RSS_URL", DEFAULT_RSS_URL).strip(),
            fb_page_name=os.getenv("FB_PAGE_NAME", "[#KCG臉書]").strip(),
            check_interval_seconds=_get_int("CHECK_INTERVAL_SECONDS", 3600),
            seen_posts_file=seen_path,
            seen_posts_max_entries=_get_int("SEEN_POSTS_MAX_ENTRIES", 500),
            excerpt_max_chars=excerpt_max_chars,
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
    dry_run: bool = False,
) -> int:
    """Fetch latest posts, excerpt unseen ones, and send Telegram notifications."""
    posts = fetcher.fetch_latest_posts()
    unseen_posts = store.filter_unseen(posts, lambda p: (p.post_id, p.url))

    if not unseen_posts:
        logger.info("No new posts found.")
        return 0

    notified_count = 0
    for post in unseen_posts:
        if not post.text or not post.text.strip():
            logger.info("Skipping empty-text post %s", post.post_id)
            if dry_run:
                print(f"[DRY-RUN] Skipping empty-text post_id={post.post_id}")
            else:
                store.mark_seen(
                    post_id=post.post_id,
                    post_url=post.url,
                    metadata={"published_at": post.published_at, "skipped": "empty_text"},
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
            print(f"[DRY-RUN] post_id={post.post_id} | published_at={post.published_at}")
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
            metadata={"published_at": post.published_at},
        )
        store.save()
        notified_count += 1
        logger.info("Notified and recorded post %s", post.post_id)

    return notified_count


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Track Facebook page posts and notify via Telegram with content excerpts."
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run a single check cycle and exit.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Fetch and preview excerpts without sending Telegram messages or updating seen_posts.json.",
    )
    parser.add_argument(
        "--fetch-only",
        action="store_true",
        help="Only test fetching Facebook posts (no Telegram credentials required).",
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
        fetcher = FacebookRssFetcher(
            rss_url=config.fb_rss_url,
            timeout_seconds=max(config.request_timeout_seconds, 20.0),
        )
        posts = fetcher.fetch_latest_posts()
        for post in posts:
            print(f"post_id: {post.post_id}")
            print(f"published_at: {post.published_at}")
            print(f"url: {post.url}")
            print(f"text:\n{post.text}\n{'-' * 40}")
        return 0

    config = AppConfig.from_env(require_notify_secrets=not args.dry_run)
    interval = args.interval if args.interval is not None else config.check_interval_seconds
    if interval <= 0:
        raise ValueError("Polling interval must be a positive integer.")

    fetcher = FacebookRssFetcher(
        rss_url=config.fb_rss_url,
        timeout_seconds=max(config.request_timeout_seconds, 20.0),
    )
    store = SeenPostsStore(
        file_path=config.seen_posts_file,
        max_entries=config.seen_posts_max_entries,
    )
    notifier = (
        None
        if args.dry_run
        else TelegramNotifier(
            bot_token=config.telegram_bot_token,
            chat_id=config.telegram_chat_id,
            timeout_seconds=config.request_timeout_seconds,
        )
    )

    if args.once or args.dry_run:
        run_once(
            fetcher=fetcher,
            store=store,
            notifier=notifier,
            page_name=config.fb_page_name,
            excerpt_max_chars=config.excerpt_max_chars,
            dry_run=args.dry_run,
        )
        return 0

    logger.info(
        "Starting fb_tg_notifier loop for %s (interval=%ds)",
        config.fb_rss_url,
        interval,
    )
    while True:
        try:
            run_once(
                fetcher=fetcher,
                store=store,
                notifier=notifier,
                page_name=config.fb_page_name,
                excerpt_max_chars=config.excerpt_max_chars,
                dry_run=False,
            )
        except (FacebookFetchError, TelegramNotificationError) as exc:
            logger.error("Cycle failed: %s", exc)
        except Exception:
            logger.exception("Unexpected error during check cycle.")
        time.sleep(interval)


if __name__ == "__main__":
    raise SystemExit(main())
