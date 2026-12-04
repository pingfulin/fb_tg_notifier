"""Telegram Bot notification sender."""

from __future__ import annotations

import html
import logging
import re
import time
from typing import Any

import requests

logger = logging.getLogger(__name__)

TELEGRAM_API_BASE = "https://api.telegram.org"
TELEGRAM_MAX_MESSAGE_LENGTH = 4096
DEFAULT_EXCERPT_MAX_CHARS = 100
_TIMESTAMP_RE = re.compile(
    r"^\d{4}-(\d{2})-(\d{2})\s+(\d{2}:\d{2})(?::\d{2})?(?:\s*\(UTC[+-]\d+\))?$"
)


class TelegramNotificationError(RuntimeError):
    """Raised when sending a Telegram notification fails permanently."""


def format_compact_time(published_at: str) -> str:
    """Format a timestamp string into compact MM/DD HH:MM form when possible."""
    raw = published_at.strip()
    match = _TIMESTAMP_RE.match(raw)
    if match:
        month, day, hhmm = match.groups()
        return f"{month}/{day} {hhmm}"
    return raw


def excerpt_text(text: str, max_chars: int = DEFAULT_EXCERPT_MAX_CHARS) -> str:
    """Normalize lines and take up to the first max_chars characters of text."""
    if max_chars <= 0:
        raise ValueError("max_chars must be a positive integer.")

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    cleaned = "\n".join(lines)
    if len(cleaned) <= max_chars:
        return cleaned

    truncated = cleaned[:max_chars].rstrip()
    return f"{truncated}…"


def format_post_message(
    content: str,
    post_url: str,
    page_name: str = "[#KCG臉書]",
    published_at: str | None = None,
    excerpt_max_chars: int = DEFAULT_EXCERPT_MAX_CHARS,
) -> str:
    """Format a Facebook post excerpt into an HTML-safe Telegram message."""
    excerpt = excerpt_text(content, max_chars=excerpt_max_chars)
    clean_url = post_url.strip()
    if not excerpt:
        raise ValueError("content must be non-empty.")
    if not clean_url:
        raise ValueError("post_url must be non-empty.")

    safe_page = html.escape(page_name.strip() or "[#KCG臉書]", quote=False)
    safe_excerpt = html.escape(excerpt, quote=False)
    safe_url = html.escape(clean_url, quote=True)

    lines = [
        f"<b>{safe_page}</b>",
        f"<blockquote expandable>{safe_excerpt}</blockquote>",
    ]
    if published_at and published_at.strip():
        safe_time = html.escape(format_compact_time(published_at), quote=False)
        lines.append(f"🕒 {safe_time}")
    lines.append(f'🔗 <a href="{safe_url}">查看原貼文</a>')

    message = "\n".join(lines)

    if len(message) <= TELEGRAM_MAX_MESSAGE_LENGTH:
        return message

    overhead = len(message) - len(safe_excerpt)
    allowed = max(1, TELEGRAM_MAX_MESSAGE_LENGTH - overhead - 1)
    return message.replace(safe_excerpt, f"{safe_excerpt[:allowed]}…", 1)


class TelegramNotifier:
    """Send notifications via the Telegram Bot HTTP API."""

    def __init__(
        self,
        bot_token: str,
        chat_id: str,
        timeout_seconds: float = 15.0,
        max_retries: int = 3,
        retry_delay_seconds: float = 1.5,
        session: requests.Session | None = None,
    ) -> None:
        if not bot_token or not bot_token.strip():
            raise ValueError("TELEGRAM_BOT_TOKEN must be non-empty.")
        if not chat_id or not str(chat_id).strip():
            raise ValueError("TELEGRAM_CHAT_ID must be non-empty.")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive.")
        if max_retries < 1:
            raise ValueError("max_retries must be at least 1.")

        self.bot_token = bot_token.strip()
        self.chat_id = str(chat_id).strip()
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.retry_delay_seconds = retry_delay_seconds
        self._session = session or requests.Session()

    @property
    def _send_message_url(self) -> str:
        return f"{TELEGRAM_API_BASE}/bot{self.bot_token}/sendMessage"

    def send_post_notification(
        self,
        content: str,
        post_url: str,
        page_name: str = "[#KCG臉書]",
        published_at: str | None = None,
        excerpt_max_chars: int = DEFAULT_EXCERPT_MAX_CHARS,
        disable_web_page_preview: bool = True,
    ) -> dict[str, Any]:
        """Format and send a post excerpt notification to Telegram."""
        message = format_post_message(
            content=content,
            post_url=post_url,
            page_name=page_name,
            published_at=published_at,
            excerpt_max_chars=excerpt_max_chars,
        )
        return self.send_message(
            text=message,
            parse_mode="HTML",
            disable_web_page_preview=disable_web_page_preview,
        )

    def send_message(
        self,
        text: str,
        parse_mode: str | None = "HTML",
        disable_web_page_preview: bool = True,
    ) -> dict[str, Any]:
        """Send a raw message via Telegram sendMessage API with bounded retries."""
        if not text or not text.strip():
            raise ValueError("Message text must be non-empty.")
        if len(text) > TELEGRAM_MAX_MESSAGE_LENGTH:
            raise ValueError(
                f"Message length ({len(text)}) exceeds Telegram limit ({TELEGRAM_MAX_MESSAGE_LENGTH})."
            )

        payload: dict[str, Any] = {
            "chat_id": self.chat_id,
            "text": text,
            "disable_web_page_preview": disable_web_page_preview,
        }
        if parse_mode:
            payload["parse_mode"] = parse_mode

        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self._session.post(
                    self._send_message_url,
                    json=payload,
                    timeout=self.timeout_seconds,
                )
            except requests.RequestException as exc:
                last_error = exc
                logger.warning(
                    "Telegram request error (attempt %d/%d): %s",
                    attempt,
                    self.max_retries,
                    exc,
                )
                if attempt < self.max_retries:
                    time.sleep(self.retry_delay_seconds * attempt)
                continue

            data = self._safe_json(response)

            if response.status_code == 200 and data.get("ok") is True:
                return data

            description = data.get("description") or response.text or f"HTTP {response.status_code}"

            if response.status_code == 429 and attempt < self.max_retries:
                retry_after = self._extract_retry_after(data)
                logger.warning(
                    "Telegram rate limited (429); sleeping %ss before retry (%d/%d).",
                    retry_after,
                    attempt,
                    self.max_retries,
                )
                time.sleep(retry_after)
                last_error = TelegramNotificationError(description)
                continue

            if response.status_code >= 500 and attempt < self.max_retries:
                logger.warning(
                    "Telegram server error (%d): %s (attempt %d/%d).",
                    response.status_code,
                    description,
                    attempt,
                    self.max_retries,
                )
                time.sleep(self.retry_delay_seconds * attempt)
                last_error = TelegramNotificationError(description)
                continue

            raise TelegramNotificationError(
                f"Telegram API error (status={response.status_code}): {description}"
            )

        raise TelegramNotificationError(
            f"Failed to send Telegram message after {self.max_retries} attempts: {last_error}"
        )

    @staticmethod
    def _safe_json(response: requests.Response) -> dict[str, Any]:
        try:
            parsed = response.json()
            return parsed if isinstance(parsed, dict) else {}
        except ValueError:
            return {}

    @staticmethod
    def _extract_retry_after(data: dict[str, Any]) -> float:
        params = data.get("parameters")
        if isinstance(params, dict):
            raw = params.get("retry_after")
            if isinstance(raw, (int, float)) and raw > 0:
                return float(min(raw, 60))
        return 2.0
