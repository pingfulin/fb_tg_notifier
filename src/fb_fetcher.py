"""Facebook page post fetcher backed by an RSS feed (e.g. FetchRSS)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import html
from html.parser import HTMLParser
import logging
import re
import xml.etree.ElementTree as ET

import requests

logger = logging.getLogger(__name__)

DEFAULT_RSS_URL = (
    "https://fetchrss.com/rss/60e266a57e3f484aa667d972634d1b6231e5e45ae135cab2.xml"
)
_TAIPEI_TZ = timezone(timedelta(hours=8))
_INVISIBLE_CHARS_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\U000e0020-\U000e007f]+")
_MULTI_NEWLINES_RE = re.compile(r"\n{3,}")


class FacebookFetchError(RuntimeError):
    """Raised when fetching or parsing the RSS feed fails."""


@dataclass(frozen=True)
class FacebookPost:
    """Normalized representation of a Facebook fanpage post."""

    post_id: str
    url: str
    text: str
    creation_time: int | None = None
    published_at: str | None = None


class _DescriptionHTMLParser(HTMLParser):
    """Convert RSS HTML description snippets into clean plain text."""

    _BLOCK_TAGS = frozenset({"br", "p", "div", "li", "tr"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in ("p", "div", "li"):
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        self._parts.append(data)

    def handle_entityref(self, name: str) -> None:
        self._parts.append(html.unescape(f"&{name};"))

    def handle_charref(self, name: str) -> None:
        self._parts.append(html.unescape(f"&#{name};"))

    def get_text(self) -> str:
        raw = "".join(self._parts)
        raw = _INVISIBLE_CHARS_RE.sub("", raw)
        lines = [line.strip() for line in raw.splitlines()]
        cleaned = "\n".join(lines)
        cleaned = _MULTI_NEWLINES_RE.sub("\n\n", cleaned)
        return cleaned.strip()


def html_to_plain_text(raw_html: str) -> str:
    """Strip HTML tags and invisible unicode characters from an RSS description."""
    if not raw_html or not raw_html.strip():
        return ""
    parser = _DescriptionHTMLParser()
    parser.feed(raw_html)
    parser.close()
    return parser.get_text()


def _parse_pub_date(pub_date: str | None) -> tuple[int | None, str | None]:
    if not pub_date or not pub_date.strip():
        return None, None
    raw = pub_date.strip()
    dt: datetime | None = None
    try:
        dt = parsedate_to_datetime(raw)
    except (TypeError, ValueError):
        try:
            dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError:
            return None, raw

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    taipei_dt = dt.astimezone(_TAIPEI_TZ)
    return int(dt.timestamp()), taipei_dt.strftime("%Y-%m-%d %H:%M:%S (UTC+8)")


def parse_posts_from_rss(xml_bytes: bytes | str) -> list[FacebookPost]:
    """Parse FacebookPost items from an RSS 2.0 XML payload."""
    try:
        root = (
            ET.fromstring(xml_bytes)
            if isinstance(xml_bytes, (bytes, bytearray))
            else ET.fromstring(xml_bytes.encode("utf-8"))
        )
    except ET.ParseError as exc:
        raise FacebookFetchError(f"Invalid RSS XML payload: {exc}") from exc

    posts: list[FacebookPost] = []
    seen_ids: set[str] = set()

    for item in root.findall("./channel/item"):
        guid = (item.findtext("guid") or "").strip()
        link = (item.findtext("link") or "").strip()
        post_id = guid or link
        if not post_id or post_id in seen_ids:
            continue

        raw_desc = item.findtext("description") or ""
        text = html_to_plain_text(raw_desc)
        if not text:
            title = (item.findtext("title") or "").strip()
            if title and not title.lower().startswith("photos from "):
                text = html_to_plain_text(title)

        creation_time, published_at = _parse_pub_date(item.findtext("pubDate"))
        seen_ids.add(post_id)
        posts.append(
            FacebookPost(
                post_id=post_id,
                url=link or guid,
                text=text,
                creation_time=creation_time,
                published_at=published_at,
            )
        )

    # Sort oldest-to-newest so notifications arrive in chronological order.
    posts.sort(key=lambda p: p.creation_time or 0)
    return posts


class FacebookRssFetcher:
    """Fetch latest public posts from a Facebook RSS feed URL."""

    def __init__(
        self,
        rss_url: str = DEFAULT_RSS_URL,
        timeout_seconds: float = 20.0,
        session: requests.Session | None = None,
    ) -> None:
        if not rss_url or not rss_url.strip():
            raise ValueError("FB_RSS_URL must be non-empty.")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive.")

        self.rss_url = rss_url.strip()
        self.timeout_seconds = timeout_seconds
        self._session = session or requests.Session()

    def fetch_latest_posts(self) -> list[FacebookPost]:
        """Fetch and parse posts from the configured RSS feed."""
        try:
            response = self._session.get(
                self.rss_url,
                headers={"User-Agent": "fb_tg_notifier/1.0"},
                timeout=self.timeout_seconds,
            )
        except requests.RequestException as exc:
            raise FacebookFetchError(f"Failed to request RSS {self.rss_url}: {exc}") from exc

        if response.status_code != 200:
            raise FacebookFetchError(
                f"Unexpected HTTP {response.status_code} from RSS {self.rss_url}"
            )

        posts = parse_posts_from_rss(response.content)
        logger.info("Fetched %d post(s) from RSS %s", len(posts), self.rss_url)
        return posts
