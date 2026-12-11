"""Facebook page post fetcher backed by an RSS feed (e.g. FetchRSS)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import html
from html.parser import HTMLParser
import logging
import re
import time
from urllib.parse import urljoin
import xml.etree.ElementTree as ET

import requests

logger = logging.getLogger(__name__)

DEFAULT_RSS_URL = (
    "https://fetchrss.com/rss/60e266a57e3f484aa667d972634d1b6231e5e45ae135cab2.xml"
)
_TAIPEI_TZ = timezone(timedelta(hours=8))
_INVISIBLE_CHARS_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\U000e0020-\U000e007f]+")
_MULTI_NEWLINES_RE = re.compile(r"\n{3,}")
_ROC_OR_AD_DATE_RE = re.compile(
    r"(?<!\d)(\d{3,4})[-/](\d{1,2})[-/](\d{1,2})(?:\s+(\d{1,2}):(\d{2})(?::(\d{2}))?)?(?!\d)"
)
_KCG_DETAIL_TIME_RE = re.compile(
    r"資料更新時間[：:]\s*(\d{3,4}[-/]\d{1,2}[-/]\d{1,2}(?:\s+\d{1,2}:\d{2}(?::\d{2})?)?)"
)
_DC_DATE_META_RE = re.compile(
    r'<meta[^>]+(?:name=["\']DC\.Date["\'][^>]+content=["\']([^"\']+)["\']|content=["\']([^"\']+)["\'][^>]+name=["\']DC\.Date["\'])',
    re.IGNORECASE,
)
_SECONDS_PER_DAY = 86400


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


def _parse_pub_date(
    pub_date: str | None,
    pubdate_tz_offset_hours: int | None = None,
) -> tuple[int | None, str | None]:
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

    if pubdate_tz_offset_hours is not None:
        # Upstream feeds such as MOL/OSHA mislabel local wall-clock time as GMT.
        dt = dt.replace(tzinfo=timezone(timedelta(hours=pubdate_tz_offset_hours)))
    elif dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    taipei_dt = dt.astimezone(_TAIPEI_TZ)
    return int(dt.timestamp()), taipei_dt.strftime("%Y-%m-%d %H:%M:%S (UTC+8)")


def parse_posts_from_rss(
    xml_bytes: bytes | str,
    pubdate_tz_offset_hours: int | None = None,
) -> list[FacebookPost]:
    """Parse FacebookPost items from an RSS 2.0 XML payload."""
    try:
        root = (
            ET.fromstring(xml_bytes)
            if isinstance(xml_bytes, (bytes, bytearray))
            else ET.fromstring(xml_bytes.encode("utf-8"))
        )
    except ET.ParseError as exc:
        raise FacebookFetchError(f"Invalid RSS XML payload: {exc}") from exc

    if root.find("./channel") is None:
        raise FacebookFetchError("Invalid RSS XML payload: missing <channel> element.")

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

        creation_time, published_at = _parse_pub_date(
            item.findtext("pubDate"),
            pubdate_tz_offset_hours=pubdate_tz_offset_hours,
        )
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


def _http_get(
    session: requests.Session,
    url: str,
    timeout_seconds: float,
    source_label: str,
    max_retries: int = 3,
    retry_delay_seconds: float = 2.0,
) -> requests.Response:
    """Perform an HTTP GET request with bounded retries on transient errors."""
    last_error = ""
    for attempt in range(1, max_retries + 1):
        try:
            response = session.get(
                url,
                headers={"User-Agent": "fb_tg_notifier/1.0"},
                timeout=timeout_seconds,
            )
        except requests.RequestException as exc:
            last_error = f"Failed to request {source_label} {url}: {exc}"
            logger.warning(
                "%s request error (attempt %d/%d) for %s: %s",
                source_label,
                attempt,
                max_retries,
                url,
                exc,
            )
            if attempt < max_retries and retry_delay_seconds > 0:
                time.sleep(retry_delay_seconds * attempt)
            continue

        if response.status_code == 200:
            return response

        last_error = f"Unexpected HTTP {response.status_code} from {source_label} {url}"
        if (response.status_code == 429 or response.status_code >= 500) and attempt < max_retries:
            logger.warning(
                "%s returned HTTP %d (attempt %d/%d) for %s; retrying.",
                source_label,
                response.status_code,
                attempt,
                max_retries,
                url,
            )
            if retry_delay_seconds > 0:
                time.sleep(retry_delay_seconds * attempt)
            continue

        raise FacebookFetchError(last_error)

    raise FacebookFetchError(last_error)


class FacebookRssFetcher:
    """Fetch latest public posts from a Facebook RSS feed URL."""

    def __init__(
        self,
        rss_url: str = DEFAULT_RSS_URL,
        timeout_seconds: float = 30.0,
        session: requests.Session | None = None,
        max_retries: int = 3,
        retry_delay_seconds: float = 2.0,
        pubdate_tz_offset_hours: int | None = None,
    ) -> None:
        if not rss_url or not rss_url.strip():
            raise ValueError("FB_RSS_URL must be non-empty.")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive.")
        if max_retries < 1:
            raise ValueError("max_retries must be at least 1.")
        if pubdate_tz_offset_hours is not None and not (-23 <= pubdate_tz_offset_hours <= 23):
            raise ValueError("pubdate_tz_offset_hours must be between -23 and 23.")

        self.rss_url = rss_url.strip()
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.retry_delay_seconds = retry_delay_seconds
        self.pubdate_tz_offset_hours = pubdate_tz_offset_hours
        self._session = session or requests.Session()

    def fetch_latest_posts(self) -> list[FacebookPost]:
        """Fetch and parse posts from the configured RSS feed."""
        response = _http_get(
            self._session,
            self.rss_url,
            self.timeout_seconds,
            "RSS",
            max_retries=self.max_retries,
            retry_delay_seconds=self.retry_delay_seconds,
        )
        posts = parse_posts_from_rss(
            response.content,
            pubdate_tz_offset_hours=self.pubdate_tz_offset_hours,
        )
        logger.info("Fetched %d post(s) from RSS %s", len(posts), self.rss_url)
        return posts


def _parse_roc_or_ad_datetime(raw: str | None) -> tuple[int | None, str | None]:
    """Parse an ROC (e.g. 115-12-08 09:49) or AD date/datetime string in UTC+8."""
    if not raw or not raw.strip():
        return None, None
    match = _ROC_OR_AD_DATE_RE.search(raw.strip())
    if not match:
        return None, None

    year_raw, month_raw, day_raw, hour_raw, minute_raw, second_raw = match.groups()
    year = int(year_raw)
    if year < 1911:
        year += 1911
    month = int(month_raw)
    day = int(day_raw)

    try:
        if hour_raw is not None and minute_raw is not None:
            hour = int(hour_raw)
            minute = int(minute_raw)
            second = int(second_raw) if second_raw is not None else 0
            dt = datetime(year, month, day, hour, minute, second, tzinfo=_TAIPEI_TZ)
            return int(dt.timestamp()), dt.strftime("%Y-%m-%d %H:%M:%S (UTC+8)")

        # Date-only entries use end-of-day in UTC+8 so same-window posts are not expired early.
        dt = datetime(year, month, day, 23, 59, 59, tzinfo=_TAIPEI_TZ)
        return int(dt.timestamp()), f"{year:04d}-{month:02d}-{day:02d}"
    except ValueError:
        return None, None


class _KcgListHTMLParser(HTMLParser):
    """Extract notice links, titles, and ROC upload dates from KCG News.aspx tables."""

    def __init__(self, base_url: str) -> None:
        super().__init__(convert_charrefs=False)
        self._base_url = base_url
        self._in_tr = False
        self._in_td = False
        self._in_a = False
        self._td_parts: list[str] = []
        self._row_cells: list[str] = []
        self._row_href: str | None = None
        self._row_anchor_title = ""
        self._anchor_parts: list[str] = []
        self._seen_urls: set[str] = set()
        self.items: list[tuple[str, str, str | None]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lower = tag.lower()
        if lower == "tr":
            self._in_tr = True
            self._in_td = False
            self._in_a = False
            self._row_cells = []
            self._row_href = None
            self._row_anchor_title = ""
            self._anchor_parts = []
        elif self._in_tr and lower == "td":
            self._in_td = True
            self._td_parts = []
        elif self._in_td and lower == "a":
            attr_map = {k.lower(): (v or "") for k, v in attrs}
            href = attr_map.get("href", "").strip()
            if "news_content.aspx" in href.lower():
                self._in_a = True
                self._row_href = href
                self._row_anchor_title = attr_map.get("title", "").strip()
                self._anchor_parts = []

    def handle_endtag(self, tag: str) -> None:
        lower = tag.lower()
        if lower == "a" and self._in_a:
            self._in_a = False
        elif lower == "td" and self._in_td:
            self._row_cells.append("".join(self._td_parts).strip())
            self._in_td = False
        elif lower == "tr" and self._in_tr:
            if self._row_href:
                full_url = urljoin(self._base_url, self._row_href)
                raw_title = "".join(self._anchor_parts).strip() or self._row_anchor_title
                title = " ".join(raw_title.split())
                date_str: str | None = None
                for cell in self._row_cells:
                    match = _ROC_OR_AD_DATE_RE.search(cell)
                    if match:
                        date_str = match.group(0)
                        break
                if title and full_url not in self._seen_urls:
                    self._seen_urls.add(full_url)
                    self.items.append((full_url, title, date_str))
            self._in_tr = False

    def _append_text(self, text: str) -> None:
        if self._in_td:
            self._td_parts.append(text)
        if self._in_a:
            self._anchor_parts.append(text)

    def handle_data(self, data: str) -> None:
        self._append_text(data)

    def handle_entityref(self, name: str) -> None:
        self._append_text(html.unescape(f"&{name};"))

    def handle_charref(self, name: str) -> None:
        self._append_text(html.unescape(f"&#{name};"))


class _KcgDetailBodyHTMLParser(HTMLParser):
    """Extract clean body text from KCG detail page's data_midlle_news_box02 block."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self._box_depth = 0
        self._text_parser = _DescriptionHTMLParser()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lower = tag.lower()
        if self._box_depth > 0:
            if lower == "div":
                self._box_depth += 1
            self._text_parser.handle_starttag(tag, attrs)
            return
        if lower == "div":
            attr_map = {k.lower(): (v or "") for k, v in attrs}
            if "data_midlle_news_box02" in attr_map.get("class", "").split():
                self._box_depth = 1

    def handle_endtag(self, tag: str) -> None:
        if self._box_depth <= 0:
            return
        if tag.lower() == "div":
            self._box_depth -= 1
            if self._box_depth == 0:
                return
        self._text_parser.handle_endtag(tag)

    def handle_data(self, data: str) -> None:
        if self._box_depth > 0:
            self._text_parser.handle_data(data)

    def handle_entityref(self, name: str) -> None:
        if self._box_depth > 0:
            self._text_parser.handle_entityref(name)

    def handle_charref(self, name: str) -> None:
        if self._box_depth > 0:
            self._text_parser.handle_charref(name)

    def get_text(self) -> str:
        self._text_parser.close()
        return self._text_parser.get_text()


def parse_kcg_list_items(html_text: str, base_url: str) -> list[tuple[str, str, str | None]]:
    """Parse (url, title, raw_date) entries from a KCG News.aspx HTML list page."""
    parser = _KcgListHTMLParser(base_url=base_url)
    parser.feed(html_text)
    parser.close()
    return parser.items


def parse_kcg_detail_page(
    html_text: str,
    fallback_title: str,
    fallback_date: str | None = None,
) -> tuple[str, int | None, str | None]:
    """Extract combined text and exact timestamp from a KCG News_Content.aspx page."""
    creation_time: int | None = None
    published_at: str | None = None

    time_match = _KCG_DETAIL_TIME_RE.search(html_text)
    if time_match:
        creation_time, published_at = _parse_roc_or_ad_datetime(time_match.group(1))

    if creation_time is None:
        meta_match = _DC_DATE_META_RE.search(html_text)
        if meta_match:
            raw_meta = meta_match.group(1) or meta_match.group(2)
            creation_time, published_at = _parse_roc_or_ad_datetime(raw_meta)

    if creation_time is None and fallback_date:
        creation_time, published_at = _parse_roc_or_ad_datetime(fallback_date)

    body_parser = _KcgDetailBodyHTMLParser()
    body_parser.feed(html_text)
    body_parser.close()
    body_text = body_parser.get_text()

    clean_title = fallback_title.strip()
    if body_text and body_text != clean_title and not body_text.startswith(clean_title):
        combined_text = f"{clean_title}\n{body_text}" if clean_title else body_text
    else:
        combined_text = body_text or clean_title

    return combined_text, creation_time, published_at


class KcgHtmlFetcher:
    """Fetch latest announcements directly from a Kaohsiung City Gov News.aspx page."""

    def __init__(
        self,
        list_url: str,
        timeout_seconds: float = 30.0,
        session: requests.Session | None = None,
        detail_max_age_days: float = 7.0,
        max_retries: int = 3,
        retry_delay_seconds: float = 2.0,
    ) -> None:
        if not list_url or not list_url.strip():
            raise ValueError("list_url must be non-empty.")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive.")
        if max_retries < 1:
            raise ValueError("max_retries must be at least 1.")

        self.list_url = list_url.strip()
        self.timeout_seconds = timeout_seconds
        self.detail_max_age_days = detail_max_age_days
        self.max_retries = max_retries
        self.retry_delay_seconds = retry_delay_seconds
        self._session = session or requests.Session()

    def _get_html(self, url: str) -> str:
        response = _http_get(
            self._session,
            url,
            self.timeout_seconds,
            "KCG page",
            max_retries=self.max_retries,
            retry_delay_seconds=self.retry_delay_seconds,
        )
        return response.content.decode("utf-8", errors="replace")

    def fetch_latest_posts(self, now_ts: float | None = None) -> list[FacebookPost]:
        """Fetch list entries and enrich recent items with detail-page timestamps and bodies."""
        list_html = self._get_html(self.list_url)
        entries = parse_kcg_list_items(list_html, base_url=self.list_url)
        if not entries:
            raise FacebookFetchError(
                f"Parsed 0 items from KCG list {self.list_url}; HTML layout may have changed."
            )
        reference_ts = datetime.now(timezone.utc).timestamp() if now_ts is None else now_ts

        posts: list[FacebookPost] = []
        for url, title, raw_date in entries:
            creation_time, published_at = _parse_roc_or_ad_datetime(raw_date)
            text = title

            should_fetch_detail = (
                creation_time is None
                or self.detail_max_age_days <= 0
                or (reference_ts - creation_time) <= (self.detail_max_age_days * _SECONDS_PER_DAY)
            )
            if should_fetch_detail:
                try:
                    detail_html = self._get_html(url)
                    text, detail_ct, detail_pub = parse_kcg_detail_page(
                        detail_html,
                        fallback_title=title,
                        fallback_date=raw_date,
                    )
                    if detail_ct is not None:
                        creation_time = detail_ct
                        published_at = detail_pub
                except FacebookFetchError as exc:
                    logger.warning("Failed to fetch KCG detail %s (%s); using list summary.", url, exc)

            posts.append(
                FacebookPost(
                    post_id=url,
                    url=url,
                    text=text,
                    creation_time=creation_time,
                    published_at=published_at,
                )
            )

        posts.sort(key=lambda p: p.creation_time or 0)
        logger.info("Fetched %d post(s) from KCG list %s", len(posts), self.list_url)
        return posts
