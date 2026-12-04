"""Unit tests for dedup, RSS fetcher, Telegram notifier, and main pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dedup import SeenPostsStore, normalize_post_key

try:
    import requests
    from src.fb_fetcher import (
        FacebookFetchError,
        FacebookPost,
        FacebookRssFetcher,
        html_to_plain_text,
        parse_posts_from_rss,
    )
    from src.main import run_once
    from src.telegram_notifier import (
        TelegramNotificationError,
        TelegramNotifier,
        excerpt_text,
        format_post_message,
    )

    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False


class TestDedupStore(unittest.TestCase):
    def test_normalize_post_key_strips_fb_tracking_params(self) -> None:
        url1 = "https://www.facebook.com/bravo.Kaohsiung/posts/123456/?fbclid=abc&__cft__[0]=xyz&__tn__=R"
        url2 = "https://www.facebook.com/bravo.Kaohsiung/posts/123456"
        self.assertEqual(normalize_post_key(post_url=url1), normalize_post_key(post_url=url2))

    def test_filter_and_persist_seen_posts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "seen_posts.json"
            store = SeenPostsStore(db_path, max_entries=2)

            posts = [
                {"id": "p1", "url": "https://fb.com/1"},
                {"id": "p1", "url": "https://fb.com/1"},  # duplicate in same batch
                {"id": "p2", "url": "https://fb.com/2"},
                {"id": "p3", "url": "https://fb.com/3"},
            ]
            unseen = store.filter_unseen(posts, lambda p: (p["id"], p["url"]))
            self.assertEqual([p["id"] for p in unseen], ["p1", "p2", "p3"])

            for p in unseen:
                store.mark_seen(post_id=p["id"], post_url=p["url"])
            store.save()

            # max_entries=2 should prune oldest ("p1") and keep "p2", "p3".
            reloaded = SeenPostsStore(db_path, max_entries=2)
            self.assertFalse(reloaded.is_seen(post_id="p1"))
            self.assertTrue(reloaded.is_seen(post_id="p2"))
            self.assertTrue(reloaded.is_seen(post_id="p3"))

    def test_corrupt_json_is_backed_up_and_reset(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "seen_posts.json"
            db_path.write_text("{corrupt json", encoding="utf-8")

            store = SeenPostsStore(db_path)
            self.assertEqual(len(store), 0)
            backups = list(Path(tmpdir).glob("seen_posts.json.corrupt.*.bak"))
            self.assertEqual(len(backups), 1)

    def test_legacy_list_migration(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "seen_posts.json"
            db_path.write_text(json.dumps(["post_a", "post_b"]), encoding="utf-8")

            store = SeenPostsStore(db_path)
            self.assertTrue(store.is_seen(post_id="post_a"))
            self.assertTrue(store.is_seen(post_id="post_b"))


@unittest.skipUnless(HAS_REQUESTS, "requests is not installed in the current environment")
class TestTelegramNotifier(unittest.TestCase):
    def test_excerpt_text_truncates_over_100_chars_and_normalizes_blank_lines(self) -> None:
        long_text = "高" * 60 + "\n\n   \n" + "雄" * 60
        excerpt = excerpt_text(long_text, max_chars=100)
        self.assertTrue(excerpt.endswith("…"))
        self.assertEqual(excerpt, ("高" * 60 + "\n" + "雄" * 39) + "…")

        short_text = "第一行\n\n第二行"
        self.assertEqual(excerpt_text(short_text, max_chars=100), "第一行\n第二行")

    def test_format_post_message_escapes_html_and_folds_excerpt(self) -> None:
        msg = format_post_message(
            content="票價 < 200 元 & 免預約\n地點在愛河灣\n詳細交通 <請搭捷運>\n活動至 21:00",
            post_url="https://www.facebook.com/bravo.Kaohsiung/posts/1?a=1&b=2",
            page_name="[#KCG臉書]",
            published_at="2026-12-01 12:05:00 (UTC+8)",
        )
        expected = "\n".join(
            [
                "<b>[#KCG臉書]</b>",
                "<blockquote expandable>票價 &lt; 200 元 &amp; 免預約\n地點在愛河灣\n詳細交通 &lt;請搭捷運&gt;\n活動至 21:00</blockquote>",
                "🕒 12/01 12:05",
                '🔗 <a href="https://www.facebook.com/bravo.Kaohsiung/posts/1?a=1&amp;b=2">查看原貼文</a>',
            ]
        )
        self.assertEqual(msg, expected)

    def test_format_post_message_truncates_to_first_100_chars_without_ai_prefix(self) -> None:
        content = "高雄市政府公告：" + ("字" * 120)
        msg = format_post_message(
            content=content,
            post_url="https://www.facebook.com/bravo.Kaohsiung/posts/1",
        )
        expected_excerpt = excerpt_text(content, max_chars=100)
        self.assertEqual(
            msg,
            "\n".join(
                [
                    "<b>[#KCG臉書]</b>",
                    f"<blockquote expandable>{expected_excerpt}</blockquote>",
                    '🔗 <a href="https://www.facebook.com/bravo.Kaohsiung/posts/1">查看原貼文</a>',
                ]
            ),
        )
        self.assertNotIn("AI:", msg)

    def test_send_post_notification_retries_on_429_and_disables_preview(self) -> None:
        session = MagicMock(spec=requests.Session)
        rate_limited = MagicMock(spec=requests.Response)
        rate_limited.status_code = 429
        rate_limited.json.return_value = {"ok": False, "parameters": {"retry_after": 0.01}, "description": "Too Many Requests"}

        success = MagicMock(spec=requests.Response)
        success.status_code = 200
        success.json.return_value = {"ok": True, "result": {"message_id": 42}}

        session.post.side_effect = [rate_limited, success]

        notifier = TelegramNotifier(
            bot_token="123:token",
            chat_id="999",
            max_retries=2,
            retry_delay_seconds=0,
            session=session,
        )
        resp = notifier.send_post_notification(
            content="高雄週末市集登場",
            post_url="https://www.facebook.com/bravo.Kaohsiung/posts/1",
        )
        self.assertTrue(resp["ok"])
        self.assertEqual(session.post.call_count, 2)
        sent_payload = session.post.call_args.kwargs["json"]
        self.assertTrue(sent_payload["disable_web_page_preview"])

    def test_send_message_raises_on_401(self) -> None:
        session = MagicMock(spec=requests.Session)
        unauthorized = MagicMock(spec=requests.Response)
        unauthorized.status_code = 401
        unauthorized.json.return_value = {"ok": False, "description": "Unauthorized"}
        session.post.return_value = unauthorized

        notifier = TelegramNotifier(
            bot_token="bad:token",
            chat_id="999",
            max_retries=3,
            session=session,
        )
        with self.assertRaises(TelegramNotificationError):
            notifier.send_message("hello")
        self.assertEqual(session.post.call_count, 1)


@unittest.skipUnless(HAS_REQUESTS, "requests is not installed in the current environment")
class TestFacebookFetcher(unittest.TestCase):
    def test_parse_posts_from_rss_cleans_html_and_sorts_chronologically(self) -> None:
        rss_xml = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>高雄市政府 Kaohsiung City Government on Facebook</title>
    <item>
      <guid isPermaLink="false">270236643037973_200</guid>
      <title>Photos from 高雄市政府's post</title>
      <link>https://www.facebook.com/399702778744562/posts/200</link>
      <description><![CDATA[較新貼文 &amp; 資訊<br>\u200b第二行<br><img src="https://example.com/a.jpg">]]></description>
      <pubDate>Mon, 30 Nov 2026 07:30:00 +0000</pubDate>
    </item>
    <item>
      <guid isPermaLink="false">270236643037973_100</guid>
      <title>Photos from 高雄市政府's post</title>
      <link>https://www.facebook.com/399702778744562/posts/100</link>
      <description><![CDATA[較舊貼文<br>活動詳情]]></description>
      <pubDate>Mon, 30 Nov 2026 02:00:00 +0000</pubDate>
    </item>
  </channel>
</rss>"""
        posts = parse_posts_from_rss(rss_xml)
        self.assertEqual([p.post_id for p in posts], ["270236643037973_100", "270236643037973_200"])
        self.assertEqual(posts[1].text, "較新貼文 & 資訊\n第二行")
        self.assertEqual(posts[1].published_at, "2026-11-30 15:30:00 (UTC+8)")

    def test_html_to_plain_text_strips_invisible_chars_and_tags(self) -> None:
        cleaned = html_to_plain_text("早安\u200b高雄<br>\U000e0020歡迎參加<br><img src='x.jpg'>")
        self.assertEqual(cleaned, "早安高雄\n歡迎參加")

    def test_fetcher_raises_on_non_200_or_invalid_xml(self) -> None:
        session = MagicMock(spec=requests.Session)
        resp = MagicMock(spec=requests.Response)
        resp.status_code = 502
        session.get.return_value = resp

        fetcher = FacebookRssFetcher(rss_url="https://fetchrss.com/rss/test.xml", session=session)
        with self.assertRaises(FacebookFetchError):
            fetcher.fetch_latest_posts()

        resp.status_code = 200
        resp.content = b"<not-valid-xml"
        with self.assertRaises(FacebookFetchError):
            fetcher.fetch_latest_posts()


@unittest.skipUnless(HAS_REQUESTS, "requests is not installed in the current environment")
class TestMainPipeline(unittest.TestCase):
    def test_run_once_records_seen_only_after_successful_send(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = SeenPostsStore(Path(tmpdir) / "seen_posts.json")
            fetcher = MagicMock()
            fetcher.fetch_latest_posts.return_value = [
                FacebookPost(post_id="p1", url="https://fb.com/1", text="第一則貼文"),
                FacebookPost(post_id="p2", url="https://fb.com/2", text="第二則貼文"),
            ]
            notifier = MagicMock()
            notifier.send_post_notification.side_effect = [
                {"ok": True},
                TelegramNotificationError("boom"),
            ]

            with self.assertRaises(TelegramNotificationError):
                run_once(
                    fetcher=fetcher,
                    store=store,
                    notifier=notifier,
                    page_name="[#KCG臉書]",
                )

            reloaded = SeenPostsStore(Path(tmpdir) / "seen_posts.json")
            self.assertTrue(reloaded.is_seen(post_id="p1"))
            self.assertFalse(reloaded.is_seen(post_id="p2"))

    def test_run_once_skips_empty_text_posts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = SeenPostsStore(Path(tmpdir) / "seen_posts.json")
            fetcher = MagicMock()
            fetcher.fetch_latest_posts.return_value = [
                FacebookPost(post_id="empty_1", url="https://fb.com/empty", text="   \n "),
                FacebookPost(post_id="valid_1", url="https://fb.com/valid", text="有文字的貼文"),
            ]
            notifier = MagicMock()
            notifier.send_post_notification.return_value = {"ok": True}

            count = run_once(
                fetcher=fetcher,
                store=store,
                notifier=notifier,
                page_name="[#KCG臉書]",
                excerpt_max_chars=100,
            )
            self.assertEqual(count, 1)
            notifier.send_post_notification.assert_called_once_with(
                content="有文字的貼文",
                post_url="https://fb.com/valid",
                page_name="[#KCG臉書]",
                published_at=None,
                excerpt_max_chars=100,
                disable_web_page_preview=True,
            )
            reloaded = SeenPostsStore(Path(tmpdir) / "seen_posts.json")
            self.assertTrue(reloaded.is_seen(post_id="empty_1"))
            self.assertTrue(reloaded.is_seen(post_id="valid_1"))


if __name__ == "__main__":
    unittest.main()
