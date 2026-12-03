"""Unit tests for dedup, summarizer, and Telegram notifier modules."""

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
from src.summarizer import EMPTY_POST_MESSAGE, GeminiSummarizer, hard_truncate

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


class TestGeminiSummarizer(unittest.TestCase):
    def _make_mock_client(self, outputs: list[str | Exception]) -> MagicMock:
        client = MagicMock()
        side_effects = []
        for item in outputs:
            if isinstance(item, Exception):
                side_effects.append(item)
            else:
                resp = MagicMock()
                resp.text = item
                side_effects.append(resp)
        client.models.generate_content.side_effect = side_effects
        return client

    def test_empty_post_returns_fallback_without_calling_api(self) -> None:
        client = self._make_mock_client([])
        summarizer = GeminiSummarizer(max_chars=120, client=client)
        result = summarizer.summarize("   \n\t  ")
        self.assertEqual(result.text, EMPTY_POST_MESSAGE)
        self.assertTrue(result.used_fallback)
        self.assertEqual(result.attempts, 0)
        client.models.generate_content.assert_not_called()

    def test_summary_within_120_chars_succeeds_in_one_attempt(self) -> None:
        client = self._make_mock_client(
            ["摘要：高雄冬日遊樂園本週末在愛河灣登場。\n現場設有免費市集與燈光秀。"]
        )
        summarizer = GeminiSummarizer(max_chars=120, client=client)
        result = summarizer.summarize("高雄冬日遊樂園完整貼文內容...")
        self.assertEqual(
            result.text,
            "高雄冬日遊樂園本週末在愛河灣登場。\n現場設有免費市集與燈光秀。",
        )
        self.assertLessEqual(result.char_count, 120)
        self.assertEqual(result.attempts, 1)
        self.assertFalse(result.was_truncated)
        self.assertFalse(result.used_fallback)

    def test_summary_strips_ai_prefix_and_preserves_multiline(self) -> None:
        client = self._make_mock_client(
            ["AI:第一行重點。\n第二行重點。\n第三行細節。"]
        )
        summarizer = GeminiSummarizer(max_chars=120, client=client)
        result = summarizer.summarize("貼文原文...")
        self.assertEqual(result.text, "第一行重點。\n第二行重點。\n第三行細節。")

    def test_overlong_summary_triggers_condense_retry(self) -> None:
        too_long = "高" * 135
        concise = "高雄愛河灣本週末舉辦音樂市集與夜間燈光秀，免費入場。"
        client = self._make_mock_client([too_long, concise])
        summarizer = GeminiSummarizer(max_chars=120, retry_delay_seconds=0, client=client)

        result = summarizer.summarize("很長的活動貼文")
        self.assertEqual(result.text, concise)
        self.assertEqual(result.attempts, 2)
        self.assertFalse(result.was_truncated)
        self.assertLessEqual(len(result.text), 120)

    def test_still_overlong_after_retry_uses_hard_truncate(self) -> None:
        too_long = "高雄活動資訊非常豐富。" * 15
        client = self._make_mock_client([too_long, too_long])
        summarizer = GeminiSummarizer(max_chars=120, retry_delay_seconds=0, client=client)

        result = summarizer.summarize("很長的貼文")
        self.assertLessEqual(len(result.text), 120)
        self.assertTrue(result.text.endswith("…"))
        self.assertTrue(result.was_truncated)
        self.assertFalse(result.used_fallback)

    def test_api_error_falls_back_to_original_post_truncated(self) -> None:
        client = self._make_mock_client([RuntimeError("429"), RuntimeError("503")])
        summarizer = GeminiSummarizer(
            max_chars=120,
            api_retries=2,
            retry_delay_seconds=0,
            client=client,
        )
        original = "高雄觀光局最新公告：" + ("詳細活動內容請見官網。" * 15)
        result = summarizer.summarize(original)
        self.assertTrue(result.used_fallback)
        self.assertTrue(result.was_truncated)
        self.assertLessEqual(len(result.text), 120)

    def test_hard_truncate_exact_limit(self) -> None:
        truncated = hard_truncate("這是一段測試文字，用來驗證截斷邏輯是否正確運作。", 12)
        self.assertLessEqual(len(truncated), 12)
        self.assertTrue(truncated.endswith("…"))


@unittest.skipUnless(HAS_REQUESTS, "requests is not installed in the current environment")
class TestTelegramNotifier(unittest.TestCase):
    def test_format_post_message_escapes_html_and_folds_extra_lines(self) -> None:
        msg = format_post_message(
            summary="票價 < 200 元 & 免預約\n地點在愛河灣\n詳細交通 <請搭捷運>\n活動至 21:00",
            post_url="https://www.facebook.com/bravo.Kaohsiung/posts/1?a=1&b=2",
            page_name="[#KCG臉書]",
            published_at="2026-12-01 12:05:00 (UTC+8)",
        )
        self.assertIn("<b>[#KCG臉書]</b>", msg)
        self.assertIn("AI:票價 &lt; 200 元 &amp; 免預約\n地點在愛河灣", msg)
        self.assertIn(
            "<blockquote expandable>詳細交通 &lt;請搭捷運&gt;\n活動至 21:00</blockquote>",
            msg,
        )
        self.assertIn("🕒 12/01 12:05", msg)
        self.assertIn(
            '🔗 <a href="https://www.facebook.com/bravo.Kaohsiung/posts/1?a=1&amp;b=2">查看原貼文</a>',
            msg,
        )

    def test_format_post_message_two_lines_has_no_expandable_block(self) -> None:
        msg = format_post_message(
            summary="第一行\n第二行",
            post_url="https://www.facebook.com/bravo.Kaohsiung/posts/1",
        )
        self.assertIn("<b>[#KCG臉書]</b>", msg)
        self.assertIn("AI:第一行\n第二行", msg)
        self.assertNotIn("<blockquote expandable>", msg)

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
            summary="高雄週末市集登場",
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
            summarizer = MagicMock()
            summarizer.summarize.side_effect = [
                MagicMock(text="摘要一", char_count=3, was_truncated=False, used_fallback=False),
                MagicMock(text="摘要二", char_count=3, was_truncated=False, used_fallback=False),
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
                    summarizer=summarizer,
                    notifier=notifier,
                    page_name="bravo.Kaohsiung",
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
            summarizer = MagicMock()
            summarizer.summarize.return_value = MagicMock(
                text="摘要第一行\n摘要第二行\n摘要第三行",
                char_count=17,
                was_truncated=False,
                used_fallback=False,
            )
            notifier = MagicMock()
            notifier.send_post_notification.return_value = {"ok": True}

            count = run_once(
                fetcher=fetcher,
                store=store,
                summarizer=summarizer,
                notifier=notifier,
                page_name="[#KCG臉書]",
            )
            self.assertEqual(count, 1)
            summarizer.summarize.assert_called_once_with("有文字的貼文")
            notifier.send_post_notification.assert_called_once()
            reloaded = SeenPostsStore(Path(tmpdir) / "seen_posts.json")
            self.assertTrue(reloaded.is_seen(post_id="empty_1"))
            self.assertTrue(reloaded.is_seen(post_id="valid_1"))


if __name__ == "__main__":
    unittest.main()
