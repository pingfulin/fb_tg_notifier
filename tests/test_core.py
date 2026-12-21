"""Unit tests for dedup, RSS fetcher, Telegram notifier, and main pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.alerts import (
    AlertCandidate,
    AlertStateStore,
    FeedOutcome,
    RecoveryCandidate,
    format_alert_message,
    format_recovery_message,
)
from src.dedup import SeenPostsStore, normalize_post_key

try:
    import requests
    from src.fb_fetcher import (
        FacebookFetchError,
        FacebookPost,
        FacebookRssFetcher,
        KcgHtmlFetcher,
        html_to_plain_text,
        parse_kcg_detail_page,
        parse_kcg_list_items,
        parse_posts_from_rss,
    )
    from src.main import (
        FeedSource,
        build_fetcher,
        is_post_expired,
        load_feeds_from_file,
        run_feeds_once,
        run_once,
    )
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

    def test_parse_posts_from_rss_respects_pubdate_tz_offset_override(self) -> None:
        rss_xml = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <item>
      <title>職安署測試</title>
      <link>https://www.osha.gov.tw/48110/48417/48419/219302/</link>
      <description><![CDATA[<p>測試內文</p>]]></description>
      <pubDate>Fri, 11 Dec 2026 10:31:44 GMT</pubDate>
    </item>
  </channel>
</rss>"""
        default_posts = parse_posts_from_rss(rss_xml)
        self.assertEqual(default_posts[0].published_at, "2026-12-11 18:31:44 (UTC+8)")

        override_posts = parse_posts_from_rss(rss_xml, pubdate_tz_offset_hours=8)
        self.assertEqual(override_posts[0].published_at, "2026-12-11 10:31:44 (UTC+8)")
        self.assertEqual(
            default_posts[0].creation_time - override_posts[0].creation_time,
            8 * 3600,
        )

    def test_html_to_plain_text_strips_invisible_chars_and_tags(self) -> None:
        cleaned = html_to_plain_text("早安\u200b高雄<br>\U000e0020歡迎參加<br><img src='x.jpg'>")
        self.assertEqual(cleaned, "早安高雄\n歡迎參加")

    def test_fetcher_raises_on_non_200_or_invalid_xml(self) -> None:
        session = MagicMock(spec=requests.Session)
        resp = MagicMock(spec=requests.Response)
        resp.status_code = 502
        session.get.return_value = resp

        fetcher = FacebookRssFetcher(
            rss_url="https://fetchrss.com/rss/test.xml",
            session=session,
            retry_delay_seconds=0,
        )
        with self.assertRaises(FacebookFetchError):
            fetcher.fetch_latest_posts()
        self.assertEqual(session.get.call_count, 3)

        resp.status_code = 200
        resp.content = b"<not-valid-xml"
        with self.assertRaises(FacebookFetchError):
            fetcher.fetch_latest_posts()

    def test_fetcher_retries_on_timeout_and_5xx_but_not_404(self) -> None:
        session = MagicMock(spec=requests.Session)
        ok_resp = MagicMock(spec=requests.Response)
        ok_resp.status_code = 200
        ok_resp.content = b"<rss><channel></channel></rss>"

        bad_502 = MagicMock(spec=requests.Response)
        bad_502.status_code = 502

        session.get.side_effect = [
            requests.ReadTimeout("timed out"),
            bad_502,
            ok_resp,
        ]
        fetcher = FacebookRssFetcher(
            rss_url="https://fetchrss.com/rss/test.xml",
            session=session,
            max_retries=3,
            retry_delay_seconds=0,
        )
        self.assertEqual(fetcher.fetch_latest_posts(), [])
        self.assertEqual(session.get.call_count, 3)

        session.get.reset_mock()
        not_found = MagicMock(spec=requests.Response)
        not_found.status_code = 404
        session.get.side_effect = None
        session.get.return_value = not_found
        with self.assertRaises(FacebookFetchError):
            fetcher.fetch_latest_posts()
        self.assertEqual(session.get.call_count, 1)

    def test_parse_kcg_list_and_detail_pages(self) -> None:
        list_html = """
        <table>
          <tr><th>上版日期</th><th>主題</th></tr>
          <tr>
            <td><span class="cell-td">上版日期</span><p>115-05-21</p></td>
            <td><span class="cell-td">主題</span><p><a href="News_Content.aspx?n=1&amp;sms=2&amp;s=OLD1">舊置頂公告</a></p></td>
          </tr>
          <tr>
            <td><span class="cell-td">上版日期</span><p>115-12-08</p></td>
            <td><span class="cell-td">主題</span><p><a href="News_Content.aspx?n=1&amp;sms=2&amp;s=NEW1">身障職缺 &amp; 徵才</a></p></td>
          </tr>
        </table>
        """
        base_url = "https://poai.kcg.gov.tw/News.aspx?n=1&sms=2"
        items = parse_kcg_list_items(list_html, base_url=base_url)
        self.assertEqual(
            items,
            [
                ("https://poai.kcg.gov.tw/News_Content.aspx?n=1&sms=2&s=OLD1", "舊置頂公告", "115-05-21"),
                ("https://poai.kcg.gov.tw/News_Content.aspx?n=1&sms=2&s=NEW1", "身障職缺 & 徵才", "115-12-08"),
            ],
        )

        detail_html = """
        <html><head><meta name="DC.Date" content="2026/12/08" /></head><body>
          <div class="data_midlle_news_box01"><ul>資料更新時間：115-12-08 09:49</ul></div>
          <div class="data_midlle_news_box02"><p>第一段說明</p><p>第二段說明</p></div>
        </body></html>
        """
        text, ct, pub = parse_kcg_detail_page(
            detail_html,
            fallback_title="身障職缺 & 徵才",
            fallback_date="115-12-08",
        )
        self.assertEqual(text, "身障職缺 & 徵才\n第一段說明\n\n第二段說明")
        self.assertEqual(pub, "2026-12-08 09:49:00 (UTC+8)")
        self.assertIsNotNone(ct)

    def test_kcg_html_fetcher_skips_old_details_and_handles_detail_failure(self) -> None:
        list_html = """
        <table>
          <tr>
            <td><p>115-05-21</p></td>
            <td><a href="News_Content.aspx?n=1&sms=2&s=OLD">置頂舊文</a></td>
          </tr>
          <tr>
            <td><p>115-12-07</p></td>
            <td><a href="News_Content.aspx?n=1&sms=2&s=FAIL">內頁暫時失敗</a></td>
          </tr>
          <tr>
            <td><p>115-12-08</p></td>
            <td><a href="News_Content.aspx?n=1&sms=2&s=NEW">最新消息</a></td>
          </tr>
        </table>
        """.encode("utf-8")
        detail_new = """
        <div class="data_midlle_news_box01"><ul>資料更新時間：115-12-08 10:15</ul></div>
        <div class="data_midlle_news_box02"><p>詳細內容</p></div>
        """.encode("utf-8")

        list_url = "https://labor.kcg.gov.tw/News.aspx?n=1&sms=2"
        new_url = "https://labor.kcg.gov.tw/News_Content.aspx?n=1&sms=2&s=NEW"
        fail_url = "https://labor.kcg.gov.tw/News_Content.aspx?n=1&sms=2&s=FAIL"

        def fake_get(url: str, **kwargs: object) -> MagicMock:
            resp = MagicMock(spec=requests.Response)
            if url == list_url:
                resp.status_code = 200
                resp.content = list_html
            elif url == new_url:
                resp.status_code = 200
                resp.content = detail_new
            elif url == fail_url:
                resp.status_code = 500
                resp.content = b""
            else:
                raise AssertionError(f"Old item detail should not be fetched: {url}")
            return resp

        session = MagicMock(spec=requests.Session)
        session.get.side_effect = fake_get

        fetcher = KcgHtmlFetcher(
            list_url=list_url,
            session=session,
            detail_max_age_days=7.0,
            retry_delay_seconds=0,
        )
        # Fix now_ts at 2026-12-08 12:00:00 UTC+8 (epoch 1796702400)
        posts = fetcher.fetch_latest_posts(now_ts=1796702400)

        self.assertEqual([p.url for p in posts], [
            "https://labor.kcg.gov.tw/News_Content.aspx?n=1&sms=2&s=OLD",
            fail_url,
            new_url,
        ])
        self.assertEqual(posts[0].published_at, "2026-05-21")
        self.assertEqual(posts[1].text, "內頁暫時失敗")
        self.assertEqual(posts[1].published_at, "2026-12-07")
        self.assertEqual(posts[2].text, "最新消息\n詳細內容")
        self.assertEqual(posts[2].published_at, "2026-12-08 10:15:00 (UTC+8)")

    def test_kcg_and_rss_raise_on_empty_or_non_rss_payload(self) -> None:
        with self.assertRaises(FacebookFetchError):
            parse_posts_from_rss("<html><body>Not an RSS feed</body></html>")

        session = MagicMock(spec=requests.Session)
        resp = MagicMock(spec=requests.Response)
        resp.status_code = 200
        resp.content = b"<html><body>Layout changed</body></html>"
        session.get.return_value = resp

        fetcher = KcgHtmlFetcher(list_url="https://labor.kcg.gov.tw/News.aspx?n=1&sms=2", session=session)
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

    def test_load_feeds_from_file_validates_and_parses(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            feeds_path = Path(tmpdir) / "feeds.json"
            feeds_path.write_text(
                json.dumps(
                    [
                        {"name": "[#A]", "rss_url": "https://example.com/a.rss"},
                        {
                            "name": "[#B]",
                            "rss_url": "https://example.com/b.rss",
                            "enabled": False,
                            "chat_id": "12345",
                        },
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            feeds = load_feeds_from_file(feeds_path)
            self.assertEqual(
                feeds,
                [
                    FeedSource(name="[#A]", rss_url="https://example.com/a.rss", enabled=True, chat_id=None),
                    FeedSource(name="[#B]", rss_url="https://example.com/b.rss", enabled=False, chat_id="12345"),
                ],
            )

            bad_path = Path(tmpdir) / "bad_feeds.json"
            bad_path.write_text(json.dumps([{"name": "[#OnlyName]"}]), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_feeds_from_file(bad_path)

            kcg_path = Path(tmpdir) / "kcg_feeds.json"
            kcg_path.write_text(
                json.dumps([
                    {
                        "name": "[#勞工局首頁]",
                        "type": "kcg_html",
                        "url": "https://labor.kcg.gov.tw/News.aspx?n=1&sms=2",
                    }
                ], ensure_ascii=False),
                encoding="utf-8",
            )
            kcg_feeds = load_feeds_from_file(kcg_path)
            self.assertEqual(
                kcg_feeds,
                [
                    FeedSource(
                        name="[#勞工局首頁]",
                        rss_url="https://labor.kcg.gov.tw/News.aspx?n=1&sms=2",
                        enabled=True,
                        chat_id=None,
                        source_type="kcg_html",
                    )
                ],
            )
            self.assertIsInstance(
                build_fetcher(kcg_feeds[0], timeout_seconds=10.0, session=MagicMock(spec=requests.Session)),
                KcgHtmlFetcher,
            )

            bad_type_path = Path(tmpdir) / "bad_type.json"
            bad_type_path.write_text(
                json.dumps([{"name": "[#X]", "type": "unknown", "url": "https://example.com"}]),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_feeds_from_file(bad_type_path)

            tz_path = Path(tmpdir) / "tz_feeds.json"
            tz_path.write_text(
                json.dumps([
                    {
                        "name": "[#職安署新聞稿]",
                        "rss_url": "https://www.osha.gov.tw/48110/48417/48419/RssList",
                        "pubdate_tz_offset_hours": 8,
                    }
                ], ensure_ascii=False),
                encoding="utf-8",
            )
            tz_feeds = load_feeds_from_file(tz_path)
            self.assertEqual(tz_feeds[0].pubdate_tz_offset_hours, 8)
            built = build_fetcher(
                tz_feeds[0],
                timeout_seconds=10.0,
                session=MagicMock(spec=requests.Session),
            )
            self.assertIsInstance(built, FacebookRssFetcher)
            self.assertEqual(built.pubdate_tz_offset_hours, 8)

            bad_tz_path = Path(tmpdir) / "bad_tz.json"
            bad_tz_path.write_text(
                json.dumps([{"name": "[#BadTZ]", "rss_url": "https://a.test", "pubdate_tz_offset_hours": True}]),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_feeds_from_file(bad_tz_path)

    def test_run_feeds_once_isolates_failures_skips_disabled_and_routes_chat_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = SeenPostsStore(Path(tmpdir) / "seen_posts.json")
            default_notifier = MagicMock()
            default_notifier.chat_id = "default_chat"
            custom_notifier = MagicMock()
            custom_notifier.chat_id = "custom_chat"

            feeds = [
                FeedSource(name="[#Fail]", rss_url="https://example.com/fail.rss"),
                FeedSource(name="[#Disabled]", rss_url="https://example.com/off.rss", enabled=False),
                FeedSource(name="[#Default]", rss_url="https://example.com/ok1.rss"),
                FeedSource(name="[#Custom]", rss_url="https://example.com/ok2.rss", chat_id="custom_chat"),
            ]

            def fake_fetch(self_fetcher: FacebookRssFetcher) -> list[FacebookPost]:
                if self_fetcher.rss_url.endswith("fail.rss"):
                    raise FacebookFetchError("HTTP 502")
                if self_fetcher.rss_url.endswith("ok1.rss"):
                    return [FacebookPost(post_id="p1", url="https://example.com/1", text="公告一")]
                if self_fetcher.rss_url.endswith("ok2.rss"):
                    return [FacebookPost(post_id="p2", url="https://example.com/2", text="公告二")]
                raise AssertionError(f"Disabled feed should not be fetched: {self_fetcher.rss_url}")

            with patch.object(FacebookRssFetcher, "fetch_latest_posts", fake_fetch):
                notified, failures = run_feeds_once(
                    feeds=feeds,
                    store=store,
                    notifier=default_notifier,
                    notifier_factory=lambda cid: custom_notifier if cid == "custom_chat" else default_notifier,
                )

            self.assertEqual(notified, 2)
            self.assertEqual(failures, 1)
            default_notifier.send_post_notification.assert_called_once()
            self.assertEqual(default_notifier.send_post_notification.call_args.kwargs["page_name"], "[#Default]")
            custom_notifier.send_post_notification.assert_called_once()
            self.assertEqual(custom_notifier.send_post_notification.call_args.kwargs["page_name"], "[#Custom]")

            reloaded = SeenPostsStore(Path(tmpdir) / "seen_posts.json")
            self.assertTrue(reloaded.is_seen(post_id="p1"))
            self.assertTrue(reloaded.is_seen(post_id="p2"))

    def test_run_feeds_once_seed_only_records_without_notifying(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = SeenPostsStore(Path(tmpdir) / "seen_posts.json")
            notifier = MagicMock()
            notifier.chat_id = "default_chat"
            feeds = [FeedSource(name="[#Feed1]", rss_url="https://example.com/1.rss")]

            with patch.object(
                FacebookRssFetcher,
                "fetch_latest_posts",
                return_value=[
                    FacebookPost(post_id="seed_1", url="https://example.com/s1", text="舊貼文"),
                    FacebookPost(post_id="seed_2", url="https://example.com/s2", text=""),
                ],
            ):
                seeded, failures = run_feeds_once(
                    feeds=feeds,
                    store=store,
                    notifier=notifier,
                    seed_only=True,
                )

            self.assertEqual(seeded, 2)
            self.assertEqual(failures, 0)
            notifier.send_post_notification.assert_not_called()
            reloaded = SeenPostsStore(Path(tmpdir) / "seen_posts.json")
            self.assertTrue(reloaded.is_seen(post_id="seed_1"))
            self.assertTrue(reloaded.is_seen(post_id="seed_2"))

    def test_is_post_expired_checks_three_day_threshold(self) -> None:
        now_ts = 1_800_000_000
        three_days = 3 * 86400
        self.assertFalse(is_post_expired(None, 3.0, now_ts=now_ts))
        self.assertFalse(is_post_expired(now_ts - three_days, 0.0, now_ts=now_ts))
        self.assertFalse(is_post_expired(now_ts - (three_days - 1), 3.0, now_ts=now_ts))
        self.assertTrue(is_post_expired(now_ts - three_days, 3.0, now_ts=now_ts))
        self.assertTrue(is_post_expired(now_ts - (three_days + 3600), 3.0, now_ts=now_ts))

    def test_run_once_skips_posts_three_days_or_older(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = SeenPostsStore(Path(tmpdir) / "seen_posts.json")
            now_ts = 1_800_000_000
            three_days = 3 * 86400
            fetcher = MagicMock()
            fetcher.fetch_latest_posts.return_value = [
                FacebookPost(
                    post_id="old_exact",
                    url="https://fb.com/old_exact",
                    text="剛好滿三天的貼文",
                    creation_time=now_ts - three_days,
                    published_at="2027-01-12 00:00:00 (UTC+8)",
                ),
                FacebookPost(
                    post_id="old_very",
                    url="https://fb.com/old_very",
                    text="五天前的貼文",
                    creation_time=now_ts - 5 * 86400,
                    published_at="2027-01-10 00:00:00 (UTC+8)",
                ),
                FacebookPost(
                    post_id="fresh_1",
                    url="https://fb.com/fresh",
                    text="一天前的貼文",
                    creation_time=now_ts - 86400,
                    published_at="2027-01-14 00:00:00 (UTC+8)",
                ),
                FacebookPost(
                    post_id="no_time",
                    url="https://fb.com/no_time",
                    text="沒有時間欄位的貼文",
                    creation_time=None,
                    published_at=None,
                ),
            ]
            notifier = MagicMock()
            notifier.send_post_notification.return_value = {"ok": True}

            count = run_once(
                fetcher=fetcher,
                store=store,
                notifier=notifier,
                page_name="[#KCG臉書]",
                max_post_age_days=3.0,
                now_ts=now_ts,
            )
            self.assertEqual(count, 2)
            sent_urls = [
                call.kwargs["post_url"]
                for call in notifier.send_post_notification.call_args_list
            ]
            self.assertEqual(sent_urls, ["https://fb.com/fresh", "https://fb.com/no_time"])

            reloaded = SeenPostsStore(Path(tmpdir) / "seen_posts.json")
            self.assertTrue(reloaded.is_seen(post_id="old_exact"))
            self.assertTrue(reloaded.is_seen(post_id="old_very"))
            self.assertTrue(reloaded.is_seen(post_id="fresh_1"))
            self.assertTrue(reloaded.is_seen(post_id="no_time"))

    def test_run_once_notify_on_update_sends_when_published_at_is_newer(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = SeenPostsStore(Path(tmpdir) / "seen_posts.json")
            url = "https://poai.kcg.gov.tw/News_Content.aspx?n=1&sms=2&s=JOB1"
            store.mark_seen(
                post_id=url,
                post_url=url,
                metadata={"published_at": "2026-12-08 09:49:00 (UTC+8)", "feed": "[#博訓中心首頁]"},
            )
            store.save()

            now_ts = 1_797_585_000  # 2026-12-18 afternoon
            fetcher = MagicMock()
            fetcher.fetch_latest_posts.return_value = [
                FacebookPost(
                    post_id=url,
                    url=url,
                    text="身障職缺（已更新）",
                    creation_time=now_ts - 600,
                    published_at="2026-12-18 15:45:00 (UTC+8)",
                )
            ]
            notifier = MagicMock()
            notifier.send_post_notification.return_value = {"ok": True}

            # Default (notify_on_update=False) skips already-seen URL.
            self.assertEqual(
                run_once(
                    fetcher=fetcher,
                    store=store,
                    notifier=notifier,
                    page_name="[#博訓中心首頁]",
                    now_ts=now_ts,
                    notify_on_update=False,
                ),
                0,
            )
            # With notify_on_update=True, newer timestamp triggers notification and updates stored record.
            self.assertEqual(
                run_once(
                    fetcher=fetcher,
                    store=store,
                    notifier=notifier,
                    page_name="[#博訓中心首頁]",
                    now_ts=now_ts,
                    notify_on_update=True,
                ),
                1,
            )
            notifier.send_post_notification.assert_called_once()
            self.assertEqual(
                store.get_record(post_id=url, post_url=url)["published_at"],
                "2026-12-18 15:45:00 (UTC+8)",
            )
            # Re-running with the same updated timestamp does not resend.
            self.assertEqual(
                run_once(
                    fetcher=fetcher,
                    store=store,
                    notifier=notifier,
                    page_name="[#博訓中心首頁]",
                    now_ts=now_ts,
                    notify_on_update=True,
                ),
                0,
            )


@unittest.skipUnless(HAS_REQUESTS, "requests is not installed in the current environment")
class TestAlertStateAndNotifications(unittest.TestCase):
    def test_alert_threshold_cooldown_and_recovery_lifecycle(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            state_path = Path(tmpdir) / "alert_state.json"
            store = AlertStateStore(
                state_path,
                failure_threshold=2,
                cooldown_seconds=3600,
            )

            # 1st failure: below threshold -> no alert, but persisted.
            alerts, recoveries = store.evaluate(
                [FeedOutcome(name="[#A]", url="https://a.test", error="HTTP 502")],
                now_ts=1000,
            )
            self.assertEqual(alerts, [])
            self.assertEqual(recoveries, [])
            store.save()

            # 2nd consecutive failure: triggers alert.
            reloaded = AlertStateStore(state_path, failure_threshold=2, cooldown_seconds=3600)
            alerts, recoveries = reloaded.evaluate(
                [FeedOutcome(name="[#A]", url="https://a.test", error="Timeout")],
                now_ts=2000,
            )
            self.assertEqual(len(alerts), 1)
            self.assertEqual(alerts[0].consecutive_failures, 2)
            self.assertEqual(recoveries, [])
            reloaded.mark_alerts_sent(["[#A]"], now_ts=2000)
            reloaded.save()

            # 3rd failure within cooldown: suppressed.
            reloaded = AlertStateStore(state_path, failure_threshold=2, cooldown_seconds=3600)
            alerts, recoveries = reloaded.evaluate(
                [FeedOutcome(name="[#A]", url="https://a.test", error="Timeout")],
                now_ts=3000,
            )
            self.assertEqual(alerts, [])
            self.assertEqual(recoveries, [])
            reloaded.save()

            # 4th failure after cooldown elapsed: alerts again.
            alerts, _ = reloaded.evaluate(
                [FeedOutcome(name="[#A]", url="https://a.test", error="Still down")],
                now_ts=5600,
            )
            self.assertEqual(len(alerts), 1)
            self.assertEqual(alerts[0].consecutive_failures, 4)
            reloaded.mark_alerts_sent(["[#A]"], now_ts=5600)
            reloaded.save()

            # Recovery emits RecoveryCandidate and clears state once sent.
            alerts, recoveries = reloaded.evaluate(
                [FeedOutcome(name="[#A]", url="https://a.test")],
                now_ts=6000,
            )
            self.assertEqual(alerts, [])
            self.assertEqual(
                recoveries,
                [RecoveryCandidate(name="[#A]", url="https://a.test", prior_failures=4)],
            )
            reloaded.mark_recoveries_sent(["[#A]"])
            reloaded.save()
            self.assertEqual(len(AlertStateStore(state_path)), 0)

    def test_transient_single_failure_recovers_silently(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            state_path = Path(tmpdir) / "alert_state.json"
            store = AlertStateStore(state_path, failure_threshold=2, cooldown_seconds=3600)
            alerts, recoveries = store.evaluate(
                [FeedOutcome(name="[#A]", url="https://a.test", error="Flaky")],
                now_ts=100,
            )
            self.assertEqual((alerts, recoveries), ([], []))
            alerts, recoveries = store.evaluate(
                [FeedOutcome(name="[#A]", url="https://a.test")],
                now_ts=200,
            )
            self.assertEqual((alerts, recoveries), ([], []))
            self.assertEqual(len(store), 0)

    def test_format_alert_and_recovery_messages_escape_html(self) -> None:
        alert_msg = format_alert_message(
            [AlertCandidate(name="[#A&B]", url="https://a.test", consecutive_failures=2, error="<502> bad")],
            now_ts=1_796_702_400,
        )
        self.assertIn("[#A&amp;B]", alert_msg)
        self.assertIn("&lt;502&gt; bad", alert_msg)
        self.assertIn("連續失敗 2 次", alert_msg)

        rec_msg = format_recovery_message(
            [RecoveryCandidate(name="[#A&B]", url="https://a.test", prior_failures=3)],
            now_ts=1_796_702_400,
        )
        self.assertIn("[#A&amp;B]", rec_msg)
        self.assertIn("先前連續失敗 3 次", rec_msg)

    def test_run_feeds_once_sends_alerts_and_recovery_to_alert_notifier(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            seen_store = SeenPostsStore(Path(tmpdir) / "seen_posts.json")
            alert_store = AlertStateStore(
                Path(tmpdir) / "alert_state.json",
                failure_threshold=2,
                cooldown_seconds=3600,
            )
            default_notifier = MagicMock()
            default_notifier.chat_id = "public_chat"
            alert_notifier = MagicMock()
            alert_notifier.chat_id = "admin_chat"

            feeds = [FeedSource(name="[#Test]", rss_url="https://example.com/feed.rss")]

            # Cycle 1: fails -> no alert yet.
            with patch.object(FacebookRssFetcher, "fetch_latest_posts", side_effect=FacebookFetchError("HTTP 502")):
                run_feeds_once(
                    feeds=feeds,
                    store=seen_store,
                    notifier=default_notifier,
                    alert_store=alert_store,
                    alert_notifier=alert_notifier,
                    now_ts=1000,
                )
            alert_notifier.send_message.assert_not_called()

            # Cycle 2: fails again -> alert sent to alert_notifier only.
            with patch.object(FacebookRssFetcher, "fetch_latest_posts", side_effect=FacebookFetchError("HTTP 502")):
                run_feeds_once(
                    feeds=feeds,
                    store=seen_store,
                    notifier=default_notifier,
                    alert_store=alert_store,
                    alert_notifier=alert_notifier,
                    now_ts=2000,
                )
            alert_notifier.send_message.assert_called_once()
            self.assertIn("⚠️ RSS / 爬蟲異常告警", alert_notifier.send_message.call_args.args[0])
            default_notifier.send_message.assert_not_called()

            # Cycle 3: recovers -> recovery sent to alert_notifier.
            alert_notifier.send_message.reset_mock()
            with patch.object(FacebookRssFetcher, "fetch_latest_posts", return_value=[]):
                run_feeds_once(
                    feeds=feeds,
                    store=seen_store,
                    notifier=default_notifier,
                    alert_store=alert_store,
                    alert_notifier=alert_notifier,
                    now_ts=3000,
                )
            alert_notifier.send_message.assert_called_once()
            self.assertIn("✅ RSS / 爬蟲已恢復正常", alert_notifier.send_message.call_args.args[0])


if __name__ == "__main__":
    unittest.main()
