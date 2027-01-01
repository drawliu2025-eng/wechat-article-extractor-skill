"""Offline regression suite for PR #2 deterministic hardening (F1, F3, F4, F5)."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import tracemalloc
import unittest
from unittest.mock import MagicMock, patch
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import wechat_public_article_extract as reader
import wechat_public_article_media as media

URL = "https://mp.weixin.qq.com/s/pr2-synthetic"


def _pick_first_candidate(prompt, *args, **kwargs):
    data = json.loads(prompt.split("DATA:\n", 1)[1])
    ids = [data["candidates"][0]["id"]] if data["candidates"] else []
    return json.dumps({"tool_plan": {"node_ids": ids, "mode": "text"}, "diagnosis": "mock"})


def _run_cli(responses, *, use_model=False, runner=_pick_first_candidate):
    calls = []

    def fake_fetch(url, ua, timeout):
        idx = len(calls)
        calls.append((url, ua))
        item = responses[min(idx, len(responses) - 1)]
        if isinstance(item, Exception):
            raise item
        return item

    argv = ["reader", URL, "--include-text", "--no-media"]
    if not use_model:
        argv.append("--no-model")
    buf = io.StringIO()
    with patch.object(reader, "fetch", side_effect=fake_fetch), \
            patch.object(reader, "model_runner", side_effect=runner) as model_mock, \
            patch.object(sys, "argv", argv), \
            contextlib.redirect_stdout(buf):
        rc = reader.main()
    return rc, json.loads(buf.getvalue()), len(calls), model_mock.call_count


class TestF3IterativeDomAndMediaTags(unittest.TestCase):
    def test_deep_nested_sections_1500_cli_no_recursion_error(self):
        html_doc = '<div id="js_content">' + "<section>" * 1500 + "深层正文" + "</section>" * 1500 + "</div>"
        rc, payload, fetches, models = _run_cli([(200, html_doc)])
        self.assertEqual((rc, fetches, models), (0, 1, 0))
        self.assertEqual(payload["content_status"], "text_complete")
        self.assertEqual(payload["text"], "深层正文")

    def test_dom_text_newlines_excluded_and_negative_index(self):
        dom = reader.DOM("<div>甲<span>乙</span><script>忽略</script>丙</div>")
        self.assertEqual(dom.text(0), "甲\n乙\n\n丙")
        self.assertEqual(dom.text(1), "甲\n乙\n\n丙")
        self.assertEqual(dom.text(-1), "")  # <script>
        self.assertEqual(list(dom.descendants(0, skip_excluded=False)), [0, 1, 2, 3])
        self.assertEqual(list(dom.descendants(0, skip_excluded=True)), [0, 1, 2])
        self.assertFalse(dom.excluded(1))
        self.assertTrue(dom.excluded(3))
        self.assertIsNone(dom.excluded(-1))
        self.assertIsNone(dom.excluded(len(dom.nodes)))

        short = reader.DOM("<p>X</p>")
        self.assertEqual(short.text(-2), "X")
        self.assertEqual(short.text(-1), "X")
        with self.assertRaises(IndexError):
            short.text(-3)
        with self.assertRaises(IndexError):
            short.text(2)

    def test_deep_nonempty_dom_cache_does_not_grow_quadratically(self):
        for depth in (1000, 2000, 4000):
            dom = reader.DOM("<div>甲" * depth + "</div>" * depth)
            text = dom.text(0)
            self.assertEqual(text.count("甲"), depth)
            unique_bytes = sum(sys.getsizeof(v) for v in {id(v): v for v in dom._text_cache.values()}.values())
            self.assertEqual(unique_bytes, 0)

        empty_dom = reader.DOM("<div>" * 2000 + "</div>" * 2000)
        self.assertEqual(empty_dom.text(0), "")
        self.assertEqual(len(empty_dom._text_cache), 2001)
        unique_empty_bytes = sum(sys.getsizeof(v) for v in {id(v): v for v in empty_dom._text_cache.values()}.values())
        self.assertLessEqual(unique_empty_bytes, 64)

        # R5: anchorless deep non-empty tree produces accurate bounded previews in O(N) with 0 cache bytes.
        anchorless = "<div>甲" * 2000 + "</div>" * 2000
        seen = []

        def capture(prompt):
            seen.extend(json.loads(prompt.split("DATA:\n", 1)[1])["candidates"])
            return json.dumps({"tool_plan": {"node_ids": [seen[0]["id"]], "mode": "text"}})

        res = reader.extract_page(anchorless, runner=capture)
        self.assertEqual(len(seen), 12)
        self.assertEqual(seen[0]["text"].count("甲"), 2000)
        self.assertEqual(seen[11]["text"].count("甲"), 1989)
        self.assertEqual(res["content_status"], "text_complete")

    def test_wide_js_content_tracemalloc_peak_bounded(self):
        # S5 + Z2: 4,000 <p> leaves inside #js_content must avoid per-leaf deque overhead and duplicate anchor passes.
        doc = '<div id="js_content">' + "<p>这是一段正文</p>" * 4000 + "</div>"
        reader.extract_page(doc, allow_model=False)
        tracemalloc.start()
        try:
            res = reader.extract_page(doc, allow_model=False)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertEqual(res["content_status"], "text_complete")
        self.assertEqual(res["text"].count("这是一段正文"), 4000)
        self.assertLessEqual(peak, 2_700_000)

    def test_shared_deep_ancestors_with_many_sibling_anchors_stay_linear(self):
        # Z2 + AA2 + AB3: shared deep ancestors, nested anchors, and many sibling inline anchors stay O(N).
        n = 1000
        doc = "<div>" * n + '<div id="js_content">甲</div>' * n + "</div>" * n
        res = reader.extract_page(doc, allow_model=False)
        self.assertEqual(res["content_status"], "text_complete")
        self.assertEqual(res["text"].count("甲"), n)
        self.assertEqual(len(res["text"]), n * 2 - 1)
        for stress in (
            '<div id="js_content">甲' * n + "</div>" * n,
            '<span id="js_content">甲' * n + "</span>" * n,
            '<div id="js_content">甲' + '<span id="js_panel_like_title">乙</span>' * n + "</div>",
        ):
            dom = reader.DOM(stress)
            info = {}
            self.assertFalse(reader._is_blocked(dom, "", "", scan_info=info))
            self.assertFalse(reader._selected_anchors_blocked(dom, info))
        ab3_doc = '<div id="js_content">甲' + '<span id="js_panel_like_title">乙</span>' * n + "</div>"
        ab3_res = reader.extract_page(ab3_doc, allow_model=False)
        self.assertEqual(ab3_res["content_status"], "text_complete")
        self.assertEqual(ab3_res["text"].count("乙"), n * 2)

    def test_malformed_media_url_preserves_readable_text(self):
        html_doc = '<div id="js_content">正常正文<mp-common-videosnap data-url="https://["></mp-common-videosnap></div>'
        rc, payload, fetches, models = _run_cli([(200, html_doc)], use_model=True)
        self.assertEqual((rc, fetches, models), (3, 1, 1))
        self.assertEqual(payload["content_status"], "media_pending")
        self.assertEqual(payload["text"], "正常正文")
        self.assertEqual(payload["media"][0]["kind"], "mp-common-videosnap")
        self.assertEqual(payload["media"][0]["url"], "https://[")

    def test_template_hidden_js_content_ignored_in_cli(self):
        html_doc = '<template><div id="js_content">旧稿</div></template><div id="js_content">新稿</div>'
        rc, payload, fetches, models = _run_cli([(200, html_doc)])
        self.assertEqual((rc, fetches, models), (0, 1, 0))
        self.assertEqual(payload["text"], "新稿")
        self.assertEqual(payload["content_status"], "text_complete")

    def test_noscript_only_js_content_not_selected_in_cli(self):
        html_doc = '<noscript><div id="js_content">备用稿</div></noscript>'
        rc, payload, fetches, models = _run_cli([(200, html_doc)])
        self.assertEqual((rc, fetches, models), (1, 2, 0))
        self.assertEqual(payload["content_status"], "unknown_structure")
        self.assertEqual(payload["text"], "")

    def test_mp_common_media_tags_and_attributes_recognized(self):
        html_doc = (
            '<div id="js_content">'
            '<mp-common-mpaudio voice_encode_fileid="MzI1_audio" src="https://res.wx.qq.com/voice?id=1"></mp-common-mpaudio>'
            '<mp-common-videosnap data-id="snap_42" data-url="https://finder.example.invalid/v"></mp-common-videosnap>'
            "</div>"
        )
        result = reader.extract_page(html_doc, allow_model=False)
        self.assertEqual(result["content_status"], "media_pending")
        self.assertFalse(result["ok"])
        self.assertEqual(
            [(m["kind"], m["id"], m["url"]) for m in result["media"]],
            [
                ("mp-common-mpaudio", "MzI1_audio", "https://res.wx.qq.com/voice?id=1"),
                ("mp-common-videosnap", "snap_42", "https://finder.example.invalid/v"),
            ],
        )


class TestF1ScopedErrorAndPaywallDetection(unittest.TestCase):
    def test_explicit_error_containers_block_with_zero_model_calls(self):
        samples = [
            '<div class="global_error_msg warn">链接已过期</div>',
            '<title>微信公众平台</title><div class="global_error_msg">链接<span>已过期</span></div><div id="js_content"></div>',
            '<div class="global_error_msg">链接<wbr>已过期</div><div id="js_content">试读</div>',
            '<div class="weui-msg"><h2 class="weui-msg__title">链接已过期</h2></div>',
            '<div class="weui-msg">链接<span class="rich_media_title">已过期</span></div><div id="js_content">试读</div>',
            '<h1 id="activity-name">该文章为<span class="weui-msg__title">付费内容</span></h1><div id="js_content">试读</div>',
            '<div class="weui-msg__title">链接<b>已过期</b></div><div id="js_content">试读</div>',
            '<div class="weui-msg__title">链接<bdi>已过期</bdi></div><div id="js_content">试读</div>',
            '<div class="weui-msg_warn">链接<span>已过期</span></div><div id="js_content">相关推荐</div>',
            '<div class="weui-msg--error">链接<span>已过期</span></div><div id="js_content">相关推荐</div>',
            '<div class="weui-msg-error">链接<span>已过期</span></div><div id="js_content">相关推荐</div>',
            '<div id="js_global_error_msg">系统出错，请稍后再试</div>',
            '<div class="weui-msg__desc">该内容已被发布者删除</div>',
        ]
        for html_doc in samples:
            with self.subTest(html=html_doc):
                rc, payload, _, models = _run_cli([(200, html_doc)], use_model=True)
                self.assertEqual(rc, 1)
                self.assertEqual(payload["content_status"], "blocked")
                self.assertTrue(payload["blocker_suspected"])
                self.assertEqual(models, 0)

    def test_nested_benign_error_containers_stay_linear_and_unblocked(self):
        # R6: 1,000 nested .weui-msg wrappers with benign text must finish fast in single-pass O(N).
        html_doc = '<div class="weui-msg">' * 1000 + "说明" + "</div>" * 1000
        res = reader.extract_page(html_doc, allow_model=False)
        self.assertFalse(res["blocker_suspected"])
        self.assertEqual(res["content_status"], "unknown_structure")

    def test_empty_or_template_error_container_does_not_misblock(self):
        html_doc = (
            '<template><div class="global_error_msg warn">链接已过期</div>'
            '<header><h1 id="activity-name">该文章为付费内容</h1></header></template>'
            '<div class="global_error_msg"></div>'
            '<div id="js_content">正常正文内容</div>'
        )
        rc, payload, _, _ = _run_cli([(200, html_doc)])
        self.assertEqual(rc, 0)
        self.assertEqual(payload["content_status"], "text_complete")
        self.assertEqual(payload["text"], "正常正文内容")

    def test_paywall_in_og_title_msg_title_and_title_containers_blocks(self):
        samples = [
            '<meta property="og:title" content="该文章为付费内容"><div id="js_content">试读片段</div>',
            "<script>var msg_title='该文章为付费内容';</script><div id='js_content'>试读片段</div>",
            "<title>正常站点名</title><script>var msg_title='该文章为付费内容';</script><div id='js_content'>试读片段</div>",
            '<h1 id="activity-name">该文章为付费内容</h1><div id="js_content">试读片段</div>',
            '<header><h1 id="activity-name">该文章为付费内容</h1></header><div id="js_content">试读片段</div>',
            '<header><h1 id="activity-name">该文章<wbr>为付费内容</h1></header><div id="js_content">试读片段</div>',
            '<header><h2 class="rich_media_title">该文章为付费内容</h2></header><div id="js_content">试读片段</div>',
        ]
        for html_doc in samples:
            with self.subTest(html=html_doc):
                rc, payload, _, models = _run_cli([(200, html_doc)], use_model=True)
                self.assertEqual(rc, 1)
                self.assertEqual(payload["content_status"], "blocked")
                self.assertEqual(models, 0)

    def test_suffixed_login_and_verification_notices_with_punctuation_block(self):
        for notice in (
            "请登录后查看全文。",
            "完成验证后即可继续访问。",
            "请在微信客户端打开链接。",
            "请登录后查看全文",
            "当前环境异常。完成验证后即可继续访问",
            "当前环境异常。完成验证后即可继续访问。",
            "该文章为付费内容。请登录后查看全文。",
            "当前环境异常\n完成验证后即可继续访问",
        ):
            with self.subTest(notice=notice):
                rc, payload, _, models = _run_cli([(200, f"<div id=js_content>试读<p>{notice}</p></div>")], use_model=True)
                self.assertEqual((rc, payload["content_status"], models), (1, "blocked", 0))

        # S1 + T1 multi-phrase notices (including ASCII '.') in headings, sole body, and <article> candidates.
        for html_doc in (
            "<h1>当前环境异常。完成验证后即可继续访问</h1><div id=js_content>试读</div>",
            "<h1>当前环境异常.完成验证后即可继续访问</h1><div id=js_content>试读</div>",
            "<div id=js_content>当前环境异常。完成验证后即可继续访问。</div>",
            '<div id="js_content">当前环境异常.完成验证后即可继续访问。</div>',
            '<div id="js_content">当前环境异常. 完成验证后即可继续访问。</div>',
            "<article>该文章为付费内容。请登录后查看全文。</article>",
        ):
            with self.subTest(html=html_doc):
                rc, payload, _, models = _run_cli([(200, html_doc)], use_model=True)
                self.assertEqual((rc, payload["content_status"], models), (1, "blocked", 0))

        rc, payload, _, models = _run_cli([(200, "<div id=js_content><p>请登录后查看全文是常见提示。</p></div>")], use_model=True)
        self.assertEqual((rc, payload["content_status"], models), (0, "text_complete", 0))

    def test_mid_long_article_and_content_noencode_paywall_notices_block(self):
        long_pre = f'<div id="js_content"><pre><b>{"甲" * 20001}</b>\n该文章为付费内容\n{"乙" * 5001}</pre></div>'
        noencode_pre = r'<script>content_noencode="<pre><b>试读\x26示例</b>\n该文章为付费内容</pre>";</script>'
        for html_doc in (long_pre, noencode_pre):
            with self.subTest(prefix=html_doc[:40]):
                rc, payload, _, models = _run_cli([(200, html_doc)], use_model=True)
                self.assertEqual((rc, payload["content_status"], models), (1, "blocked", 0))

    def test_pre_bold_preview_with_standalone_paywall_notice_blocks_all_newlines(self):
        for sep in ("\n", "\r", "\r\n", "\u2028", "\u2029", "&#8232;", "\v", "\f", "\x85", "\x1c", "\x1d", "\x1e"):
            with self.subTest(sep=repr(sep)):
                html_doc = f'<div id="js_content"><pre><b>试读片段</b>{sep}该文章为付费内容</pre></div>'
                rc, payload, _, models = _run_cli([(200, html_doc)], use_model=True)
                self.assertEqual((rc, payload["content_status"], models), (1, "blocked", 0))
                # Y1: inline #js_content inside <pre> must inherit ancestor in_pre for all Unicode line separators.
                pre_first = f"<pre>提示：<span id=js_content>该文章为付费内容{sep}相关推荐</span></pre>"
                pre_last = f"<pre>提示：<span id=js_content>相关推荐{sep}该文章为付费内容</span></pre>"
                for pre_doc in (pre_first, pre_last):
                    for um in (False, True):
                        rc2, p2, _, m2 = _run_cli([(200, pre_doc)], use_model=um)
                        self.assertEqual((rc2, p2["content_status"], m2), (1, "blocked", 0))

        # Y1 negative control: inline prose inside <pre><span id=js_content> passes cleanly.
        rc, payload, _, models = _run_cli(
            [(200, "<pre>提示：<span id=js_content>解释“该文章为付费内容”的含义\n第二行正常说明</span></pre>")],
            use_model=True,
        )
        self.assertEqual((rc, payload["content_status"], models), (0, "text_complete", 0))

    def test_ordinary_prose_quoting_paywall_or_expired_not_misblocked(self):
        samples = [
            '<div id="js_content">如何理解“该文章为付费内容”这句话？</div>',
            '<div id="js_content"><p>如何理解<b>该文章为付费内容</b>这句话？</p></div>',
            '<div id="js_content"><p>作者在文中解释了\n<strong>该文章为付费内容</strong>\n这一提示。</p></div>',
            '<div id="js_content">解释“链接已过期”的成因。</div>',
            '<div id="js_content"><h2>链接已过期</h2><p>原因分析如下。</p></div>',
            '<title>元数据教程</title><div id="js_content">示例 <code>msg_title="该文章为付费内容"</code> 的含义</div>',
            '<h1 id="activity-name">系统出错？三步帮你修复</h1><div id="js_content">排查流程</div>',
            '<header><h1 id="activity-name">系统出错？<br>三步帮你修复</h1></header><div id="js_content">排查流程</div>',
            '<h1 id="activity-name">系统出错？<br>三步帮你修复</h1><div id="js_content">排查流程</div>',
            '<div id="js_content"><p>请登录后查看全文。这句话经常出现在网页里。</p></div>',
            '<div id="js_content">系统出错？三步帮你修复</div>',
            '<div id="js_content">系统出错<br>三步帮你修复</div>',
            '<p>相关推荐</p><div id="js_content">系统出错<br>三步帮你修复</div>',
            '<script>content_noencode="<div id=js_content>系统出错<br>三步帮你修复</div>";</script>',
            '<h1 id="activity-name">提示：<span id="js_content">如何理解“该文章为付费内容”？</span></h1>',
            '<h1 id="activity-name">提示：<span id="js_content">系统出错<br>三步帮你修复</span></h1>',
            '<div id="js_panel_like_title">提示：<span id="js_content">正常正文</span></div>',
            '<div id="js_content">提示：<span id="js_panel_like_title">正常正文</span></div>',
            '<div id="js_panel_like_title">该文章为付费内容<span id="js_content">的解释说明</span></div>',
            '<div id="js_panel_like_title">系统出错<br><span id="js_content">正常正文</span></div>',
            '<div id="js_content"><h1 id="activity-name">正文标题</h1><p>系统出错</p></div>',
            '<div id="js_content">该文章为付费内容<span id="js_panel_like_title">是什么意思？<br>今天讲解。</span></div>',
            '<div id="js_panel_like_title">该文章为付费内容<span id="js_content">是什么意思？<br>今天讲解。</span></div>',
            '<div id="js_content">该文章为付费内容<span id="js_panel_like_title">是什么意思？<br></span></div>',
            '<script>content_noencode="<div id=js_content>该文章为付费内容<span id=js_panel_like_title>是什么意思？<br>今天讲解。</span></div>";</script>',
            '<div id="js_content"><header><h1 id="activity-name">标题</h1></header>系统出错<br>三步帮你修复</div>',
            '<span id="js_panel_like_title">系统出错</span><span id="js_content">的原因有三种。</span>',
            '<span id="js_content">系统出错</span><span id="js_panel_like_title">的原因有三种。</span>',
            '<div id="js_panel_like_title">系统出错</div><div id="js_content">的原因有三种。</div>',
            '<script>content_noencode="<span id=js_panel_like_title>系统出错</span><span id=js_content>的原因有三种。</span>";</script>',
            '<p>相关推荐</p><div id="js_content"><h1 id="activity-name">该文章为付费内容？<br>是什么意思？</h1><p>今天讲解。</p></div>',
            '<p>相关推荐</p><div id="js_content"><h2 class="rich_media_title">请登录后查看全文？<br>怎么处理？</h2><p>今天讲解。</p></div>',
            '<script>content_noencode="<p>相关推荐</p><div id=js_content><h1 id=activity-name>该文章为付费内容？<br>是什么意思？</h1><p>今天讲解。</p></div>";</script>',
            '<script>content_noencode="<div id=js_content><p>这篇文章解释了“该文章为付费内容”的含义。</p></div>";</script>',
            '<script>content_noencode="<span>提示：</span><span id=js_content>这篇文章解释了“该文章为付费内容”的含义。</span>";</script>',
        ]
        for html_doc in samples:
            with self.subTest(html=html_doc):
                rc, payload, _, models = _run_cli([(200, html_doc)], use_model=True)
                self.assertEqual(rc, 0)
                self.assertEqual(payload["content_status"], "text_complete")
                self.assertEqual(models, 0)

        # Standalone paywall notices fail-closed (0 model calls) consistently across direct DOM, <blockquote>,
        # inline #js_content anchors, and decoded content_noencode fragments (no undecidable blockquote exemption).
        fail_closed_samples = [
            "<blockquote>该文章为付费内容</blockquote>",
            '<div id="js_content"><p>付费提示写作</p><blockquote>该文章为付费内容</blockquote><p>请看分析</p></div>',
            "<div><blockquote><div>该文章为付费内容</div></blockquote></div>",
            "<blockquote><p>该文章为付费内容。请登<span>录后查看全文。</span></p></blockquote><p>相关推荐</p>",
            "<blockquote><p>该文章为付费内容。请登<wbr>录后查看全文。</p></blockquote><p>相关推荐</p>",
            "<p>相关推荐</p><blockquote><p>该文章为付费内容。请登<span>录后查看全文。</span></p></blockquote>",
            '<p>相关推荐</p><blockquote><div id="js_content">该文章为付费内容</div></blockquote>',
            '<p>相关推荐</p><blockquote><span id="js_content">该文章为付费内容</span></blockquote>',
            '<p>相关推荐</p><blockquote> <span id="js_content">该文章为付费内容</span></blockquote>',
            '<p>相关推荐</p><blockquote>\n  <span id="js_panel_like_title">该文章为付费内容</span></blockquote>',
            '<blockquote>例子：<span id="js_content">该文章为付费内容</span></blockquote>',
            '<p>例子：<span id="js_content">该文章为付费内容</span></p>',
            '<span>提示：</span><span id="js_content">该文章为付费内容</span>',
            '<blockquote>相关推荐</blockquote><div id="js_content">系统出错</div>',
            '<div id="js_content">链接已过期</div><blockquote>相关推荐</blockquote>',
            '<p>相关推荐</p><div id="js_content">系统出错</div>',
            '<div id="js_content">系统出错<br>请稍后再试</div>',
            '<p>相关推荐</p><div id="js_content">系统出错<br>请稍后再试</div>',
            '<div id="js_content">链接已过期<br>请稍后再试</div>',
            '<p>相关推荐</p><div id="js_content">链接已过期<br>请稍后再试</div>',
            '<div id="js_content">系统出错<br>链接已过期</div>',
            '<p>相关推荐</p><div id="js_content">系统出错<br>链接已过期</div>',
            '<div id="js_content">系统出错：<br>请稍后再试</div>',
            '<pre>提示：<span id="js_content">系统出错\n请稍后再试</span>相关推荐</pre>',
            '<script>content_noencode="系统出错<br>请稍后再试";</script>',
            '<script>content_noencode="<p>相关推荐</p><div id=js_content>系统出错<br>请稍后再试</div>";</script>',
            '<script>content_noencode="<div id=js_content>链接已过期<br>请稍后再试</div>";</script>',
            '<script>content_noencode="<div id=js_content>系统出错<br>链接已过期</div>";</script>',
            '<h1 id="activity-name">提示：<span id="js_content">该文章为付费内容</span></h1>',
            '<h1 id="activity-name">提示：<span id="js_content">系统出错</span></h1>',
            '<h1 id="activity-name">提示：<span id="js_content">链接已过期</span></h1>',
            '<h1 id="activity-name">提示：<span id="js_content">系统出错<br>请稍后再试</span></h1>',
            '<h2 class="rich_media_title">提示：<span id="js_panel_like_title">该文章为付费内容</span></h2>',
            '<div id="activity-name">提示：<div id="js_content">系统出错<br>请稍后再试</div></div>',
            '<script>content_noencode="<h1 id=activity-name>提示：<span id=js_content>该文章为付费内容</span></h1>";</script>',
            '<script>content_noencode="<h1 id=activity-name>提示：<span id=js_content>系统出错<br>请稍后再试</span></h1>";</script>',
            '<div id="js_panel_like_title">提示：<span id="js_content">该文章为付费内容</span></div>',
            '<div id="js_content">提示：<span id="js_panel_like_title">该文章为付费内容</span></div>',
            '<div id="js_panel_like_title">提示：<span id="js_content">系统出错<br>请稍后再试</span></div>',
            '<div id="js_panel_like_title">请登<span id="js_content">录后查看全文</span></div>',
            '<p>相关推荐</p><div id="js_panel_like_title">系统出错<span id="js_content"><br>请稍后再试</span></div>',
            '<h1 id="activity-name">提示：<span id="js_panel_like_title">请登<span id="js_content">录后查看全文</span></span></h1>',
            '<script>content_noencode="<div id=js_panel_like_title>提示：<span id=js_content>该文章为付费内容</span></div>";</script>',
            '<script>content_noencode="<div id=js_content>提示：<span id=js_panel_like_title>该文章为付费内容</span></div>";</script>',
            '<div id="js_content"><header><h1 id="activity-name">标题</h1></header>系统出错</div>',
            '<p>相关推荐</p><div id="js_content"><header><h1 id="activity-name">标题</h1></header>系统出错</div>',
            '<div id="js_panel_like_title"><header><h2 class="rich_media_title">标题</h2></header>链接已过期</div>',
            '<div id="js_content"><header><h1 id="activity-name">标题</h1></header>系统出错<br>请稍后再试</div>',
            '<script>content_noencode="<div id=js_content><header><h1 id=activity-name>标题</h1></header>系统出错</div>";</script>',
            '<script>content_noencode="<div id=js_content><header><h1 id=activity-name>标题</h1></header>系统出错<br>请稍后再试</div>";</script>',
            '<span id="js_panel_like_title">系统出错</span><span id="js_content">请稍后再试</span>',
            '<div id="js_content">提示：<span id="js_content">该文章为付费内容</span></div>',
            '<div id="js_content">提示：<span id="js_content">系统出错</span></div>',
            '<div id="js_content">提示：<span id="js_content">系统出错<br>请稍后再试</span></div>',
            '<div id="js_panel_like_title">提示：<span id="js_panel_like_title">该文章为付费内容</span></div>',
            '<script>content_noencode="<div id=js_content>提示：<span id=js_content>该文章为付费内容</span></div>";</script>',
            '<script>content_noencode="<div id=js_panel_like_title>提示：<span id=js_panel_like_title>系统出错<br>请稍后再试</span></div>";</script>',
            '<div id="js_content"><h1 id="activity-name">提示：<span id="js_panel_like_title">该文章为付费内容</span></h1></div>',
            '<pre>提示：<span id="js_content">该文章为付费内容\n系统出错</span></pre>',
            '<script>content_noencode="<span>提示：</span><span id=js_content>该文章为付费内容</span>";</script>',
            '<script>content_noencode="<span id=js_content>该文章为付费内容</span><span>相关推荐</span>";</script>',
            '<p>相关推荐</p><blockquote><div id="js_panel_like_title">该文章为付费内容</div></blockquote>',
            '<blockquote><div id="js_content">该文章为付费内容</div></blockquote>',
            '<div><p>相关推荐</p><blockquote><div id="js_content">该文章为付费内容</div></blockquote></div>',
            '<article><p>相关推荐</p><blockquote><div id="js_content">该文章为付费内容</div></blockquote></article>',
            '<p>相关推荐</p><blockquote><article>该文章为付费内容</article></blockquote>',
            '<p>相关推荐</p><blockquote><div id="js_content"><span>该文章</span><wbr><span>为付费内容</span></div></blockquote>',
            '<h1 id="activity-name">题</h1><div id="js_content"><blockquote>该文章为付费内容</blockquote></div>',
            '<div class="rich_media_meta_list">作者</div><div id="js_content"><blockquote>该文章为付费内容</blockquote></div>',
            '<div id="js_content"><div class="rich_media_meta_list">作者</div><blockquote>该文章为付费内容</blockquote></div>',
            '<div id="js_content"> <span class="rich_media_meta_text">作者</span><blockquote>该文章为付费内容</blockquote></div>',
            '<div id="js_content">\n  <span class="rich_media_meta_text">作者</span>\n  <blockquote>该文章为付费内容</blockquote></div>',
            '<div id="js_content"><h1 id="activity-name">正常标题</h1><blockquote>该文章为付费内容</blockquote></div>',
            '<h1 id="activity-name">题</h1><div class="author">作者</div><article><blockquote>该文章为付费内容</blockquote></article>',
            '<article><blockquote>该文章为付费内容</blockquote></article><article>相关推荐</article>',
            '<div><blockquote>该文章为付费内容</blockquote></div><div>相关推荐</div>',
            '<section><blockquote>该文章为付费内容</blockquote></section><section>相关推荐</section>',
            '<div>相关推荐</div><div><blockquote>该文章为付费内容</blockquote></div>',
            '<script>content_noencode="<div><blockquote><article>该文章为付费内容</article></blockquote></div>";</script>',
            '<script>content_noencode="<div><p>试读</p><article>该文章为付费内容</article></div>";</script>',
            '<script>content_noencode="<article><blockquote>该文章为付费内容</blockquote></article><article>相关推荐</article>";</script>',
            '<script>content_noencode="<article><blockquote>该文章为付费内容</blockquote></article><article>系统出错</article>";</script>',
            '<script>content_noencode="<div><blockquote>该文章为付费内容</blockquote></div><div>相关推荐</div>";</script>',
            '<script>content_noencode="<section><blockquote>该文章为付费内容</blockquote></section><section>相关推荐</section>";</script>',
            '<script>content_noencode="<div>相关推荐</div><div><blockquote>该文章为付费内容</blockquote></div>";</script>',
        ]
        for html_doc in fail_closed_samples:
            for um in (False, True):
                with self.subTest(fail_closed=html_doc, use_model=um):
                    rc, payload, _, models = _run_cli([(200, html_doc)], use_model=um)
                    self.assertEqual((rc, payload["content_status"], models), (1, "blocked", 0))


class TestF4ToolPlanRetryAndEscapeGuard(unittest.TestCase):
    def test_parse_model_json_variants_and_rejections(self):
        self.assertEqual(reader._parse_model_json('```JSON\n{"a": 1}\n```'), {"a": 1})
        self.assertEqual(reader._parse_model_json('{"a": 1}'), {"a": 1})
        for bad in (None, 123, "[]", '"str"', "not-json"):
            with self.subTest(bad=bad):
                with self.assertRaises((ValueError, json.JSONDecodeError)):
                    reader._parse_model_json(bad)

    def test_tool_plan_validation_blocks_empty_node_ids_bypass_and_bad_types(self):
        dom = reader.DOM("<article title='t'>正文</article>")
        candidates = [{"id": 1, "tag": "article", "text": "正文"}]
        invalid_plans = [
            None,
            [],
            {"node_ids": [], "mode": "eval"},
            {"node_ids": [], "decode": "base64"},
            {"node_ids": [], "attributes": None},
            {"node_ids": [], "attributes": ["onclick"]},
            {"node_ids": [], "selector": "div"},
            {"node_ids": [True], "mode": "text"},
            {"node_ids": [1], "mode": "text_with_attributes", "attributes": None},
        ]
        for plan in invalid_plans:
            with self.subTest(plan=plan):
                with self.assertRaises(ValueError):
                    reader._validate_tool_plan(plan, candidates)
                res = reader.extract_page(
                    "<article>正文</article>",
                    runner=lambda _, p=plan: json.dumps({"tool_plan": p}),
                )
                self.assertEqual(res["model_fallback"]["status"], "failed")
                self.assertFalse(res["text_ok"])

    def test_tool_plan_decode_html_entities_and_valueless_attr(self):
        dom = reader.DOM('<article alt title="A &amp;amp; B">X &amp;amp; Y</article>')
        candidates = [{"id": 1, "tag": "article", "text": "X &amp; Y"}]
        text = reader.run_generated_tool(
            {"node_ids": [1], "mode": "text_with_attributes", "attributes": ["alt", "title"], "decode": "html_entities"},
            dom,
            candidates,
            "",
        )
        self.assertEqual(text, "X & Y\nA & B")

        # Body text and attributes must undergo the exact same decode count.
        same_dom = reader.DOM('<article title="&amp;amp;lt;">&amp;amp;lt;</article>')
        same_cands = [{"id": 1, "tag": "article", "text": "&amp;lt;"}]
        self.assertEqual(
            reader.run_generated_tool(
                {"node_ids": [1], "mode": "text_with_attributes", "attributes": ["title"], "decode": "html_entities"},
                same_dom,
                same_cands,
                "",
            ),
            "&lt;\n&lt;",
        )
        self.assertEqual(
            reader.run_generated_tool(
                {"node_ids": [1], "mode": "text_with_attributes", "attributes": ["title"]},
                same_dom,
                same_cands,
                "",
            ),
            "&amp;lt;\n&amp;lt;",
        )

        # Entity-only whitespace must fail after html.unescape().strip().
        blank_dom = reader.DOM("<article>&amp;nbsp;</article>")
        blank_candidates = [{"id": 1, "tag": "article", "text": "&nbsp;"}]
        with self.assertRaisesRegex(ValueError, "tool_plan_empty"):
            reader.run_generated_tool(
                {"node_ids": [1], "mode": "text", "decode": "html_entities"},
                blank_dom,
                blank_candidates,
                "",
            )

    def test_retry_preserves_attempt1_on_timeout_and_empty_shell(self):
        for second_attempt in (TimeoutError(), (200, ""), (200, "<html><body></body></html>")):
            with self.subTest(second=second_attempt):
                rc, payload, fetches, models = _run_cli(
                    [(200, "<article>首轮正文</article>"), second_attempt],
                    use_model=True,
                )
                self.assertEqual((rc, fetches, models), (0, 2, 1))
                self.assertEqual(payload["content_status"], "text_complete")
                self.assertEqual(payload["text"], "首轮正文")
                self.assertEqual(payload["method"], "normal_fetch")

    def test_retry_explicit_blocked_never_falls_back_to_attempt1(self):
        blocked_second = [
            (403, "forbidden"),
            (200, "<h1>当前环境异常</h1>"),
            (200, '<div class="global_error_msg warn">链接已过期</div>'),
        ]
        for second_attempt in blocked_second:
            with self.subTest(second=second_attempt):
                rc, payload, fetches, models = _run_cli(
                    [(200, "<article>首轮正文</article>"), second_attempt],
                    use_model=True,
                )
                self.assertEqual((rc, fetches, models), (1, 2, 0))
                self.assertEqual(payload["content_status"], "blocked")
                self.assertTrue(payload["blocker_suspected"])

    def test_double_quoted_content_noencode_hex_escape_guard(self):
        html_doc = '<script>var content_noencode = "<p>A\\x26B \\x26amp; C</p>";</script>'
        result = reader.extract_page(html_doc, allow_model=False)
        self.assertTrue(result["ok"])
        self.assertEqual(result["field"], "content_noencode")
        self.assertEqual(result["text"], "A&B & C")

        # Mixed hex + UTF-16 surrogate pairs must merge cleanly and encode to UTF-8 bytes.
        for quote in ('"', "'"):
            for esc in (r"\x26", r"\u0026"):
                doc = f"<script>content_noencode={quote}<p>A{esc}B\\uD83D\\uDE00</p>{quote};</script>"
                with self.subTest(quote=quote, esc=esc):
                    res = reader.extract_page(doc, allow_model=False)
                    self.assertEqual(res["content_status"], "text_complete")
                    self.assertEqual(res["text"].encode("utf-8"), b"A&B\xf0\x9f\x98\x80")

        # Escaped backslash before x26 stays literal; unescaped \x26 decodes.
        bs_doc = r'<script>content_noencode="<p>path\\x26 and \x26</p>";</script>'
        bs_res = reader.extract_page(bs_doc, allow_model=False)
        self.assertEqual(bs_res["text"], r"path\x26 and &")

        # Lone surrogate must be rejected and real UTF-8 CLI stdout must never crash.
        lone_doc = r'<script>content_noencode="<p>bad\uD83D</p>";</script>'
        raw_bytes = io.BytesIO()
        utf8_stdout = io.TextIOWrapper(raw_bytes, encoding="utf-8")
        with patch.object(reader, "fetch", return_value=(200, lone_doc)), \
                patch.object(sys, "argv", ["reader", URL, "--include-text", "--no-model", "--no-media"]), \
                contextlib.redirect_stdout(utf8_stdout):
            rc = reader.main()
        utf8_stdout.flush()
        payload = json.loads(raw_bytes.getvalue().decode("utf-8"))
        self.assertEqual(rc, 1)
        self.assertEqual(payload["content_status"], "unknown_structure")


class TestF5MediaUrlAndVisualValidation(unittest.TestCase):
    def test_video_sources_normalizes_default_port_and_rejects_userinfo_or_bad_ports(self):
        source = "\n".join([
            "video_id: 'wxv_ok_http80' filesize: '1024' url: 'http://mpvideo.qpic.cn:80/a.mp4?k=1'",
            "video_id: 'wxv_ok_https443' filesize: '2048' url: 'https://mpvideo.qpic.cn:443/b.mp4?k=2'",
            "video_id: 'wxv_userinfo' filesize: '1024' url: 'https://user:pass@mpvideo.qpic.cn/c.mp4'",
            "video_id: 'wxv_empty_at' filesize: '1024' url: 'https://@mpvideo.qpic.cn/d.mp4'",
            "video_id: 'wxv_bad_port' filesize: '1024' url: 'https://mpvideo.qpic.cn:8443/e.mp4'",
            "video_id: 'wxv_cross_port' filesize: '1024' url: 'http://mpvideo.qpic.cn:443/f.mp4'",
            "video_id: 'wxv_bad_host' filesize: '1024' url: 'https://evil.example/g.mp4'",
        ])
        records = media.video_sources(source)
        self.assertEqual(
            records,
            {
                "wxv_ok_http80": [(1024, "https://mpvideo.qpic.cn/a.mp4?k=1")],
                "wxv_ok_https443": [(2048, "https://mpvideo.qpic.cn/b.mp4?k=2")],
            },
        )

    def test_public_media_redirect_enforces_https_host_no_userinfo_standard_port(self):
        handler = media.PublicMediaRedirect()
        req = urllib.request.Request("https://mpvideo.qpic.cn/start.mp4")
        bad_targets = [
            "https://user:pass@mpvideo.qpic.cn/next.mp4",
            "https://@mpvideo.qpic.cn/next.mp4",
            "https://mpvideo.qpic.cn:8443/next.mp4",
            "http://mpvideo.qpic.cn/next.mp4",
            "https://evil.example/next.mp4",
        ]
        for target in bad_targets:
            with self.subTest(target=target):
                with self.assertRaisesRegex(ValueError, "MEDIA_REDIRECT_NOT_PUBLIC_CDN"):
                    handler.redirect_request(req, None, 302, "Found", {}, target)

        redirected = handler.redirect_request(req, None, 302, "Found", {}, "https://mpvideo.qpic.cn:443/next.mp4")
        self.assertEqual(redirected.full_url, "https://mpvideo.qpic.cn/next.mp4")

    def test_download_validates_pre_and_post_redirect_without_network(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "v.mp4"
            with patch("urllib.request.build_opener") as build_opener:
                for bad in (
                    "https://user:pass@mpvideo.qpic.cn/a.mp4",
                    "https://mpvideo.qpic.cn:8443/a.mp4",
                    "http://mpvideo.qpic.cn/a.mp4",
                    "https://evil.example/a.mp4",
                ):
                    with self.assertRaisesRegex(ValueError, "MEDIA_HOST_NOT_ALLOWED"):
                        media.download(bad, out, timeout=5)
                build_opener.assert_not_called()

            for bad_final in (
                "https://user:pass@mpvideo.qpic.cn/final.mp4",
                "https://mpvideo.qpic.cn:8443/final.mp4",
                "http://mpvideo.qpic.cn/final.mp4",
                "https://evil.example/final.mp4",
            ):
                fake_resp = MagicMock()
                fake_resp.__enter__.return_value = fake_resp
                fake_resp.url = bad_final
                fake_opener = MagicMock()
                fake_opener.open.return_value = fake_resp
                with patch("urllib.request.build_opener", return_value=fake_opener):
                    with self.assertRaisesRegex(ValueError, "MEDIA_HOST_NOT_ALLOWED"):
                        media.download("https://mpvideo.qpic.cn/start.mp4", out, timeout=5)
                fake_resp.read.assert_not_called()

    def test_analyze_rejects_bool_time_seconds_non_dict_and_blank_observations(self):
        def run_with_vision(vision_payload):
            with tempfile.TemporaryDirectory() as td:
                cached = Path(td) / "cached.mp4"
                cached.write_bytes(b"fake-mp4")
                fake_python = Path(td) / "python"
                fake_python.write_text("")

                def fake_subproc(cmd, **kwargs):
                    out_path = Path(cmd[cmd.index("--output") + 1])
                    sheet_path = out_path.with_suffix(".jpg")
                    sheet_path.write_bytes(b"fake-jpg")
                    out_path.write_text(json.dumps({
                        "duration_seconds": 10.0,
                        "elapsed_seconds": 0.1,
                        "audio": {"status": "no_speech_detected"},
                        "visual": {
                            "status": "frames_extracted",
                            "frame_count": 2,
                            "timestamps": [0.0, 1.0],
                            "sheet": str(sheet_path),
                        },
                    }))
                    proc = MagicMock()
                    proc.returncode = 3
                    return proc

                result = {"media": [{"kind": "video", "id": "wxv_1", "state": "not_understood"}]}
                source = "video_id: 'wxv_1' filesize: '100' url: 'https://mpvideo.qpic.cn/a.mp4'"
                runner = lambda prompt, **kw: {"text": json.dumps(vision_payload), "attempts": [{"route": "mock", "status": "succeeded"}]}
                with patch.object(media, "PYTHON", fake_python), \
                        patch("subprocess.run", side_effect=fake_subproc):
                    return media.analyze(result, source, runner, timeout=60, local_files={"wxv_1": str(cached)})

        bad_cases = [
            {"summary": "摘要", "observations": [{"time_seconds": True, "text": "画面"}]},
            {"summary": "摘要", "observations": [{"time_seconds": False, "text": "画面"}]},
            {"summary": "摘要", "observations": [{"time_seconds": -0.5, "text": "画面"}]},
            {"summary": "摘要", "observations": ["not-a-dict"]},
            {"summary": "摘要", "observations": [{"time_seconds": 0.0, "text": "   "}]},
            ["not-a-dict-vision"],
        ]
        for payload in bad_cases:
            with self.subTest(payload=payload):
                out = run_with_vision(payload)
                self.assertEqual(out["media"][0]["processing"]["status"], "failed")
                self.assertEqual(out["media"][0]["processing"]["error"], "ValueError")
                self.assertEqual(out["media_processing"]["status"], "failed")

        # Non-finite JSON timestamps (NaN / Inf) must also be rejected.
        for bad_num in ("NaN", "Infinity", "-Infinity"):
            with self.subTest(bad_num=bad_num):
                with tempfile.TemporaryDirectory() as td:
                    cached = Path(td) / "cached.mp4"
                    cached.write_bytes(b"fake-mp4")
                    fake_python = Path(td) / "python"
                    fake_python.write_text("")

                    def fake_subproc_nf(cmd, **kwargs):
                        out_path = Path(cmd[cmd.index("--output") + 1])
                        sheet_path = out_path.with_suffix(".jpg")
                        sheet_path.write_bytes(b"fake-jpg")
                        out_path.write_text(json.dumps({
                            "duration_seconds": 10.0,
                            "elapsed_seconds": 0.1,
                            "audio": {"status": "no_speech_detected"},
                            "visual": {"status": "frames_extracted", "frame_count": 1, "timestamps": [0.0], "sheet": str(sheet_path)},
                        }))
                        proc = MagicMock()
                        proc.returncode = 3
                        return proc

                    res = {"media": [{"kind": "video", "id": "wxv_1", "state": "not_understood"}]}
                    src = "video_id: 'wxv_1' filesize: '100' url: 'https://mpvideo.qpic.cn/a.mp4'"
                    raw_vision = f'{{"summary":"摘要","observations":[{{"time_seconds":{bad_num},"text":"画面"}}]}}'
                    with patch.object(media, "PYTHON", fake_python), patch("subprocess.run", side_effect=fake_subproc_nf):
                        out = media.analyze(res, src, lambda *a, **k: {"text": raw_vision, "attempts": []}, timeout=60, local_files={"wxv_1": str(cached)})
                    self.assertEqual(out["media"][0]["processing"]["status"], "failed")
                    self.assertEqual(out["media"][0]["processing"]["error"], "ValueError")

        good = run_with_vision({"summary": "摘要", "observations": [{"time_seconds": 1.0, "text": "展示图表"}]})
        self.assertEqual(good["media"][0]["processing"]["visual"]["status"], "sampled_understood")
        self.assertEqual(good["media"][0]["state"], "partially_understood")
        self.assertEqual(good["content_status"], "media_partial")
        self.assertFalse(good["ok"])


if __name__ == "__main__":
    unittest.main()
