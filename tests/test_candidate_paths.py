"""Offline contracts for candidate order, bounded work, and fallback receipts."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import wechat_public_article_extract as reader

URL = "https://mp.weixin.qq.com/s/synthetic"


class CandidatePaths(unittest.TestCase):
    def candidates(self, source):
        seen = []

        def choose(prompt):
            seen.extend(json.loads(prompt.split("DATA:\n", 1)[1])["candidates"])
            return json.dumps({"node_ids": [seen[0]["id"]] if seen else []})

        result = reader.extract_page(source, runner=choose)
        self.assertEqual(result["model_fallback"]["status"], "succeeded")
        return seen, result

    def test_late_semantic_nodes_replace_full_fallback_list(self):
        source = ("<p>skip</p>" * 25 + "<nav><section><main>hidden</main></section></nav>"
                  "<footer><article>hidden</article></footer><main> </main>"
                  "<article>A &amp; B</article><main>中文🌍</main>")
        seen, result = self.candidates(source)
        self.assertEqual([c["text"] for c in seen], ["A & B", "中文🌍"])
        self.assertEqual(result["text"], "A & B")

    def test_candidate_limit_and_image_scope(self):
        for tag in ("p", "article"):
            with self.subTest(tag=tag):
                source = "".join(f"<{tag}>{i}<img src='{i}'></{tag}>" for i in range(100))
                seen, result = self.candidates(source)
                expected = list(map(str, range(12)))
                self.assertEqual([c["text"] for c in seen], expected)
                self.assertEqual([img["url"] for img in result["images"]], expected)
                self.assertFalse(result["ok"])

    def test_scope_is_specific_to_images_and_iframes(self):
        source = ('<img src="outside"><iframe src="outside"></iframe>'
                  '<div id="js_content">X<img src="in"><iframe src="in"></iframe></div>'
                  '<iframe src="video-outside"></iframe><audio src="audio"></audio>')
        result = reader.extract_page(source, allow_model=False)
        self.assertEqual([img["url"] for img in result["images"]], ["in"])
        self.assertEqual([item["url"] for item in result["media"]],
                         ["in", "video-outside", "audio"])

    def test_only_retained_fallback_paragraphs_are_revisited(self):
        dom = reader.DOM("<p>fixture</p>" * 500)
        with patch.object(reader, "DOM", return_value=dom), \
                patch.object(dom, "text", wraps=dom.text) as text:
            reader.extract_page("synthetic", allow_model=False)
        # One page pass (root plus every child), then up to 12 candidates.
        self.assertLessEqual(text.call_count, len(dom.nodes) + 12)

    def test_visibility_filter_does_not_limit_media_traversal(self):
        dom = reader.DOM("<nav><p>X</p></nav><p>Y</p>")
        self.assertEqual(list(dom.descendants(0)), [0, 1, 2, 3])
        self.assertEqual([dom.excluded(i) for i in range(4)], [False, True, True, False])
        self.assertIsNone(dom.excluded(4))

    def test_excluded_ancestors_and_dirty_end_tags(self):
        seen, _ = self.candidates("<nav><div><p>X</nav><div>Y</div>"
                                  "<template><article>Z</article></template><p>尾<")
        self.assertEqual([c["text"] for c in seen], ["Y", "尾"])

    def test_complete_text_parsed_once_after_retry(self):
        with patch.object(reader, "fetch", side_effect=[
            TimeoutError(), (200, '<div id="js_content">A&#x1f310;中</div>')
        ]) as fetch, patch.object(reader, "DOM", wraps=reader.DOM) as dom, \
                patch.object(reader, "model_runner") as model:
            result = reader.read_url(URL)
        self.assertEqual(fetch.call_count, 2)
        self.assertEqual(result["text"], "A🌐中")
        self.assertEqual(result["method"], "wechat_ua_fallback")
        self.assertTrue(result["ok"])
        model.assert_not_called()
        self.assertEqual(dom.call_count, 1)

    def test_pending_media_still_calls_model_once_and_survives_timeout(self):
        source = '<div id="js_content">图文<img src="synthetic"></div>'
        with patch.object(reader, "fetch", return_value=(200, source)) as fetch, \
                patch.object(reader, "model_runner", side_effect=TimeoutError) as model:
            result = reader.read_url(URL, process_media=False)
        self.assertEqual((fetch.call_count, model.call_count), (1, 1))
        self.assertFalse(result["ok"])
        self.assertEqual(result["text"], "图文")
        self.assertEqual(result["model_fallback"]["error"], "TimeoutError")

    def test_empty_error_and_truncated_responses(self):
        for status, source, expected in [(200, "", "unknown_structure"),
                                         (503, "<article>body</article>", "blocked"),
                                         (200, "<script>content_noencode='cut", "unknown_structure")]:
            with self.subTest(status=status, source=source), \
                    patch.object(reader, "fetch", return_value=(status, source)) as fetch:
                result = reader.read_url(URL, allow_model=False)
                self.assertFalse(result["text_ok"])
                self.assertEqual(result["content_status"], expected)
                self.assertEqual(fetch.call_count, 2)

    def test_invalid_utf8_is_replaced_at_transport_boundary(self):
        with patch("urllib.request.urlopen") as urlopen:
            response = urlopen.return_value
            response.code = 200
            response.read.return_value = b'<div id="js_content">abc\xf0\x9f'
            result = reader.read_url(URL, allow_model=False)
            response.read.assert_called_once_with(12_000_001)
        self.assertEqual(result["text"], "abc\ufffd")
