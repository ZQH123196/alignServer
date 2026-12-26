"""英文等空白分词语言重建词时间戳回归（Item 141 / 2026-12-24 事故）。

事故根因：Qwen3-ForcedAligner 的 tokenize_space_lang 对空白分词语言按
`text.split()` 切段，clean_token 只保留 Unicode L/N 与 ASCII 撇号，所以
`Kun's`、`don't`、`black-haired`、`trifles—for` 都只算 1 个有效词；旧
`_rebuild_words_from_ground_truth` 用 `\\w+|[^\\w]` 把撇号、连字符、破折号
拆成多个有效词并按序号 1:1 硬套 fa_words，导致后续词时间戳整体前移一个词，
段尾 15–35 个词耗尽 fa_words 全部落成 0 时长。

本文件直接测试 `fa_word_rebuild`（pipeline 方法委托的唯一实现），并锁住
原文标点/空白 100% 保留、有效词与 FA 切分 1:1、纯标点块、无空格破折号、
数字/符号、中英混排以及 pipeline 接入点。
"""

import unittest
from pathlib import Path
from types import SimpleNamespace

from fa_word_rebuild import (
    rebuild_words_from_ground_truth,
    tokenize_space_lang,
)


def fa_word(start, end, text=""):
    return SimpleNamespace(start_time=start, end_time=end, text=text)


def make_fa_words(count, step=0.5, start=0.0):
    return [
        fa_word(start + i * step, start + (i + 1) * step)
        for i in range(count)
    ]


class TokenizeSpaceLangParityTests(unittest.TestCase):
    """镜像 Qwen3-ForcedAligner 的有效词切分。"""

    def test_contractions_and_possessives_are_single_tokens(self):
        self.assertEqual(
            tokenize_space_lang("Kun's don't it's O'Brien's"),
            ["Kun's", "don't", "it's", "O'Brien's"],
        )

    def test_hyphen_and_no_space_dash_are_single_tokens(self):
        self.assertEqual(
            tokenize_space_lang("black-haired trifles—for well-known"),
            ["blackhaired", "triflesfor", "wellknown"],
        )

    def test_punctuation_only_blocks_produce_no_tokens(self):
        self.assertEqual(tokenize_space_lang("… — !! -- ,, \n\t"), [])

    def test_leading_trailing_punctuation_is_stripped(self):
        self.assertEqual(
            tokenize_space_lang('(Hello,) "world"!'),
            ["Hello", "world"],
        )

    def test_numbers_and_symbols(self):
        self.assertEqual(
            tokenize_space_lang("Price: $3,150.50 — 50% off, 555-1234!"),
            ["Price", "315050", "50", "off", "5551234"],
        )
        self.assertEqual(tokenize_space_lang("A/B foo_bar"), ["AB", "foobar"])

    def test_typographic_apostrophe_and_combining_marks(self):
        # 弯撇号与组合音标不属于 L/N，被 clean_token 丢弃；预组合字母保留。
        self.assertEqual(tokenize_space_lang("don’t café e\u0301"), ["dont", "café", "e"])

    def test_single_apostrophe_segment_is_kept(self):
        # Qwen 的 is_kept_char 显式保留 ASCII `'`，单独成段也会产出一个词。
        self.assertEqual(tokenize_space_lang("' hello"), ["'", "hello"])

    def test_chinese_mixed_with_latin_splits_cjk_per_char(self):
        self.assertEqual(
            tokenize_space_lang("你好Kun's，世界don't know black-haired"),
            ["你", "好", "Kun's", "世", "界", "don't", "know", "blackhaired"],
        )

    def test_other_space_languages(self):
        self.assertEqual(
            tokenize_space_lang("l'homme est là"),
            ["l'homme", "est", "là"],
        )
        self.assertEqual(
            tokenize_space_lang("Schule—Straße"),
            ["SchuleStraße"],
        )
        self.assertEqual(
            tokenize_space_lang("кто-то здесь"),
            ["ктото", "здесь"],
        )


class RebuildWordsFromGroundTruthTests(unittest.TestCase):
    def rebuild(self, text, fa_words, lang="en-US"):
        rebuilt = rebuild_words_from_ground_truth(text, fa_words, lang)
        # 契约：所有输出拼接严格等于原文，不丢任何标点/空白。
        self.assertEqual("".join(w["text"] for w in rebuilt), text)
        return rebuilt

    def test_required_contraction_hyphen_dash_cases(self):
        text = "Kun's don't black-haired trifles—for"
        fa_words = [
            fa_word(0.0, 0.5),
            fa_word(0.5, 1.2),
            fa_word(1.2, 2.0),
            fa_word(2.0, 3.5),
        ]

        rebuilt = self.rebuild(text, fa_words)

        self.assertEqual(
            [(w["text"], w["start"], w["end"]) for w in rebuilt],
            [
                ("Kun's", 0.0, 0.5),
                (" ", 0.5, 0.5),
                ("don't", 0.5, 1.2),
                (" ", 1.2, 1.2),
                ("black-haired", 1.2, 2.0),
                (" ", 2.0, 2.0),
                ("trifles—for", 2.0, 3.5),
            ],
        )

    def test_long_paragraph_with_many_apostrophe_hyphen_words_has_no_tail_drift(self):
        words = [
            "Kun's", "don't", "black-haired", "trifles—for", "it's",
            "O'Brien's", "well-known", "mother-in-law", "can't", "we're",
            "state-of-the-art", "read—write", "she'll", "wouldn't",
            "twenty-one", "they've", "isn't", "up-to-date", "you're",
            "hasn't", "eye-opener", "didn't", "jack-o'-lantern", "aren't",
            "run—through", "let's", "cold-blooded",
        ]
        text = " ".join(words) + "."
        fa_words = make_fa_words(len(words), step=0.4)

        rebuilt = self.rebuild(text, fa_words)

        # 空格与句号是独立非有效 token，剩余条目即有效词。
        valid = [w for w in rebuilt if w["text"] not in (" ", ".")]
        self.assertEqual(len(valid), len(words))
        self.assertEqual([w["text"] for w in valid], words)

        # 有效词与 FA 词按顺序 1:1，且全程非零时长。
        for index, (word, entry) in enumerate(zip(fa_words, valid)):
            self.assertEqual(entry["start"], word.start_time, index)
            self.assertEqual(entry["end"], word.end_time, index)
            self.assertGreater(entry["end"], entry["start"], entry["text"])

        # 旧实现下这里尾段 15–35 个词会耗尽 fa_words 落成 0 时长。
        last_valid = valid[-1]
        self.assertEqual(last_valid["text"], "cold-blooded")
        self.assertAlmostEqual(last_valid["end"], 0.4 * len(words))
        self.assertEqual(rebuilt[-1]["text"], ".")
        self.assertEqual(rebuilt[-1]["start"], last_valid["end"])
        self.assertEqual(rebuilt[-1]["end"], last_valid["end"])

    def test_punctuation_only_block_gets_zero_times_and_keeps_text(self):
        text = "…—!? \n--"

        rebuilt = self.rebuild(text, [], lang="en-US")

        self.assertTrue(all(w["start"] == 0.0 and w["end"] == 0.0 for w in rebuilt))

    def test_punctuation_after_word_inherits_previous_end(self):
        text = "Hello — ..."
        rebuilt = self.rebuild(text, [fa_word(0.0, 1.0)])

        self.assertEqual(rebuilt[0], {"text": "Hello", "start": 0.0, "end": 1.0})
        for entry in rebuilt[1:]:
            self.assertEqual(entry["start"], 1.0, entry["text"])
            self.assertEqual(entry["end"], 1.0, entry["text"])

    def test_no_space_dash_word_consumes_exactly_one_fa_word(self):
        text = "trifles—for state-of-the-art—now"
        rebuilt = self.rebuild(text, [fa_word(0.0, 1.0), fa_word(1.0, 2.0)])

        valid = [w for w in rebuilt if w["end"] > w["start"]]
        self.assertEqual(
            [(w["text"], w["start"], w["end"]) for w in valid],
            [
                ("trifles—for", 0.0, 1.0),
                ("state-of-the-art—now", 1.0, 2.0),
            ],
        )

    def test_numbers_and_symbols_align_with_fa_tokens(self):
        text = "Price: $3,150.50 (50% off) — call 555-1234!"
        fa_words = make_fa_words(6, step=1.0)
        rebuilt = self.rebuild(text, fa_words)

        valid = [w for w in rebuilt if w["end"] > w["start"]]
        self.assertEqual(
            [w["text"] for w in valid],
            ["Price", "3,150.50", "50", "off", "call", "555-1234"],
        )
        self.assertEqual(
            [(w["start"], w["end"]) for w in valid],
            [(w.start_time, w.end_time) for w in fa_words],
        )

        # 有效词之外的所有标点/符号/空白都继承前一个有效词 end。
        valid_ids = {id(w) for w in valid}
        prev_end = 0.0
        for entry in rebuilt:
            if id(entry) in valid_ids:
                prev_end = entry["end"]
            else:
                self.assertEqual(entry["start"], prev_end, entry["text"])
                self.assertEqual(entry["end"], prev_end, entry["text"])

    def test_chinese_mixed_in_space_language_maps_each_fa_token(self):
        text = "你好Kun's，世界don't know black-haired"
        fa_words = make_fa_words(8, step=0.25)
        rebuilt = self.rebuild(text, fa_words, lang="en-US")

        valid = [w for w in rebuilt if w["end"] > w["start"]]
        self.assertEqual(
            [w["text"] for w in valid],
            ["你", "好", "Kun's", "世", "界", "don't", "know", "black-haired"],
        )
        self.assertEqual(
            [(w["start"], w["end"]) for w in valid],
            [(w.start_time, w.end_time) for w in fa_words],
        )

        # 逗号紧跟在 Kun's 后面，继承的是 Kun's 的 end，不能越到「世」的 start。
        comma = next(w for w in rebuilt if w["text"] == "，")
        kun = next(w for w in valid if w["text"] == "Kun's")
        self.assertEqual(comma["start"], kun["end"])
        self.assertEqual(comma["end"], kun["end"])

    def test_fa_word_shortage_still_degrades_to_zero_duration(self):
        # 保留原有降级行为：FA 真丢词时剩余有效 token 继承 prev_end，由下游校验判定。
        text = "one two"
        rebuilt = self.rebuild(text, [fa_word(0.0, 1.0)])

        self.assertEqual(
            [(w["text"], w["start"], w["end"]) for w in rebuilt],
            [
                ("one", 0.0, 1.0),
                (" ", 1.0, 1.0),
                ("two", 1.0, 1.0),
            ],
        )

    def test_character_token_language_behavior_is_preserved(self):
        text = "甲，乙"
        fa_words = [fa_word(0.0, 1.0), fa_word(1.0, 2.0)]

        rebuilt = self.rebuild(text, fa_words, lang="zh")

        self.assertEqual(
            [(w["text"], w["start"], w["end"]) for w in rebuilt],
            [
                ("甲", 0.0, 1.0),
                ("，", 1.0, 1.0),
                ("乙", 1.0, 2.0),
            ],
        )

    def test_language_variants_map_contractions_and_hyphens(self):
        for text, expected_valid, lang in (
            ("l'homme est là", ["l'homme", "est", "là"], "fr-FR"),
            ("Schule—Straße", ["Schule—Straße"], "de-DE"),
            ("кто-то здесь", ["кто-то", "здесь"], "ru-RU"),
        ):
            with self.subTest(lang=lang, text=text):
                fa_words = make_fa_words(len(expected_valid), step=1.0)
                rebuilt = self.rebuild(text, fa_words, lang=lang)
                valid = [w for w in rebuilt if w["end"] > w["start"]]
                self.assertEqual([w["text"] for w in valid], expected_valid)


class PipelineDelegationTests(unittest.TestCase):
    """pipeline 依赖重，不能直接 import；检查方法确实委托到已测的纯函数。"""

    def test_pipeline_rebuild_delegates_to_fa_word_rebuild(self):
        project_root = Path(__file__).resolve().parent.parent
        source = (project_root / "pipeline.py").read_text(encoding="utf-8")

        self.assertIn(
            "from fa_word_rebuild import rebuild_words_from_ground_truth",
            source,
        )
        start = source.index("def _rebuild_words_from_ground_truth(")
        body = source[start:source.index("\n    def ", start + 1)]
        self.assertIn(
            "return rebuild_words_from_ground_truth(ground_truth, fa_words, lang)",
            body,
        )
        # 回归守门：旧的 `\w+|[^\w]` 按序号硬套实现不得被加回。
        self.assertNotIn(r"re.findall(r'\w+|[^\w]'", body)


if __name__ == "__main__":
    unittest.main()
