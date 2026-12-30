"""语言分词/书写系统判据回归。

怕什么：上游发的是模型卡里的**引擎语言名**（`Cantonese`），不是 RFC 5646 码。
逐字对齐前缀漏了 `yue` / `cantonese`，粤语就会按英文空格切词导致时间戳全错。

纯数据与纯函数，不 import pipeline，不加载 torch / ASR / VAD。
"""

import pytest

from language_maps import (
    is_chinese_language,
    is_syllabic_language,
    is_text_character,
    uses_character_tokens,
)


@pytest.mark.parametrize("lang", ["Cantonese", "cantonese", "yue", "yue-Hant", "yue-Hant-HK", "yue_hant_hk"])
def test_cantonese_uses_character_tokens(lang: str) -> None:
    assert uses_character_tokens(lang)
    assert is_syllabic_language(lang)


@pytest.mark.parametrize("lang", ["Chinese", "zh-Hans", "zh-TW", "Japanese", "Korean"])
def test_cjk_languages_use_character_tokens(lang: str) -> None:
    assert uses_character_tokens(lang)
    assert is_syllabic_language(lang)


@pytest.mark.parametrize("lang", ["English", "eng-Latn", "German", "fr-FR"])
def test_non_syllabic_languages_do_not_use_character_tokens(lang: str) -> None:
    assert not uses_character_tokens(lang)
    assert not is_syllabic_language(lang)


def test_cantonese_counts_as_chinese() -> None:
    assert is_chinese_language("Cantonese")
    assert is_chinese_language("yue-Hant-HK")
    assert not is_chinese_language("English")


def test_is_text_character_predicate() -> None:
    assert is_text_character("中")
    assert is_text_character("a")
    assert is_text_character("1")
    assert not is_text_character("，")
    assert not is_text_character(" ")
    assert not is_text_character("")
