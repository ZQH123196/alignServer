"""语言名解析判据（2026-12-12，目标语言由 zh-TW 换成粤语）。

怕什么：上游发的是模型卡里的**引擎语言名**（`Cantonese`），不是 RFC 5646 码。
两层映射缺一层，或者逐字对齐前缀漏了 `yue` / `cantonese`，粤语对齐就在
`resolve_epitran_code` 抛 `Unsupported language`，或按英文空格切词导致时间戳全错。

纯数据与纯函数，不 import pipeline，不加载 torch / ASR / VAD。
"""

import pytest

from language_maps import (
    is_chinese_language,
    is_syllabic_language,
    resolve_epitran_code,
    uses_character_tokens,
)


@pytest.mark.parametrize("lang", ["Cantonese", "cantonese", "yue", "yue-Hant", "yue-Hant-HK", "yue_hant_hk"])
def test_cantonese_forms_resolve_to_yue_hant(lang: str) -> None:
    # Epitran 只认 yue-Hant；其余写法都必须在映射层收敛到它。
    assert resolve_epitran_code(lang) == "yue-Hant"


def test_existing_languages_keep_their_codes() -> None:
    assert resolve_epitran_code("Chinese") == "cmn-Hans"
    assert resolve_epitran_code("zh-Hans") == "cmn-Hans"
    assert resolve_epitran_code("zh-TW") == "cmn-Hant"
    assert resolve_epitran_code("English") == "eng-Latn"
    assert resolve_epitran_code("Japanese") == "jpn-Latn"


@pytest.mark.parametrize("lang", ["xx", "Tagalog", ""])
def test_unknown_language_fails_fast(lang: str) -> None:
    # 空串沿用原行为：当中文处理（`lang or "zh"`）。
    if lang == "":
        assert resolve_epitran_code(lang) == "cmn-Hans"
        return
    with pytest.raises(ValueError, match="Unsupported language"):
        resolve_epitran_code(lang)


@pytest.mark.parametrize("lang", ["Cantonese", "cantonese", "yue-Hant-HK", "Chinese", "Japanese", "Korean"])
def test_syllabic_languages_use_character_tokens(lang: str) -> None:
    assert uses_character_tokens(lang)
    assert is_syllabic_language(lang)


@pytest.mark.parametrize("lang", ["English", "eng-Latn", "German"])
def test_non_syllabic_languages_do_not_use_character_tokens(lang: str) -> None:
    assert not uses_character_tokens(lang)
    assert not is_syllabic_language(lang)


def test_cantonese_counts_as_chinese_for_similarity() -> None:
    # 相似度比较前要归一到简体字形，粤语与 zh-hant 同一处理。
    assert is_chinese_language("Cantonese")
    assert is_chinese_language("yue-Hant-HK")
    assert not is_chinese_language("English")
