"""语言名解析：把上游传来的语言标识映射到 Epitran 代码与分词口径。

为什么单独一个模块：这些表是纯数据，pipeline 却是重依赖（torch、ASR、VAD）。
放在 pipeline 里，任何想断言映射的测试都得先加载 GPU 栈。抽出来后，
`test/test_language_maps.py` 只 import 本模块。

两层解析（顺序不可颠倒）：
1. 别名层：把 "Cantonese"、"Chinese" 这类引擎语言名映射到标准代码。
2. 标准层：把 RFC 5646 码映射到 Epitran 内部代码。

上游实际传的是**引擎语言名**，不是 RFC 5646 码：trans_app 先按模型卡
`languageMap` 把 `yue-Hant-HK` 换成 `Cantonese` 再发请求。两层缺一即
`Unsupported language`，对齐直接失败。
"""

import unicodedata

# 1. 常用自然语言 / 别名 → 标准代码。
LANGUAGE_ALIAS_MAP = {
    "chinese": "zh",
    "cantonese": "yue",
    "english": "en",
    "japanese": "ja",
    "korean": "ko",
    "french": "fr",
    "german": "de",
    "russian": "ru",
}

# 2. RFC 5646 标准代码 → Epitran 内部代码。
# 粤语只映射到 yue-Hant：Epitran 认 yue-Hant，不认 yue 与 yue-Hant-HK。
RFC5646_TO_EPITRAN_CODE = {
    # 中文语系变体
    "zh": "cmn-Hans",
    "zh-cn": "cmn-Hans",
    "zh-hans": "cmn-Hans",
    "zh-sg": "cmn-Hans",
    "cmn-hans": "cmn-Hans",
    "zh-tw": "cmn-Hant",
    "zh-hk": "cmn-Hant",
    "zh-hant": "cmn-Hant",
    "cmn-hant": "cmn-Hant",

    # 粤语（繁体字形）
    "yue": "yue-Hant",
    "yue-hk": "yue-Hant",
    "yue-hant": "yue-Hant",
    "yue-hant-hk": "yue-Hant",

    # 英文语系
    "en": "eng-Latn",
    "en-us": "eng-Latn",
    "en-gb": "eng-Latn",
    "eng": "eng-Latn",
    "eng-latn": "eng-Latn",

    # 日语
    "ja": "jpn-Latn",
    "ja-jp": "jpn-Latn",
    "jpn": "jpn-Latn",

    # 韩文
    "ko": "kor-Hang",
    "ko-kr": "kor-Hang",
    "kor": "kor-Hang",

    # 法文
    "fr": "fra-Latn",
    "fr-fr": "fra-Latn",
    "fra": "fra-Latn",

    # 德文
    "de": "deu-Latn",
    "de-de": "deu-Latn",
    "deu": "deu-Latn",

    # 俄文
    "ru": "rus-Cyrl",
    "ru-ru": "rus-Cyrl",
    "rus": "rus-Cyrl",
}

# 逐字对齐的语言前缀：中文族、粤语、日文、韩文。
# 这些语言的「词」不是空格分隔的，按字符切才与 FA 输出对得上。
CHARACTER_TOKEN_LANGUAGE_PREFIXES = (
    "zh", "cmn", "chinese",
    "yue", "cantonese",
    "ja", "jpn", "japanese",
    "ko", "kor", "korean",
)

# 汉字语言前缀：相似度比较前要先归一到简体字形。
CHINESE_LANGUAGE_PREFIXES = ("zh", "cmn", "chinese", "yue", "cantonese")


def _normalized_key(lang):
    """语言标识归一化：空值当中文，去空格、转小写、下划线换连字符。"""
    return (lang or "zh").lower().strip().replace("_", "-")


def _starts_with_any(lang, prefixes):
    key = _normalized_key(lang)
    return key.startswith(prefixes)


def resolve_epitran_code(lang):
    """语言名 / RFC 5646 码 → Epitran 代码。不支持即 Fail-Fast。"""
    # 与 uses_character_tokens 同一归一化：下划线写法也认，避免两处判据不一致。
    lang_input = _normalized_key(lang).strip()
    standard_key = LANGUAGE_ALIAS_MAP.get(lang_input, lang_input)
    if standard_key not in RFC5646_TO_EPITRAN_CODE:
        raise ValueError(
            f"Unsupported language input '{lang}' (parsed as '{standard_key}').\n"
            f"Please use standard RFC 5646 codes (e.g., 'en-US', 'zh-CN') "
            f"or supported names (e.g., 'English', 'Chinese')."
        )
    return RFC5646_TO_EPITRAN_CODE[standard_key]


def uses_character_tokens(lang):
    """是否逐字符对齐（而非按空格切词）。"""
    return _starts_with_any(lang, CHARACTER_TOKEN_LANGUAGE_PREFIXES)


def is_syllabic_language(lang):
    """是否音节计时语言：与逐字符对齐同一集合，用于诊断阈值的单位换算。"""
    return uses_character_tokens(lang)


def is_chinese_language(lang):
    """是否汉字语言：相似度比较前需归一为简体字形。"""
    return _starts_with_any(lang, CHINESE_LANGUAGE_PREFIXES)


def is_text_character(ch: str) -> bool:
    """可发音文本字符单一谓词：保留 Unicode 字母/数字，剔除标点、符号与空白。

    全仓 pipeline / cloud_hotword / fa_word_rebuild 共用这一份实现，
    避免四处复制同一判定式后各自漂移。
    """
    return bool(ch) and (ch.isalnum() or unicodedata.category(ch).startswith("L"))
