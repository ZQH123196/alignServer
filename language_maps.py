"""语言名解析：把上游传来的语言标识映射到分词与书写系统判据。

为什么单独一个模块：这些判据是纯数据/纯函数，pipeline 却是重依赖（torch、ASR、VAD）。
放在 pipeline 里，任何想断言判据的测试都得先加载 GPU 栈。抽出来后，
`test/test_language_maps.py` 只 import 本模块。

上游实际传的是**引擎语言名**，不是 RFC 5646 码：trans_app 先按模型卡
`languageMap` 把 `yue-Hant-HK` 换成 `Cantonese` 再发请求。判据前缀必须同时覆盖
引擎语言名与标准代码，否则逐字/按词切分口径漂移。
"""

import unicodedata

# 逐字对齐的语言前缀：中文族、粤语、日文、韩文。
# 这些语言的「词」不是空格分隔的，按字符切才与 FA 输出对得上。
CHARACTER_TOKEN_LANGUAGE_PREFIXES = (
    "zh", "cmn", "chinese",
    "yue", "cantonese",
    "ja", "jpn", "japanese",
    "ko", "kor", "korean",
)

# 汉字语言前缀（含粤语）：fa_word_rebuild 据此区分汉字与日韩逐字重建策略。
CHINESE_LANGUAGE_PREFIXES = ("zh", "cmn", "chinese", "yue", "cantonese")


def _normalized_key(lang):
    """语言标识归一化：空值当中文，去空格、转小写、下划线换连字符。"""
    return (lang or "zh").lower().strip().replace("_", "-")


def _starts_with_any(lang, prefixes):
    key = _normalized_key(lang)
    return key.startswith(prefixes)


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
