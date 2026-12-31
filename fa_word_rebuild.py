"""把 FA 词时间戳映射回原文 token，切分口径与 Qwen3-ForcedAligner 一致。

为什么单独一个纯模块：`pipeline.py` 依赖 torch / qwen_asr / main 启动检查，
单测无法 import；切分与重建是纯函数，抽出来后可在无 GPU 环境直接回归。

根因（2026-12-24 《丰饶之主》en-US 128 段失败 127 段）：
Qwen3-ForcedAligner（qwen-asr 0.0.6，钉在 commit 7c6daf77）的
`Qwen3ForceAlignProcessor.tokenize_space_lang` 对空白分词语言执行：

    for seg in text.split():
        cleaned = clean_token(seg)          # 仅保留 Unicode L/N 与 ASCII `'`
        if cleaned:
            tokens.extend(split_segment_with_chinese(cleaned))  # CJK 逐字，其余连写

因此 `Kun's`、`don't`、`black-haired`、`trifles—for` 在 FA 里各自只算
**一个** 有效词。旧 `_rebuild_words_from_ground_truth` 用
`re.findall(r'\\w+|[^\\w]', ...)`，把撇号、连字符、破折号两侧硬拆成多个有效词，
再按序号 1:1 硬套 `fa_words`：每遇到一个缩写/所有格/连字符词，后续时间戳全部
前移一个词，段尾 15–35 个词把 `fa_words` 耗尽，全部落成 0 时长（触发
`long-zero-run`）。

本模块的 `split_space_lang_pieces` 镜像 `tokenize_space_lang` 的每一处细节
（`is_kept_char` 的 Unicode 类别判定、`split_segment_with_chinese` 的 CJK 码位
区间、`text.split()` 的空白切分），同时保留原文的每个字符（标点/空白/被
clean_token 剔除的符号都按原样输出），使输出 token 拼接严格等于原文。
"""

import unicodedata

from alignment_metrics import (
    FALLBACK_REASON_WORD_FA_EXHAUSTED,
    record_fallback,
)
from language_maps import is_chinese_language, is_text_character as _is_text_character, uses_character_tokens


def _is_kept_char(ch: str) -> bool:
    """镜像 Qwen3ForceAlignProcessor.is_kept_char。"""
    if ch == "'":
        return True
    category = unicodedata.category(ch)
    return category.startswith("L") or category.startswith("N")


def _is_cjk_char(ch: str) -> bool:
    """镜像 Qwen3ForceAlignProcessor.is_cjk_char 的码位区间。"""
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0x20000 <= code <= 0x2A6DF
        or 0x2A700 <= code <= 0x2B73F
        or 0x2B740 <= code <= 0x2B81F
        or 0x2B820 <= code <= 0x2CEAF
        or 0xF900 <= code <= 0xFAFF
    )


def iter_space_lang_pieces(text: str):
    """遍历原文，产出 `(原文片段, FA 词文本或 None)`。

    - `FA 词文本` 非 None：该片段对应 FA 的一个有效词（保留原文字符，包括
      词内被 FA `clean_token` 剔除的撇号变体/连字符/破折号/标点）。
    - `FA 词文本` 为 None：该字符不占 FA 词，重建时继承前一个有效词的 end。

    所有产出的原文片段按顺序拼接严格等于 `text`。
    """
    n = len(text)
    i = 0
    while i < n:
        if text[i].isspace():
            # 与 str.split() 一致：每个空白字符不属于任何 FA 词。
            yield text[i], None
            i += 1
            continue

        j = i
        while j < n and not text[j].isspace():
            j += 1

        # 一个空白分隔段：clean_token 只保留 L/N 与 ASCII 撇号。
        retained = [(k, text[k]) for k in range(i, j) if _is_kept_char(text[k])]
        if not retained:
            for k in range(i, j):
                yield text[k], None
            i = j
            continue

        cursor = i
        r = 0
        while r < len(retained):
            idx, ch = retained[r]
            if _is_cjk_char(ch):
                # CJK 字符逐字成词；前面的被剔除字符单独输出为无时间片段。
                for k in range(cursor, idx):
                    yield text[k], None
                yield text[idx], ch
                cursor = idx + 1
                r += 1
            else:
                for k in range(cursor, idx):
                    yield text[k], None
                start_idx = idx
                last_idx = idx
                fa_chars = [ch]
                r += 1
                while r < len(retained) and not _is_cjk_char(retained[r][1]):
                    last_idx = retained[r][0]
                    fa_chars.append(retained[r][1])
                    r += 1
                # 同一 FA 词内部的连字符/弯撇号/其他被剔除字符随词一起输出，
                # 否则会被误当成额外 token 或破坏原文。
                yield text[start_idx:last_idx + 1], "".join(fa_chars)
                cursor = last_idx + 1

        for k in range(cursor, j):
            yield text[k], None
        i = j


def tokenize_space_lang(text: str):
    """纯 Python 镜像 Qwen3ForceAlignProcessor.tokenize_space_lang。

    返回的列表应与 FA 实际使用的有效词列表逐项相等。测试用它做口径校验。
    """
    return [
        fa_text
        for _, fa_text in iter_space_lang_pieces(text)
        if fa_text is not None
    ]


def rebuild_words_from_ground_truth(ground_truth, fa_words, lang="zh"):
    """用原文切片重建 word 列表，时间戳取自 FA 对齐结果。

    - 中文/粤语与空白分词语言：FA 的 `encode_timestamp` 都走
      `tokenize_space_lang`（中文汉字逐字、连续拉丁字母/数字连写），故统一按
      `iter_space_lang_pieces` 切分，与 FA 实际有效词列表一一对应。
    - 日文/韩文：FA 各自使用 nagisa/soynlp 词法器，本模块保持按字符重建的
      既有行为。
    非有效 token（标点/空白/被 FA 剔除的字符）继承前一个有效 token 的 end
    （开头无前驱时 start=end=0）。FA 词提前耗尽时剩余有效 token 仍保持
    原有降级行为（继承 prev_end 的零时长），由下游校验判定。
    """
    if uses_character_tokens(lang) and not is_chinese_language(lang):
        pieces = (
            (ch, ch if _is_text_character(ch) else None)
            for ch in ground_truth
        )
    else:
        pieces = iter_space_lang_pieces(ground_truth)

    rebuilt = []
    fa_idx = 0
    prev_end = 0.0
    exhausted = 0
    for display_text, fa_text in pieces:
        if fa_text is not None and fa_idx < len(fa_words):
            word = fa_words[fa_idx]
            fa_idx += 1
            start = word.start_time
            end = word.end_time
            prev_end = end
        else:
            if fa_text is not None:
                exhausted += 1
            start = prev_end
            end = prev_end
        rebuilt.append({"text": display_text, "start": start, "end": end})
    if exhausted:
        record_fallback(FALLBACK_REASON_WORD_FA_EXHAUSTED)
    return rebuilt
