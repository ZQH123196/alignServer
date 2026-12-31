"""对齐结果评估与文本归一化的纯计算辅助。

pipeline 与纯 FA 运行器共用同一份归一化、FA 健康度评分、字幕时间戳校验与
差异报告实现，避免抽取运行器时复制逻辑产生分叉。
"""

from __future__ import annotations

import re
import threading

import Levenshtein

from fa_timestamp_validation import FaTimestampError, validate_absolute_timestamps, validate_fa_timestamps_in_chunk
from language_maps import is_syllabic_language, is_text_character, uses_character_tokens
from runtime_observability import log_error, log_info, log_warn

FALLBACK_REASON_WORD_FA_EXHAUSTED = "word_fa_exhausted"
FALLBACK_REASON_WORD_UNCOVERED = "word_uncovered"
FALLBACK_REASON_CHUNK_NO_ANCHOR = "chunk_no_anchor"
FALLBACK_REASON_CHUNK_SINGLE_ANCHOR = "chunk_single_anchor"
FALLBACK_REASON_CHUNK_REPAIR = "chunk_repair"

_KNOWN_FALLBACK_REASONS = (
    FALLBACK_REASON_WORD_FA_EXHAUSTED,
    FALLBACK_REASON_WORD_UNCOVERED,
    FALLBACK_REASON_CHUNK_NO_ANCHOR,
    FALLBACK_REASON_CHUNK_SINGLE_ANCHOR,
    FALLBACK_REASON_CHUNK_REPAIR,
)
_FALLBACK_LOCK = threading.Lock()
_FALLBACK_TOTALS = {reason: 0 for reason in _KNOWN_FALLBACK_REASONS}


def record_fallback(reason: str, amount: int = 1) -> None:
    """登记词级或分块回退次数，供只读 /metrics 导出。"""
    key = str(reason or "").strip()
    if not key:
        return
    try:
        increment = int(amount)
    except (TypeError, ValueError):
        return
    if increment <= 0:
        return
    with _FALLBACK_LOCK:
        _FALLBACK_TOTALS[key] = _FALLBACK_TOTALS.get(key, 0) + increment


def fallback_counts() -> dict[str, int]:
    with _FALLBACK_LOCK:
        return dict(_FALLBACK_TOTALS)


def reset_fallback_counts() -> None:
    with _FALLBACK_LOCK:
        _FALLBACK_TOTALS.clear()
        _FALLBACK_TOTALS.update({reason: 0 for reason in _KNOWN_FALLBACK_REASONS})


def normalize_text(text: str, lang: str = "zh") -> str:
    """Normalize text without assuming that every non-Chinese language is Latin."""
    lang = (lang or "zh").lower().strip()
    if uses_character_tokens(lang):
        text_clean = "".join(char for char in text if is_text_character(char))
    else:
        text_clean = text.lower()
        text_clean = "".join(
            char for char in text_clean if is_text_character(char) or char.isspace()
        )
        text_clean = re.sub(r"\s+", " ", text_clean).strip()
    return text_clean


def evaluate_fa_health(
    word_alignments,
    chunk_audio_duration=None,
    diag_out=None,
    run_lang: str = "zh",
) -> float:
    """FA 对齐健康度评估（跨语言/数字/口胡/语速通用）。

    信号：
      - squash_score    : 主信号。挤碎词占比（duration < 20ms，FA 硬塞进静音）
      - stretch_score   : 主信号。拉伸词占比（duration > stretch_ms，FA 硬拉过非语音段）
      - variance_score  : 软辅助。词时长方差过低（线性插值痕迹）

    合成：hard = min(squash_score, stretch_score)
          soft_penalty = 0.7 + 0.3 * variance（variance 极低才温和惩罚）
          return hard * soft_penalty
    """
    if not word_alignments:
        return 0.0

    is_syllabic = is_syllabic_language(run_lang)
    stretch_threshold = 0.35 if is_syllabic else 0.5

    n = len(word_alignments)
    durations = [max(0.0, w.end_time - w.start_time) for w in word_alignments]

    squashed = sum(1 for d in durations if d < 0.02)
    squash_ratio = squashed / n
    squash_score = 1.0 if squash_ratio <= 0.60 else 0.0

    stretched = sum(1 for d in durations if d > stretch_threshold)
    stretch_ratio = stretched / n
    stretch_score = 1.0 if stretch_ratio <= 0.40 else 0.0

    mean_dur = sum(durations) / n
    if mean_dur > 1e-6:
        var = sum((d - mean_dur) ** 2 for d in durations) / n
        std = var ** 0.5
        cv = std / mean_dur
        if cv < 0.2:
            variance_score = 0.5 + cv * 2.5
        else:
            variance_score = 1.0
    else:
        variance_score = 0.0

    hard = min(squash_score, stretch_score)
    soft_penalty = 0.7 + 0.3 * variance_score
    final = hard * soft_penalty

    if diag_out is not None and chunk_audio_duration and chunk_audio_duration > 0:
        last_end = word_alignments[-1].end_time
        diag_out.append(
            f"  [FA健康度] 对齐词数={n} | 音频时长={chunk_audio_duration:.2f}s | "
            f"末词结束={last_end:.2f}s | 挤碎词={squashed}个(占{squashed/n*100:.1f}%, <20ms被FA硬塞) | "
            f"拉伸词={stretched}个(占{stretched/n*100:.1f}%, >{int(stretch_threshold*1000)}ms被FA硬拉) | "
            f"挤碎分={squash_score:.3f} | 拉伸分={stretch_score:.3f} | 时长方差分={variance_score:.3f} | "
            f"综合得分={final:.3f}"
        )
    return final


def assert_fa_timestamps_in_chunk(
    word_alignments,
    chunk_start: float,
    chunk_end: float,
    req_id: str = "Unknown",
) -> None:
    """Reject invalid FA timestamps before they can be converted to absolute time."""
    try:
        overflow = validate_fa_timestamps_in_chunk(word_alignments, chunk_start, chunk_end)
    except FaTimestampError as err:
        log_error(f"❌ {err}", req_id=req_id)
        raise
    if overflow:
        log_warn(
            f"FA 时间戳小幅越界已放行 | 窗口={chunk_start:.3f}..{chunk_end:.3f}s | "
            f"越界={overflow:+.3f}s | 跨模型边界抖动，非伪对齐",
            req_id=req_id,
        )


def validate_subtitle_timestamps(
    words,
    req_id: str = "Unknown",
    origins=None,
) -> None:
    """校验字幕时间戳无时间倒流。"""
    try:
        validate_absolute_timestamps(words, origins=origins)
    except FaTimestampError as err:
        log_error(f"❌ {err}", req_id=req_id)
        raise
    log_info(
        f"✅ 字幕时间戳校验通过 | {len(words)} 个词条时间单调且满足 start <= end",
        req_id=req_id,
    )


def generate_diff_report(clean_reference: str, final_result: str, lang: str = "zh") -> dict:
    norm_ref = normalize_text(clean_reference, lang)
    norm_result = normalize_text(final_result, lang)
    opcodes = Levenshtein.opcodes(norm_ref, norm_result)
    missing_blocks = []
    extra_blocks = []
    for tag, i1, i2, j1, j2 in opcodes:
        if tag in ("delete", "replace"):
            missing_blocks.append(norm_ref[i1:i2])
        if tag in ("insert", "replace"):
            extra_blocks.append(norm_result[j1:j2])
    ratio = Levenshtein.ratio(norm_ref, norm_result)
    return {
        "accuracy_ratio": f"{ratio * 100:.2f}%",
        "ref_length": len(norm_ref),
        "result_length": len(norm_result),
        "missing_from_result": missing_blocks,
        "extra_in_result": extra_blocks,
    }
