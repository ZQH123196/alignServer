"""纯 FA 路径（`process_audio_fa_only`）的原样透传契约。

`process_audio_fa_only` 不做文本清洗：只校验输入非纯空，把 `reference_text`
（含 `\n`、连续空格、中英混排）逐字原样交给 FA 与 `rebuild_words_from_ground_truth`，
返回的 `text` 与 `words` 顺序拼接必须严格等于输入，时间戳保持单调有效。
"""

import importlib
import sys
import threading
import types
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from fa_word_rebuild import rebuild_words_from_ground_truth, tokenize_space_lang

# pipeline 顶层 `from main import ...`。在夹具里临时换成只含日志/任务登记函数的桩，
# 再导入一份独立的 pipeline，结束后恢复 sys.modules，避免依赖收集顺序或污染其它测试。
_MAIN_FUNCTIONS = (
    "log",
    "log_info",
    "log_warn",
    "log_error",
    "log_block",
    "register",
    "mark_running",
    "mark_done",
    "mark_failed",
    "unregister",
    "reset_for_retry",
    "note_audio_file",
)
_MISSING = object()


def _make_main_stub():
    stub = types.ModuleType("main")
    for name in _MAIN_FUNCTIONS:
        setattr(stub, name, lambda *args, **kwargs: None)
    stub.get_task_info = lambda: {}
    return stub


@pytest.fixture(scope="module")
def pipeline():
    saved_main = sys.modules.get("main", _MISSING)
    saved_pipeline = sys.modules.get("pipeline", _MISSING)
    sys.modules["main"] = _make_main_stub()
    sys.modules.pop("pipeline", None)
    try:
        module = importlib.import_module("pipeline")
        yield module
    finally:
        if saved_pipeline is _MISSING:
            sys.modules.pop("pipeline", None)
        else:
            sys.modules["pipeline"] = saved_pipeline
        if saved_main is _MISSING:
            sys.modules.pop("main", None)
        else:
            sys.modules["main"] = saved_main


class _RecordingFaModel:
    """按 FA 的有效词切分产出单调时间戳，并记录实际收到的文本。"""

    def __init__(self):
        self.calls = []

    def align(self, audio, text, language):
        self.calls.append({"text": list(text), "language": language})
        tokens = tokenize_space_lang(text[0])
        words = []
        for index, token in enumerate(tokens):
            start = round(index * 0.2, 3)
            end = round(start + 0.15, 3)
            words.append(SimpleNamespace(text=token, start_time=start, end_time=end))
        return [words]


def _make_pipeline(pipeline, language_code):
    instance = object.__new__(pipeline.LongAudioAlignPipeline)
    instance.config = {"language": language_code}
    instance.fa_lock = threading.Lock()
    instance.fa_model = _RecordingFaModel()
    return instance


def _run_fa_only(pipeline, reference_text, language_code):
    instance = _make_pipeline(pipeline, language_code)
    token_count = len(tokenize_space_lang(reference_text))
    total_seconds = max(token_count * 0.2, 0.2)
    samples = np.zeros(int(round(total_seconds * 16000)), dtype=np.float32)
    with patch.object(pipeline.sf, "read", return_value=(samples, 16000)):
        result = instance.process_audio_fa_only(
            "dummy.wav",
            reference_text,
            language_code=language_code,
        )
    return result, instance.fa_model


def _assert_verbatim_passthrough(result, fa_model, reference_text):
    # FA 收到的就是原始文本，未经过任何压空白/去首尾空白
    assert fa_model.calls[0]["text"] == [reference_text]

    # text 与 words 拼接严格等于输入（保留 \n 与全部原空白）
    assert result["text"] == reference_text
    assert "".join(word["word"] for word in result["words"]) == reference_text

    # 时间戳单调非降且 start <= end
    previous_start = previous_end = -1.0
    for word in result["words"]:
        assert word["start"] <= word["end"], word
        assert word["start"] >= previous_start, word
        assert word["end"] >= previous_end, word
        previous_start, previous_end = word["start"], word["end"]


def test_newlines_repeated_spaces_and_mixed_text_are_preserved_under_space_language(pipeline):
    reference_text = "第一段 Hello   world\n\nSecond 段  with   spaces.\n结尾  OK  "

    result, fa_model = _run_fa_only(pipeline, reference_text, "en-US")

    _assert_verbatim_passthrough(result, fa_model, reference_text)
    assert "\n\n" in result["text"]
    assert "   " in result["text"]


def test_chinese_mixed_english_pass_through_verbatim_under_chinese_language(pipeline):
    reference_text = "他说 OK  then 走吧\n\n第二行　保留全角空格\n"

    result, fa_model = _run_fa_only(pipeline, reference_text, "zh")

    _assert_verbatim_passthrough(result, fa_model, reference_text)

    expected_tokens = tokenize_space_lang(reference_text)
    valid = [word for word in result["words"] if word["end"] > word["start"]]
    assert [word["word"] for word in valid] == expected_tokens
    assert len(valid) == len(expected_tokens)


def test_leading_and_trailing_whitespace_is_kept_with_valid_timestamps(pipeline):
    reference_text = "\n\t  你好  世界 \n"

    result, fa_model = _run_fa_only(pipeline, reference_text, "zh")

    _assert_verbatim_passthrough(result, fa_model, reference_text)
    leading = result["words"][:4]
    assert "".join(word["word"] for word in leading) == "\n\t  "
    assert all(word["start"] == 0.0 and word["end"] == 0.0 for word in leading)


@pytest.mark.parametrize("reference_text", ["", "   ", "\n\t \r\n"])
def test_blank_reference_is_rejected_before_calling_fa(pipeline, reference_text):
    instance = _make_pipeline(pipeline, "zh")

    with pytest.raises(ValueError):
        instance.process_audio_fa_only("dummy.wav", reference_text, language_code="zh")

    assert instance.fa_model.calls == []


def test_rebuild_words_keeps_every_character_and_monotonic_times_for_newlines_and_spaces():
    text = "line one\n\n  line  two\t中文 OK\n"
    tokens = tokenize_space_lang(text)
    fa_words = [
        SimpleNamespace(text=token, start_time=index * 0.25, end_time=index * 0.25 + 0.2)
        for index, token in enumerate(tokens)
    ]

    rebuilt = rebuild_words_from_ground_truth(text, fa_words, lang="en-US")

    assert "".join(word["text"] for word in rebuilt) == text
    previous_end = 0.0
    for word in rebuilt:
        assert word["start"] >= previous_end - 1e-9
        assert word["end"] >= word["start"]
        previous_end = max(previous_end, word["end"])
