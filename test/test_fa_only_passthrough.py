"""纯 FA 路径（`process_audio_fa_only`）的原样透传契约。

`process_audio_fa_only` 不做文本清洗：只校验输入非纯空，把 `reference_text`
（含 `\n`、连续空格、中英混排）逐字原样交给 FA 与 `rebuild_words_from_ground_truth`，
返回的 `text` 与 `words` 顺序拼接必须严格等于输入，时间戳保持单调有效。

重构后直接面向独立纯 FA 运行器 `FaOnlyRunner` 测试，不再用 `object.__new__`
拼装半成品 `LongAudioAlignPipeline`；同时验证 `LongAudioAlignPipeline` 门面委托。
"""

import threading
from types import SimpleNamespace

import numpy as np
import pytest

import fa_only_runner
import pipeline as pipeline_module
from audio_loader import DecodedAudio
from fa_only_runner import FaOnlyRunner
from fa_word_rebuild import rebuild_words_from_ground_truth, tokenize_space_lang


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


def _audio_loader(samples, sample_rate=16000):
    import torch

    def load(_path, req_id="Unknown", **_kwargs):
        wav = torch.from_numpy(np.asarray(samples, dtype=np.float32))
        return DecodedAudio(wav=wav, sample_rate=sample_rate, duration_sec=len(wav) / sample_rate)

    return load


def _make_runner(language_code):
    return FaOnlyRunner(
        fa_model=_RecordingFaModel(),
        fa_lock=threading.Lock(),
        config={"language": language_code},
        audio_loader=_audio_loader(np.zeros(16000, dtype=np.float32)),
    )


def _run_fa_only(reference_text, language_code):
    runner = _make_runner(language_code)
    token_count = len(tokenize_space_lang(reference_text))
    total_seconds = max(token_count * 0.2, 0.2)
    samples = np.zeros(int(round(total_seconds * 16000)), dtype=np.float32)
    runner.audio_loader = _audio_loader(samples)
    result = runner.process_audio_fa_only(
        "dummy.wav",
        reference_text,
        language_code=language_code,
    )
    return result, runner.fa_model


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


def test_newlines_repeated_spaces_and_mixed_text_are_preserved_under_space_language():
    reference_text = "第一段 Hello   world\n\nSecond 段  with   spaces.\n结尾  OK  "

    result, fa_model = _run_fa_only(reference_text, "en-US")

    _assert_verbatim_passthrough(result, fa_model, reference_text)
    assert "\n\n" in result["text"]
    assert "   " in result["text"]


def test_chinese_mixed_english_pass_through_verbatim_under_chinese_language():
    reference_text = "他说 OK  then 走吧\n\n第二行　保留全角空格\n"

    result, fa_model = _run_fa_only(reference_text, "zh")

    _assert_verbatim_passthrough(result, fa_model, reference_text)

    expected_tokens = tokenize_space_lang(reference_text)
    valid = [word for word in result["words"] if word["end"] > word["start"]]
    assert [word["word"] for word in valid] == expected_tokens
    assert len(valid) == len(expected_tokens)


def test_leading_and_trailing_whitespace_is_kept_with_valid_timestamps():
    reference_text = "\n\t  你好  世界 \n"

    result, fa_model = _run_fa_only(reference_text, "zh")

    _assert_verbatim_passthrough(result, fa_model, reference_text)
    leading = result["words"][:4]
    assert "".join(word["word"] for word in leading) == "\n\t  "
    assert all(word["start"] == 0.0 and word["end"] == 0.0 for word in leading)


@pytest.mark.parametrize("reference_text", ["", "   ", "\n\t \r\n"])
def test_blank_reference_is_rejected_before_calling_fa(reference_text):
    runner = _make_runner("zh")

    with pytest.raises(ValueError):
        runner.process_audio_fa_only("dummy.wav", reference_text, language_code="zh")

    assert runner.fa_model.calls == []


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


def test_runner_has_no_vad_or_asr_dependency():
    """纯 FA 运行器只依赖 FA、配置与音频加载，不引用 VAD/ASR/Epitran。"""
    source = open(fa_only_runner.__file__, encoding="utf-8").read()
    for banned in ("silero_vad", "qwen_asr", "AsrBatchScheduler", "epitran", "zhconv"):
        assert banned not in source, f"FaOnlyRunner 不应依赖 {banned}"


def test_pipeline_facade_delegates_to_standalone_runner():
    """LongAudioAlignPipeline.process_audio_fa_only 委托同一份纯 FA 实现。"""
    source = open(pipeline_module.__file__, encoding="utf-8").read()
    assert "from fa_only_runner import FaOnlyRunner" in source
    start = source.index("def process_audio_fa_only(")
    body = source[start:source.index("\n    def ", start + 1)]
    assert "self.fa_only_runner.process_audio_fa_only(" in body
