"""回归：pipeline 的语言判据调用不能被同名局部变量遮蔽。

重构时曾出现 `uses_character_tokens = uses_character_tokens(...)`，局部变量遮蔽
同名导入函数，调用即抛 UnboundLocalError。这些用例在无模型加载的轻量夹具上
实际执行七处受影响路径，并用 AST 守卫防止同类写法回流。
"""

import ast
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import alignment_metrics
import language_maps
import pipeline as pipeline_module
from audio_loader import DecodedAudio


class _Result:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def _fa_word(text, start, end):
    return SimpleNamespace(text=text, start_time=start, end_time=end)


def _fa_words_for_text(text, language):
    tokens = list(text) if language_maps.uses_character_tokens(language) else text.split()
    words = []
    cursor = 0.0
    for index, token in enumerate(tokens):
        duration = 0.1 if index % 2 == 0 else 0.25
        words.append(_fa_word(token, cursor, cursor + duration))
        cursor += duration
    return words


def _make_audio_loader(calls, wav):
    def load(path, req_id="Unknown", **_kwargs):
        calls.append((path, req_id))
        return DecodedAudio(wav=wav, sample_rate=16000, duration_sec=len(wav) / 16000)
    return load


class _PipelineHarness(pipeline_module.LongAudioAlignPipeline):
    """不加载真实模型/音频的流水线子类，只注入被调用到的依赖。"""

    def __init__(
        self,
        *,
        language="zh",
        wav=None,
        speech_timestamps=None,
        asr_submit=None,
        fa_align=None,
        audio_loader=None,
        hardmatch_result=None,
    ):
        self.config = {
            "language": language,
            "chunk_max_sec": 60,
            "min_tail_sec": 30,
            "vad_padding_sec": 0.0,
        }
        self.vad_lock = threading.Lock()
        self.fa_lock = threading.Lock()
        self._epitran_cache = {}
        self._cache_lock = threading.Lock()
        self.vad_model = object()
        self._speech_timestamps = (
            list(speech_timestamps)
            if speech_timestamps is not None
            else [{"start": 0.0, "end": 1.0}]
        )
        self._audio_loader = audio_loader or (lambda *args, **kwargs: None)
        self._hardmatch_result = hardmatch_result
        self.fa_model = SimpleNamespace(
            align=fa_align or (lambda **kwargs: [[] for _ in kwargs.get("text", [])])
        )
        self.asr_scheduler = SimpleNamespace(
            submit=asr_submit or (lambda **kwargs: [])
        )

    def _get_epitran(self, lang):
        return None

    def get_speech_timestamps(self, *args, **kwargs):
        return list(self._speech_timestamps)

    def _group_vad_by_asr_hardmatch(self, *args, **kwargs):
        if self._hardmatch_result is not None:
            return self._hardmatch_result
        return super()._group_vad_by_asr_hardmatch(*args, **kwargs)


@pytest.fixture(autouse=True)
def _silence_logs(monkeypatch):
    for module in (pipeline_module, alignment_metrics):
        for name in ("log", "log_info", "log_warn", "log_error", "log_block"):
            if hasattr(module, name):
                monkeypatch.setattr(module, name, lambda *args, **kwargs: None)


def test_pipeline_has_no_self_shadowing_call_assignment():
    source = Path(pipeline_module.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    offenders = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        value = node.value
        if not (isinstance(value, ast.Call) and isinstance(value.func, ast.Name)):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id == value.func.id:
                offenders.append((node.lineno, target.id))
    assert offenders == []


def test_build_index_map_executes_for_character_and_word_languages():
    harness = _PipelineHarness()
    _, zh_norm, _, zh_map = harness._build_index_map("你好，世界", "zh")
    assert zh_norm == "你好世界"
    assert zh_map == [0, 1, 3, 4]

    _, en_norm, _, en_map = harness._build_index_map("Hello, world", "en-US")
    assert en_norm == "hello world"
    assert en_map == [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11]


def test_hard_match_asr_to_ref_executes_for_both_token_modes():
    harness = _PipelineHarness()
    assert harness._hard_match_asr_to_ref(
        "世界", True, "你好世界", [10, 11, 12, 13], language="zh"
    ) == (14, 1, "界")
    assert harness._hard_match_asr_to_ref(
        "world", True, "hello world", list(range(11)), language="en-US"
    ) == (11, 1, "world")


def test_combine_seg_asr_executes_for_both_token_modes():
    harness = _PipelineHarness()
    zh_results = [
        _Result(language="zh", text="你好", time_stamps=None),
        _Result(language="zh", text="世界", time_stamps=None),
    ]
    combined = harness._combine_seg_asr(zh_results, "zh")
    assert combined.text == "你好世界"

    en_results = [
        _Result(language="en-US", text="hello", time_stamps=None),
        _Result(language="en-US", text="world", time_stamps=None),
    ]
    combined = harness._combine_seg_asr(en_results, "en-US")
    assert combined.text == "hello world"
    assert harness._combine_seg_asr([], "zh") is None


@pytest.mark.parametrize(
    ("language", "reference_text", "asr_text"),
    [("zh", "你好", "你好"), ("en-US", "hello", "hello")],
)
def test_group_vad_by_asr_hardmatch_runs_without_shadowing(
    language, reference_text, asr_text
):
    def asr_submit(*, audios, language, req_id="Unknown", **kwargs):
        return [_Result(language=language, text=asr_text, time_stamps=None) for _ in audios]

    harness = _PipelineHarness(
        language=language,
        wav=torch.zeros(16000, dtype=torch.float32),
        asr_submit=asr_submit,
    )
    chunks, results, boundaries, fallback = harness._group_vad_by_asr_hardmatch(
        [{"start": 0.0, "end": 1.0}],
        1.0,
        torch.zeros(16000, dtype=torch.float32),
        16000,
        reference_text,
        reference_text.lower(),
        list(range(len(reference_text))),
        language,
        req_id="req-group",
    )
    assert len(chunks) == 1
    assert len(results) == 1
    assert results[0].text == asr_text
    assert len(boundaries) == 1
    assert fallback is False


@pytest.mark.parametrize(
    ("language", "expected_anchor"),
    [("zh", 4), ("en-US", 12)],
)
def test_fa_search_bounds_executes_without_shadowing(language, expected_anchor):
    def fa_align(**kwargs):
        raise RuntimeError("fake FA unavailable")

    harness = _PipelineHarness(language=language, fa_align=fa_align)
    diag = []
    result = harness._fa_search_bounds(
        True,
        (None, 16000),
        "你好世界",
        language,
        1.0,
        req_id="req-bounds",
        diag_out=diag,
        asr_char_count=4,
    )
    assert result == (None, None, None, -1.0)
    assert any(f"dur_anchor={expected_anchor}" in line for line in diag)


@pytest.mark.parametrize(
    ("language", "reference_text"),
    [("zh", "你好世界"), ("en-US", "hello world")],
)
def test_process_audio_runs_asr_and_fa_path_without_shadowing(language, reference_text):
    audio_calls = []
    wav = torch.zeros(16000, dtype=torch.float32)

    def fa_align(*, audio, text, language):
        return [_fa_words_for_text(single_text, language) for single_text in text]

    harness = _PipelineHarness(
        language=language,
        wav=wav,
        audio_loader=_make_audio_loader(audio_calls, wav),
        fa_align=fa_align,
        hardmatch_result=(
            [{"start": 0.0, "end": 1.0}],
            [_Result(language=language, text=reference_text, time_stamps=None)],
            [(0, len(reference_text))],
            False,
        ),
    )
    result = harness.process_audio(
        "dummy.wav", reference_text, language_code=language, req_id="req-align"
    )
    assert audio_calls == [("dummy.wav", "req-align")]
    assert result["text"] == reference_text
    assert "".join(word["word"] for word in result["words"]) == reference_text


def test_process_audio_asr_only_uses_injected_audio_loader():
    audio_calls = []
    wav = torch.zeros(16000, dtype=torch.float32)

    def asr_submit(*, audios, language, req_id="Unknown", **kwargs):
        return [_Result(language=language, text="你好") for _ in audios]

    harness = _PipelineHarness(
        language="zh",
        wav=wav,
        audio_loader=_make_audio_loader(audio_calls, wav),
        asr_submit=asr_submit,
    )
    result = harness.process_audio_asr_only("dummy.wav", req_id="req-asr")
    assert audio_calls == [("dummy.wav", "req-asr")]
    assert result["text"] == "你好"
