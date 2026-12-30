"""回归：pipeline 保留的纯 ASR 路径与结构守卫（无旧 IPA 对齐路径）。"""

import ast
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import pipeline as pipeline_module
from audio_loader import DecodedAudio


class _Result:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def _make_audio_loader(calls, wav):
    def load(path, req_id="Unknown", **_kwargs):
        calls.append((path, req_id))
        return DecodedAudio(wav=wav, sample_rate=16000, duration_sec=len(wav) / 16000)
    return load


class _PipelineHarness(pipeline_module.LongAudioAlignPipeline):
    """不加载真实模型/音频的流水线子类，只注入纯 ASR 路径用到的依赖。"""

    def __init__(self, *, language="zh", wav=None, speech_timestamps=None, asr_submit=None, audio_loader=None):
        self.config = {
            "language": language,
            "chunk_max_sec": 60,
            "min_tail_sec": 30,
            "vad_padding_sec": 0.0,
        }
        self.vad_lock = threading.Lock()
        self.vad_model = object()
        self._speech_timestamps = (
            list(speech_timestamps)
            if speech_timestamps is not None
            else [{"start": 0.0, "end": 1.0}]
        )
        self._audio_loader = audio_loader or (lambda *args, **kwargs: None)
        self.asr_scheduler = SimpleNamespace(
            submit=asr_submit or (lambda **kwargs: [])
        )

    def get_speech_timestamps(self, *args, **kwargs):
        return list(self._speech_timestamps)


@pytest.fixture(autouse=True)
def _silence_logs(monkeypatch):
    for name in ("log", "log_info", "log_warn", "log_error", "log_block"):
        if hasattr(pipeline_module, name):
            monkeypatch.setattr(pipeline_module, name, lambda *args, **kwargs: None)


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


def test_legacy_ipa_methods_are_removed():
    for name in (
        "process_audio",
        "_get_epitran",
        "_build_index_map",
        "_hard_match_asr_to_ref",
        "_group_vad_by_asr_hardmatch",
        "_fa_search_bounds",
        "_rebuild_words_from_ground_truth",
    ):
        assert not hasattr(pipeline_module.LongAudioAlignPipeline, name), name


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
