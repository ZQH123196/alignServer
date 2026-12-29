"""audio_loader 与 asr_batch_scheduler 的独立单测（不加载完整 pipeline 模型）。"""

import threading

from asr_batch_scheduler import AsrBatchScheduler, build_sampling_params
from audio_loader import DecodedAudio, load_mono_16k
from language_maps import is_text_character


def test_load_mono_16k_downmixes_and_resamples(monkeypatch):
    import sys
    import types

    calls = {}

    class FakeWav:
        def __init__(self, data):
            self._data = data

        def float(self):
            return self

        def dim(self):
            return 2

        def mean(self, dim):
            calls["mean"] = dim
            return fake_torch.tensor("mono")

    class FakeTorch(types.ModuleType):
        float32 = "float32"

        def from_numpy(self, data):
            calls["from_numpy"] = data
            return fake_torch.tensor("raw")

        def tensor(self, value):
            return FakeWav(value) if value == "raw" else _Tensor(value)

    class _Tensor:
        def __init__(self, value):
            self.value = value

        def __len__(self):
            return 16000

    fake_torch = FakeTorch("torch")

    class FakeSf(types.ModuleType):
        def read(self, path):
            calls["read"] = path
            return [0.0] * 32000, 32000

    fake_sf = FakeSf("soundfile")

    class FakeFunctional(types.ModuleType):
        def resample(self, wav, orig, target):
            calls["resample"] = (orig, target)
            return _Tensor("resampled")

    fake_functional = FakeFunctional("torchaudio.functional")
    fake_torchaudio = types.ModuleType("torchaudio")
    fake_torchaudio.__path__ = []
    fake_torchaudio.functional = fake_functional
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "soundfile", fake_sf)
    monkeypatch.setitem(sys.modules, "torchaudio", fake_torchaudio)
    monkeypatch.setitem(sys.modules, "torchaudio.functional", fake_functional)

    decoded = load_mono_16k("a.wav")

    assert isinstance(decoded, DecodedAudio)
    assert calls["read"] == "a.wav"
    assert calls["mean"] == 1
    assert calls["resample"] == (32000, 16000)
    assert decoded.sample_rate == 16000
    assert decoded.duration_sec == 1.0


def test_asr_batch_scheduler_batches_and_propagates_errors():
    class FakeAsr:
        def __init__(self, error=None):
            self.calls = []
            self.error = error

        def transcribe(self, audio, language, sampling_params=None):
            self.calls.append((list(audio), language, sampling_params))
            if self.error is not None:
                raise self.error
            return [f"r-{item}" for item in audio]

    fake = FakeAsr()
    scheduler = AsrBatchScheduler(fake, max_batch_size=4, max_wait_ms=1)
    results = scheduler.submit(audios=["a", "b"], language="zh", req_id="r1")
    assert results == ["r-a", "r-b"]
    assert len(fake.calls) == 1
    assert fake.calls[0][0] == ["a", "b"]

    failure = RuntimeError("boom")
    failing = AsrBatchScheduler(FakeAsr(error=failure), max_batch_size=4, max_wait_ms=1)
    try:
        failing.submit(audios=["x"], language="zh", req_id="r2")
    except RuntimeError as error:
        assert str(error) == "boom"
    else:
        raise AssertionError("异常必须回传给等待的提交方")


def test_asr_batch_scheduler_respects_pending_backpressure_chunks():
    class FakeAsr:
        def __init__(self):
            self.batches = []

        def transcribe(self, audio, language, sampling_params=None):
            self.batches.append(list(audio))
            return list(audio)

    fake = FakeAsr()
    scheduler = AsrBatchScheduler(fake, max_batch_size=100, max_wait_ms=1, max_pending_chunks=2)
    result = scheduler.submit(audios=["a", "b", "c", "d", "e"], language="zh")
    assert result == ["a", "b", "c", "d", "e"]
    assert [len(batch) for batch in fake.batches] == [2, 2, 1]


def test_build_sampling_params_returns_none_when_all_missing():
    assert build_sampling_params(object()) is None


def test_is_text_character_is_the_single_predicate():
    assert is_text_character("中")
    assert is_text_character("a")
    assert is_text_character("1")
    assert not is_text_character("，")
    assert not is_text_character(" ")
    assert not is_text_character("")
