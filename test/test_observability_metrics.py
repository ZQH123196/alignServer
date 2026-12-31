"""只读 /metrics 端点、Prometheus 文本格式与无 GPU 安全降级。"""

from __future__ import annotations

import contextlib
import re
import threading
import time
import warnings
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import alignment_metrics
import cloud_hotword
import observability_metrics
import request_codec
import runtime_observability
from app_factory import create_app
from env_config import AudioUrlPolicy, ServerEnv
from fa_timestamp_validation import FaTimestampError
from fa_word_rebuild import rebuild_words_from_ground_truth


def _env() -> ServerEnv:
    return ServerEnv(
        device="cpu",
        host="127.0.0.1",
        port=6008,
        asr_model_path="unused",
        fa_model_path="unused",
        dashscope_apikey="test-key",
        logging_file="/tmp/align-server-test.log",
        audio_url_policy=AudioUrlPolicy(
            allowed_origins=(),
            timeout_seconds=5,
            max_bytes=1024 * 1024,
            total_timeout_seconds=30,
            allow_private_ips=False,
        ),
    )


class FakePipeline:
    def __init__(self, error: Exception | None = None):
        self.error = error
        self.asr_model = object()
        self.fa_model = object()
        self.fa_lock = threading.Lock()

    def process_audio_fa_only(self, audio_path, reference_text=None, **kwargs):
        if self.error is not None:
            raise self.error
        return {"text": reference_text or "ok", "words": []}

    def process_audio_asr_only(self, audio_path, **kwargs):
        if self.error is not None:
            raise self.error
        return {"text": "ok", "segments": []}

    def process_audio(self, **kwargs):
        if self.error is not None:
            raise self.error
        return {"text": "ok", "words": []}


@contextlib.contextmanager
def _client(monkeypatch, pipeline, *, registry=None, capacity=2):
    warnings.filterwarnings("ignore")
    registry = registry or runtime_observability.TaskProgressRegistry()
    app = create_app(_env(), registry=registry, lifespan_enabled=False)
    runtime = app.state.runtime
    runtime.install_pipelines(pipeline, capacity=capacity)
    client = TestClient(app)
    client.__enter__()
    try:
        yield client, runtime
    finally:
        client.__exit__(None, None, None)


def _settle(client, task_id, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        record = client.get(f"/v1/audio/async/status/{task_id}").json()
        if record["status"] in ("success", "failed"):
            return record
        time.sleep(0.01)
    raise AssertionError(f"task {task_id} did not settle")


def _parse_labels(text: str) -> dict[str, str]:
    labels = {}
    for key, value in re.findall(r'(\w+)="((?:\\.|[^"])*)"', text or ""):
        labels[key] = value.replace('\\"', '"').replace("\\n", "\n").replace("\\\\", "\\")
    return labels


def _parse_prometheus(body: str) -> dict[tuple[str, tuple], float]:
    samples: dict[tuple[str, tuple], float] = {}
    types: dict[str, str] = {}
    help_names: set[str] = set()
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("# HELP "):
            help_names.add(line.split()[2])
            continue
        if line.startswith("# TYPE "):
            parts = line.split()
            types[parts[2]] = parts[3]
            continue
        if line.startswith("#"):
            continue
        match = re.match(r'^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})? ([^\s]+)$', line)
        assert match, f"非法 Prometheus 行: {line!r}"
        name, labels_text, value_text = match.groups()
        value = float(value_text)
        labels = _parse_labels(labels_text or "")
        key = (name, tuple(sorted(labels.items())))
        assert key not in samples, f"重复指标样本: {name} {labels}"
        samples[key] = value
    for name in types:
        assert name in help_names, f"缺少 {name} 的 HELP"
    return samples


def _find(samples: dict, name: str, **wanted: str) -> list[tuple[dict, float]]:
    found = []
    for (metric, labels_tuple), value in samples.items():
        if metric != name:
            continue
        labels = dict(labels_tuple)
        if all(labels.get(key) == str(val) for key, val in wanted.items()):
            found.append((labels, value))
    return found


def _one(samples: dict, name: str, **wanted: str) -> float:
    matches = _find(samples, name, **wanted)
    assert len(matches) == 1, f"{name} {wanted} 命中 {len(matches)} 条"
    return matches[0][1]


@pytest.fixture(autouse=True)
def _reset_fallback_counts():
    alignment_metrics.reset_fallback_counts()
    yield
    alignment_metrics.reset_fallback_counts()


def test_metrics_endpoint_exposes_prometheus_text_and_key_series(monkeypatch):
    monkeypatch.setattr(
        observability_metrics,
        "GPU_SAMPLER",
        SimpleNamespace(sample=lambda: (0.0, 0.0, 0.0)),
    )
    registry = runtime_observability.TaskProgressRegistry()
    alignment_metrics.record_fallback("chunk_no_anchor")

    with _client(monkeypatch, FakePipeline(), registry=registry) as (client, _runtime):
        ok = client.post(
            "/v1/audio/async/speech?task_id=t-ok",
            files={"file": ("chapter.wav", b"RIFF0000WAVEfmt ", "audio/wav")},
            data={
                "model": request_codec.VALID_FA_ONLY_MODELS[0],
                "prompt": "你好。",
                "response_format": "verbose_json",
            },
        )
        assert ok.status_code == 200
        assert _settle(client, "t-ok")["status"] == "success"

        failed = client.get("/metrics")
        assert failed.status_code == 200
        assert failed.headers["content-type"].startswith("text/plain")
        assert "version=0.0.4" in failed.headers["content-type"]

        # 直挂一个等待与一个运行中任务，校验当前队列指标。
        registry.register("req-wait", "w.wav", "ForcedAligner")
        registry.register("req-run", "r.wav", "ForcedAligner")
        registry.mark_running("req-run")

        response = client.get("/metrics")
        assert response.status_code == 200
        samples = _parse_prometheus(response.text)

        assert _one(samples, "process_resident_memory_bytes") > 0
        assert _one(samples, "process_uptime_seconds") >= 0
        assert _one(samples, "align_tasks_waiting") == 1
        assert _one(samples, "align_tasks_running") == 1
        assert _one(samples, "service_queue_depth", queue="gpu") == 1
        assert _one(samples, "service_inflight_requests", op="fa_only") == 1
        assert _one(samples, "service_requests_total", op="fa_only", status="success") >= 1
        assert _one(samples, "align_tasks_total", status="done") >= 1
        assert _one(samples, "align_tasks_total", status="failed") == 0
        assert _one(samples, "align_fallback_total", reason="chunk_no_anchor") == 1
        assert _one(samples, "align_fallback_total", reason="word_fa_exhausted") == 0
        assert _one(samples, "align_gpu_utilization_ratio") == 0
        assert _one(samples, "align_gpu_memory_used_bytes") == 0

        quantile = _find(
            samples,
            "align_task_duration_seconds",
            phase="queue",
            quantile="0.9",
        )
        assert len(quantile) == 1
        assert _one(samples, "align_task_duration_seconds_count", phase="queue") == 1
        assert _one(samples, "align_task_duration_seconds_sum", phase="queue") >= 0
        assert _one(samples, "align_task_duration_seconds_count", phase="compute") == 1
        assert all(
            labels.get("project") == "alignServer"
            and labels.get("service") == "alignServer"
            and labels.get("instance")
            for (_, labels_tuple) in samples
            for labels in [dict(labels_tuple)]
        )


def test_failed_task_increments_failure_counters(monkeypatch):
    monkeypatch.setattr(
        observability_metrics,
        "GPU_SAMPLER",
        SimpleNamespace(sample=lambda: (0.0, 0.0, 0.0)),
    )
    registry = runtime_observability.TaskProgressRegistry()
    with _client(monkeypatch, FakePipeline(error=FaTimestampError("bad")), registry=registry) as (
        client,
        _runtime,
    ):
        client.post(
            "/v1/audio/async/speech?task_id=t-fail",
            files={"file": ("chapter.wav", b"RIFF0000WAVEfmt ", "audio/wav")},
            data={
                "model": request_codec.VALID_FA_ONLY_MODELS[0],
                "prompt": "你好。",
                "response_format": "verbose_json",
            },
        )
        assert _settle(client, "t-fail")["status"] == "failed"
        samples = _parse_prometheus(client.get("/metrics").text)

    assert _one(samples, "service_requests_total", op="fa_only", status="failed") == 1
    assert _one(samples, "align_tasks_total", status="failed") == 1
    assert _one(samples, "align_task_duration_seconds_count", phase="compute") == 1


def test_metrics_collection_errors_degrade_without_500(monkeypatch):
    monkeypatch.setattr(
        observability_metrics,
        "GPU_SAMPLER",
        SimpleNamespace(sample=lambda: (0.0, 0.0, 0.0)),
    )
    registry = runtime_observability.TaskProgressRegistry()

    with _client(monkeypatch, FakePipeline(), registry=registry) as (client, _runtime):
        original = registry.metrics_snapshot
        registry.metrics_snapshot = lambda: (_ for _ in ()).throw(RuntimeError("boom"))
        try:
            response = client.get("/metrics")
        finally:
            registry.metrics_snapshot = original
        assert response.status_code == 200
        samples = _parse_prometheus(response.text)
        assert _one(samples, "align_tasks_total", status="done") == 0

        monkeypatch.setattr(
            observability_metrics,
            "collect_prometheus",
            lambda **kwargs: (_ for _ in ()).throw(RuntimeError("collect failed")),
        )
        degraded = client.get("/metrics")
        assert degraded.status_code == 200
        degraded_samples = _parse_prometheus(degraded.text)
        assert _one(degraded_samples, "align_metrics_collection_ok") == 0


def test_gpu_sampler_degrades_safely_without_nvml_or_gpu():
    def missing_loader():
        raise ImportError("pynvml not installed")

    assert observability_metrics.GpuSampler(loader=missing_loader).sample() == (0.0, 0.0, 0.0)

    def broken_init_loader():
        return SimpleNamespace(nvmlInit=lambda: (_ for _ in ()).throw(RuntimeError("no device")))

    assert observability_metrics.GpuSampler(loader=broken_init_loader).sample() == (0.0, 0.0, 0.0)


def test_gpu_sampler_reads_utilization_and_memory_into_ratio_and_bytes():
    handle = object()
    fake_nvml = SimpleNamespace(
        nvmlInit=lambda: None,
        nvmlDeviceGetCount=lambda: 1,
        nvmlDeviceGetHandleByIndex=lambda index: handle,
        nvmlDeviceGetUtilizationRates=lambda h: SimpleNamespace(gpu=37),
        nvmlDeviceGetMemoryInfo=lambda h: SimpleNamespace(used=123456),
    )
    sampler = observability_metrics.GpuSampler(loader=lambda: fake_nvml)
    assert sampler.sample() == pytest.approx((0.37, 123456.0, 1.0))

    text = observability_metrics.render_prometheus(
        task_snapshot=observability_metrics.empty_task_snapshot(),
        fallback_counts={"word_fa_exhausted": 0},
        gpu_sample=sampler.sample(),
        labels={"project": "alignServer", "service": "alignServer", "instance": "test"},
    )
    samples = _parse_prometheus(text)
    assert _one(samples, "align_gpu_utilization_ratio") == pytest.approx(0.37)
    assert _one(samples, "align_gpu_memory_used_bytes") == 123456
    assert _one(samples, "align_gpu_available") == 1


def test_real_fallback_paths_increment_alignment_metrics_counter():
    alignment_metrics.reset_fallback_counts()
    fa_words = [SimpleNamespace(text="你", start_time=0.0, end_time=0.5)]
    rebuilt = rebuild_words_from_ground_truth("你好世界", fa_words, "zh")
    assert len(rebuilt) == 4
    assert alignment_metrics.fallback_counts()["word_fa_exhausted"] >= 1
    # 词流未被 FA 覆盖时也计入词级回退。
    pipeline = cloud_hotword.CloudHotwordAlignPipeline(None, threading.Lock(), {"language": "zh"})
    pipeline._rebuild_words("你好", [], "zh", 1.0)
    assert alignment_metrics.fallback_counts()["word_uncovered"] >= 1


def test_registry_reset_clears_metric_counters():
    registry = runtime_observability.TaskProgressRegistry()
    registry.register("r1", "a.wav", "ForcedAligner")
    registry.mark_running("r1")
    registry.mark_done("r1")
    registry.unregister("r1")
    assert registry.metrics_snapshot()["terminal_total"]["done"] == 1
    registry.reset()
    snapshot = registry.metrics_snapshot()
    assert snapshot["terminal_total"] == {"done": 0, "failed": 0}
    assert snapshot["duration"]["queue"]["count"] == 0
