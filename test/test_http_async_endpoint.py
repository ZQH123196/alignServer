"""alignServerHTTP 端点：提交立刻返回，查询取结果。

怕的是：端点又退回「一路同步到底」，客户端占着一条连接等模型算完。
接口形状与 asyncProxyServer 一致：提交拿任务号，轮询取状态与结果。

本文件走同进程 `create_app()` 装配：不再 `import main`（生产入口含启动副作用，
且加载 torch 与模型）。lifespan 注入轻量假流水线，每个用例从独立 AppRuntime 开始。
"""

import asyncio
import contextlib
import json
import logging
import os
import threading
import time
import warnings
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import audio_url
import request_codec
from app_factory import create_app
from align_errors import AudioDefectError
from env_config import AudioUrlPolicy, ServerEnv
from fa_timestamp_validation import FaTimestampError

pytestmark = []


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
            allowed_origins=("http://audio.example:18080",),
            timeout_seconds=5,
            max_bytes=1024 * 1024,
            total_timeout_seconds=30,
            allow_private_ips=False,
        ),
    )


class FakePipeline:
    def __init__(self, delay_seconds=0.0, error=None, result=None):
        self.delay_seconds = delay_seconds
        self.error = error
        self.result = result or {
            "text": "你好",
            "segments": [{"id": 0, "start": 0.0, "end": 1.0}],
        }
        self.calls = []
        # 纯 ASR 模式会读 asr_model 拼采样参数。这里只验接线，给个占位即可。
        self.asr_model = object()
        self.fa_model = object()
        self.fa_lock = threading.Lock()

    def _finish(self, audio_path, reference_text=None, **kwargs):
        self.calls.append({"audio_path": audio_path, "reference_text": reference_text})
        time.sleep(self.delay_seconds)
        if self.error is not None:
            raise self.error
        return self.result

    def process_audio(self, **kwargs):
        return self._finish(**kwargs)

    def process_audio_fa_only(self, **kwargs):
        return self._finish(**kwargs)

    def process_audio_asr_only(self, audio_path, **kwargs):
        return self._finish(audio_path)


@contextlib.contextmanager
def _client(fake: FakePipeline, *, capacity: int = 4, audio_url_fetcher=None):
    warnings.filterwarnings("ignore")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    app = create_app(_env(), audio_url_fetcher=audio_url_fetcher)
    runtime = app.state.runtime
    runtime.install_pipelines(fake, capacity=capacity)

    @contextlib.asynccontextmanager
    async def no_model_loading(_app):
        yield

    app.router.lifespan_context = no_model_loading
    client = TestClient(app)
    client.__enter__()
    try:
        yield client, runtime
    finally:
        client.__exit__(None, None, None)


def _settle(client, task_id, timeout_seconds=10.0):
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        record = client.get(f"/v1/audio/async/status/{task_id}").json()
        if record["status"] in ("success", "failed"):
            return record
        time.sleep(0.01)
    raise AssertionError(f"任务 {task_id} 未在 {timeout_seconds}s 内到达终态")


def test_submit_returns_a_task_id_without_waiting_for_the_model():
    """提交立刻返回任务号。模型用时 3 秒，提交必须在此之前返回。"""
    payload = {"text": "你好", "segments": [{"id": 0, "start": 0.0, "end": 1.0}]}
    fake = FakePipeline(delay_seconds=3.0, result=payload)
    with _client(fake) as (client, _runtime):
        started_at = time.time()
        response = client.post(
            "/v1/audio/async/speech?task_id=t-submit",
            files={"file": ("chapter.wav", b"RIFF0000WAVEfmt ", "audio/wav")},
            data={"model": "Qwen/Qwen3-ASR-0.6B"},
        )
        elapsed = time.time() - started_at

    assert response.status_code == 200
    assert response.json()["task_id"] == "t-submit"
    assert response.json()["status"] == "pending"
    assert elapsed < 3.0, f"提交等满了模型用时 {elapsed}s，没有立刻返回"


def test_query_returns_success_with_the_full_verbose_json():
    """对齐模式的 verbose_json 字段一个不少地经查询端点取回。"""
    result = {
        "text": "你好。",
        "language": "zh",
        "duration": 1.0,
        "segments": [
            {
                "id": 0,
                "seek": 0,
                "start": 0.0,
                "end": 1.0,
                "text": "你好。",
                "tokens": [1, 2],
                "temperature": 0.0,
                "avg_logprob": -0.1,
                "compression_ratio": 1.0,
                "no_speech_prob": 0.0,
            }
        ],
        "words": [{"word": "你好", "start": 0.0, "end": 0.9}],
    }
    with _client(FakePipeline(result=result)) as (client, _runtime):
        client.post(
            "/v1/audio/async/speech?task_id=t-ok",
            files={"file": ("chapter.wav", b"RIFF0000WAVEfmt ", "audio/wav")},
            data={
                "model": request_codec.VALID_ALIGNMENT_MODELS[0],
                "prompt": "你好。",
                "response_format": "verbose_json",
            },
        )
        record = _settle(client, "t-ok")

    assert record["status"] == "success"
    assert json.loads(record["result"]) == result


def test_model_failure_is_reported_as_failed_with_a_distinguishable_error_type():
    """模型报错时查询返回 failed，error_code 必须是请求级错误类型。"""
    fake = FakePipeline(error=FaTimestampError("时间戳校验未通过"))
    with _client(fake) as (client, _runtime):
        client.post(
            "/v1/audio/async/speech?task_id=t-bad",
            files={"file": ("chapter.wav", b"RIFF0000WAVEfmt ", "audio/wav")},
            data={
                "model": request_codec.VALID_ALIGNMENT_MODELS[0],
                "prompt": "你好。",
                "response_format": "verbose_json",
            },
        )
        record = _settle(client, "t-bad")

    assert record["status"] == "failed"
    assert record["error_code"] == "fa_timestamp_error"


def test_audio_defect_failure_is_recorded_with_chapter_identity_and_error_code():
    """音频缺陷在异步任务体里抛出：查询返回 failed + error_code=audio_defect。

    error 首行必须带章节身份，诊断文本完整保留，调用方据此作废本章产物并触发重跑。
    """
    diagnosis = "━━━ ASR 文本覆盖不足 ━━━\n中间缺失 116 字，超过单段容差。"
    fake = FakePipeline(error=AudioDefectError(diagnosis, reason="coverage-gap"))
    with _client(fake) as (client, _runtime):
        client.post(
            "/v1/audio/async/speech?task_id=t-defect",
            files={"file": ("merged_某书_zh-Hans_34_第34章.opus", b"OggS-fake", "audio/opus")},
            data={
                "model": request_codec.VALID_ALIGNMENT_MODELS[0],
                "prompt": "你好。",
                "response_format": "verbose_json",
            },
        )
        record = _settle(client, "t-defect")

    assert record["status"] == "failed"
    assert record["error_code"] == "audio_defect"
    assert record["error"].startswith("章节文件：merged_某书_zh-Hans_34_第34章.opus\n")
    assert "━━━ ASR 文本覆盖不足 ━━━" in record["error"]
    assert "中间缺失 116 字，超过单段容差。" in record["error"]


def test_temporary_audio_is_deleted_once_the_task_reaches_a_terminal_state():
    """临时音频跟任务走：任务结束后不留残留。"""
    fake = FakePipeline()
    with _client(fake) as (client, _runtime):
        client.post(
            "/v1/audio/async/speech?task_id=t-clean",
            files={"file": ("chapter.wav", b"RIFF0000WAVEfmt ", "audio/wav")},
            data={"model": "Qwen/Qwen3-ASR-0.6B"},
        )
        _settle(client, "t-clean")
    used_path = fake.calls[0]["audio_path"]
    assert os.path.exists(used_path) is False


def test_synchronous_transcriptions_endpoint_is_gone():
    """旧的同步端点必须删掉。"""
    with _client(FakePipeline()) as (client, _runtime):
        response = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("chapter.wav", b"RIFF0000WAVEfmt ", "audio/wav")},
            data={"model": "Qwen/Qwen3-ASR-0.6B"},
        )
    assert response.status_code == 404


def test_concurrent_submissions_never_exceed_the_gpu_parallel_limit():
    """提交 8 个任务、并行上限 2：同时执行的不超过 2 个。"""
    executing = []
    peak = {"value": 0}
    lock = threading.Lock()

    class SlowPipeline:
        asr_model = object()

        def process_audio_asr_only(self, audio_path, **kwargs):
            with lock:
                executing.append(audio_path)
                peak["value"] = max(peak["value"], len(executing))
            time.sleep(0.2)
            with lock:
                executing.remove(audio_path)
            return {"text": "x"}

    with _client(SlowPipeline(), capacity=2) as (client, _runtime):
        for index in range(8):
            client.post(
                f"/v1/audio/async/speech?task_id=t-{index}",
                files={"file": ("chapter.wav", b"RIFF0000WAVEfmt ", "audio/wav")},
                data={"model": "Qwen/Qwen3-ASR-0.6B"},
            )
        for index in range(8):
            _settle(client, f"t-{index}")

    assert peak["value"] == 2


def test_audio_url_submit_downloads_to_temp_and_cleans_it_up():
    """给 audio_url 不比上传文件：提交后由任务体下载到临时文件，任务结束清理。"""
    fetched = []

    def fake_fetch(url, dest_path, policy):
        fetched.append({"url": url, "dest": dest_path, "origins": list(policy.allowed_origins)})
        with open(dest_path, "wb") as file:
            file.write(b"OggS-fake-opus")
        return 14

    fake = FakePipeline()
    with _client(fake, audio_url_fetcher=fake_fetch) as (client, _runtime):
        response = client.post(
            "/v1/audio/async/speech?task_id=t-url",
            data={"model": "Qwen/Qwen3-ASR-0.6B", "audio_url": "http://audio.example:18080/download/seg1.opus"},
        )
        record = _settle(client, "t-url")

    used_path = fake.calls[0]["audio_path"]
    assert response.status_code == 200
    assert response.json()["status"] == "pending"
    assert record["status"] == "success"
    assert json.loads(record["result"])["text"] == "你好"
    assert fetched[0]["url"] == "http://audio.example:18080/download/seg1.opus"
    assert fetched[0]["origins"] == ["http://audio.example:18080"]
    assert used_path.endswith(".opus")
    assert used_path == fetched[0]["dest"]
    assert not os.path.exists(used_path)


def test_audio_url_and_file_both_missing_returns_400():
    with _client(FakePipeline()) as (client, _runtime):
        response = client.post(
            "/v1/audio/async/speech?task_id=t-none",
            data={"model": "Qwen/Qwen3-ASR-0.6B"},
        )
    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"


def test_audio_url_download_failure_is_recorded_as_failed_and_cleans_temp_file():
    attempted = []

    def failing_fetch(url, dest_path, policy):
        with open(dest_path, "wb") as file:
            file.write(b"partial")
        attempted.append(dest_path)
        raise audio_url.AudioUrlError("拒绝拉取非公网地址: audio.example -> 169.254.169.254")

    fake = FakePipeline()
    with _client(fake, audio_url_fetcher=failing_fetch) as (client, _runtime):
        client.post(
            "/v1/audio/async/speech?task_id=t-fail",
            data={"model": "Qwen/Qwen3-ASR-0.6B", "audio_url": "http://audio.example:18080/download/seg.opus"},
        )
        record = _settle(client, "t-fail")

    assert record["status"] == "failed"
    assert record["error_code"] == "audio_url_error"
    assert "169.254.169.254" in record["error"]
    assert os.path.exists(attempted[0]) is False
    assert fake.calls == []


def test_audio_url_download_does_not_hold_gpu_semaphore():
    """下载发生在获取 gpu_slot 之前：下载阻塞期间槽位仍空闲、模型未调用。"""
    started = threading.Event()
    release = threading.Event()

    def slow_fetch(url, dest_path, policy):
        started.set()
        release.wait(5.0)
        with open(dest_path, "wb") as file:
            file.write(b"OggS-fake-opus")
        return 14

    fake = FakePipeline()
    with _client(fake, capacity=1, audio_url_fetcher=slow_fetch) as (client, runtime):
        client.post(
            "/v1/audio/async/speech?task_id=t-slow",
            data={"model": "Qwen/Qwen3-ASR-0.6B", "audio_url": "http://audio.example:18080/download/seg.opus"},
        )
        assert started.wait(5.0)
        during = {
            "available_slots": runtime.guard.available_slots,
            "active_requests": runtime.guard.active_requests,
            "pipeline_calls": len(fake.calls),
        }
        release.set()
        record = _settle(client, "t-slow")

    assert during == {"available_slots": 1, "active_requests": 0, "pipeline_calls": 0}
    assert record["status"] == "success"


def test_audio_url_log_line_redacts_query_string():
    logs = []

    def fake_fetch(url, dest_path, policy):
        with open(dest_path, "wb") as file:
            file.write(b"OggS-fake-opus")
        return 14

    import runtime_observability

    original = runtime_observability.log_info

    def capture(message="", *args, **kwargs):
        logs.append(str(message))

    runtime_observability.log_info = capture
    try:
        with _client(FakePipeline(), audio_url_fetcher=fake_fetch) as (client, _runtime):
            client.post(
                "/v1/audio/async/speech?task_id=t-log",
                data={
                    "model": "Qwen/Qwen3-ASR-0.6B",
                    "audio_url": "http://audio.example:18080/download/seg.opus?token=secret-123",
                },
            )
            record = _settle(client, "t-log")
    finally:
        runtime_observability.log_info = original

    assert record["status"] == "success"
    assert any("audio_url" in line and "?***" in line for line in logs)
    assert all("secret-123" not in line for line in logs)


def test_multipart_submit_accepts_audio_url_and_rejects_both_missing():
    boundary = "boundary123"

    def multipart(fields):
        chunks = []
        for name, value in fields.items():
            chunks.append(
                f'--{boundary}\r\n'
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
                f'{value}\r\n'
            )
        chunks.append(f"--{boundary}--\r\n")
        return "".join(chunks).encode("utf-8")

    content_type = f"multipart/form-data; boundary={boundary}"
    request = request_codec._multipart_submit(
        content_type,
        multipart({"model": "Qwen/Qwen3-ASR-0.6B", "audio_url": "http://audio.example:18080/download/seg1.opus"}),
    )
    assert [request.audio_url, request.file_name, request.audio_path.endswith(".opus")] == [
        "http://audio.example:18080/download/seg1.opus",
        "seg1.opus",
        True,
    ]
    os.remove(request.audio_path)
    with pytest.raises(request_codec.InvalidRequest) as error:
        request_codec._multipart_submit(content_type, multipart({"model": "Qwen/Qwen3-ASR-0.6B"}))
    assert error.value.error_type == "invalid_request_error"
