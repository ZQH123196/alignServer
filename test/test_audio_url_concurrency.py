"""audio_url 线程池并发可配与单飞 DNS 截止解耦。"""

import contextlib
import threading
import time
import warnings

import pytest
from fastapi.testclient import TestClient

import audio_url
import request_codec
from app_factory import create_app
from env_config import AudioUrlPolicy, ServerEnv


def _env(*, workers=2):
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
            dns_cache_ttl_seconds=0.0,
            max_workers=workers,
        ),
    )


class FastPipeline:
    def __init__(self):
        self.asr_model = object()
        self.fa_model = object()
        self.fa_lock = threading.Lock()

    def process_audio_asr_only(self, audio_path, **kwargs):
        return {"text": "ok", "segments": []}


def test_runtime_audio_url_executor_uses_configured_max_workers():
    app = create_app(_env(workers=3), lifespan_enabled=False)
    runtime = app.state.runtime
    try:
        assert runtime.audio_url_executor._max_workers == 3
        assert runtime.capabilities()["audioUrlMaxWorkers"] == 3
    finally:
        runtime.audio_url_executor.shutdown(wait=False, cancel_futures=True)


def test_audio_url_downloads_obey_configured_worker_limit():
    lock = threading.Lock()
    active = 0
    peak = 0
    two_running = threading.Event()
    release = threading.Event()

    def fake_fetch(url, dest_path, policy):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
            if active >= 2:
                two_running.set()
        release.wait(5.0)
        with lock:
            active -= 1
        with open(dest_path, "wb") as file:
            file.write(b"RIFF")
        return 4

    warnings.filterwarnings("ignore")
    app = create_app(_env(workers=2), audio_url_fetcher=fake_fetch, lifespan_enabled=False)
    runtime = app.state.runtime
    runtime.install_pipelines(FastPipeline(), capacity=8)
    client = TestClient(app)
    client.__enter__()
    try:
        for index in range(5):
            response = client.post(
                f"/v1/audio/async/speech?task_id=u-{index}",
                data={
                    "model": "Qwen/Qwen3-ASR-0.6B",
                    "audio_url": "http://audio.example:18080/a.opus",
                },
            )
            assert response.status_code == 200
        assert two_running.wait(5.0)
        time.sleep(0.15)
        assert peak <= 2
        release.set()
        deadline = time.time() + 5.0
        while time.time() < deadline:
            statuses = [
                client.get(f"/v1/audio/async/status/u-{i}").json()["status"]
                for i in range(5)
            ]
            if all(status == "success" for status in statuses):
                break
            time.sleep(0.01)
        else:
            raise AssertionError("audio_url tasks did not finish")
    finally:
        release.set()
        client.__exit__(None, None, None)
        runtime.audio_url_executor.shutdown(wait=False, cancel_futures=True)

    assert peak == 2


def test_leader_short_wait_deadline_does_not_cancel_shared_resolution():
    started = threading.Event()
    release = threading.Event()
    calls = []
    calls_lock = threading.Lock()

    def query(host, port):
        with calls_lock:
            calls.append((host, port))
        started.set()
        release.wait(5.0)
        return ("93.184.216.34",)

    resolver = audio_url.SingleFlightDnsResolver(
        query_fn=query,
        ttl_fn=lambda: 60.0,
        resolution_timeout_seconds=5.0,
    )

    started_at = time.monotonic()
    with pytest.raises(audio_url.AudioUrlError):
        resolver.resolve(
            "audio.example",
            18080,
            deadline=time.monotonic() + 0.05,
        )
    assert time.monotonic() - started_at < 1.0
    assert started.wait(2.0)

    # 首个调用者已超时，但共享解析仍在后台继续；放行后结果仍写缓存并唤醒后来者。
    release.set()
    addresses = resolver.resolve(
        "audio.example",
        18080,
        deadline=time.monotonic() + 1.0,
    )
    assert addresses == ("93.184.216.34",)
    assert calls == [("audio.example", 18080)]
    assert (
        resolver.resolve("audio.example", 18080, deadline=time.monotonic() + 1.0)
        == ("93.184.216.34",)
    )
    assert calls == [("audio.example", 18080)]


def test_shared_resolution_uses_own_budget_even_when_waiter_deadline_expires():
    started = threading.Event()
    release = threading.Event()
    calls = []

    def query(host, port):
        calls.append((host, port))
        started.set()
        release.wait(5.0)
        return ("93.184.216.34",)

    resolver = audio_url.SingleFlightDnsResolver(
        query_fn=query,
        ttl_fn=lambda: 0.0,
        resolution_timeout_seconds=1.0,
    )
    results = []
    errors = []

    def leader():
        try:
            results.append(resolver.resolve("audio.example", 18080, deadline=time.monotonic() + 2.0))
        except BaseException as error:  # noqa: BLE001
            errors.append(error)

    thread = threading.Thread(target=leader)
    thread.start()
    assert started.wait(2.0)
    release.set()
    thread.join(5.0)

    assert errors == []
    assert results == [("93.184.216.34",)]
    assert calls == [("audio.example", 18080)]
