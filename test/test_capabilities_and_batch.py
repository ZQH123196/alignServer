"""只读能力自报与 HTTP 批量状态查询的行为契约。"""

import contextlib
import json
import os
import threading
import time
import warnings

import pytest
from fastapi.testclient import TestClient

import app_factory
import request_codec
from app_factory import create_app
from env_config import AudioUrlPolicy, ServerEnv


def _env(*, key="test-key", origins=("http://audio.example:18080",), ttl=12.5, workers=7, allow_private=True):
    return ServerEnv(
        device="cpu",
        host="127.0.0.1",
        port=6008,
        asr_model_path="unused",
        fa_model_path="unused",
        dashscope_apikey=key,
        logging_file="/tmp/align-server-test.log",
        audio_url_policy=AudioUrlPolicy(
            allowed_origins=origins,
            timeout_seconds=5,
            max_bytes=1024 * 1024,
            total_timeout_seconds=30,
            allow_private_ips=allow_private,
            dns_cache_ttl_seconds=ttl,
            max_workers=workers,
        ),
    )


class FakePipeline:
    def __init__(self, result=None):
        self.result = result or {"text": "ok", "words": []}
        self.calls = []
        self.asr_model = object()
        self.fa_model = object()
        self.fa_lock = threading.Lock()

    def process_audio_fa_only(self, audio_path, reference_text=None, **kwargs):
        self.calls.append((audio_path, reference_text))
        return self.result


@contextlib.contextmanager
def _client(env, fake=None, *, capacity=2):
    warnings.filterwarnings("ignore")
    app = create_app(env, lifespan_enabled=False)
    runtime = app.state.runtime
    runtime.install_pipelines(fake or FakePipeline(), capacity=capacity)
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


def test_capabilities_returns_stable_read_only_contract(monkeypatch):
    for name in app_factory._COMMIT_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ALIGN_SERVER_COMMIT", "abc123def")

    with _client(_env()) as (client, _runtime):
        response = client.get("/v1/capabilities")

    assert response.status_code == 200
    payload = response.json()
    assert set(payload) == {
        "service",
        "commit",
        "alignModes",
        "dnsSingleFlightEnabled",
        "dnsCacheTtlSec",
        "audioUrlAllowedOriginsConfigured",
        "audioUrlAllowPrivateIps",
        "audioUrlMaxWorkers",
        "cloudHotwordConfigured",
    }
    assert payload["service"] == "alignServer"
    assert payload["commit"] == "abc123def"
    assert payload["alignModes"] == ["url", "upload"]
    assert payload["dnsSingleFlightEnabled"] is True
    assert payload["dnsCacheTtlSec"] == 12.5
    assert payload["audioUrlAllowedOriginsConfigured"] is True
    assert payload["audioUrlAllowPrivateIps"] is True
    assert payload["audioUrlMaxWorkers"] == 7
    assert payload["cloudHotwordConfigured"] is True


def test_capabilities_defaults_commit_unknown_and_cloud_unconfigured(monkeypatch):
    for name in app_factory._COMMIT_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("dashscope_apikey", "")

    with _client(
        _env(key="", origins=(), ttl=0.0, workers=4, allow_private=False)
    ) as (client, _runtime):
        payload = client.get("/v1/capabilities").json()

    assert payload["commit"] == "unknown"
    assert payload["alignModes"] == ["url", "upload"]
    assert payload["dnsCacheTtlSec"] == 0.0
    assert payload["audioUrlAllowedOriginsConfigured"] is False
    assert payload["audioUrlAllowPrivateIps"] is False
    assert payload["audioUrlMaxWorkers"] == 4
    assert payload["cloudHotwordConfigured"] is False


def test_http_batch_status_keeps_order_and_marks_unknown_failed():
    fake = FakePipeline({"text": "批量成功", "words": []})
    with _client(_env(), fake) as (client, _runtime):
        for task_id in ("t-1", "t-2"):
            response = client.post(
                f"/v1/audio/async/speech?task_id={task_id}",
                files={"file": ("chapter.wav", b"RIFF0000WAVEfmt ", "audio/wav")},
                data={
                    "model": request_codec.VALID_FA_ONLY_MODELS[0],
                    "prompt": "你好。",
                    "response_format": "verbose_json",
                },
            )
            assert response.status_code == 200
        _settle(client, "t-1")
        _settle(client, "t-2")

        response = client.post(
            "/v1/audio/async/status/batch",
            json={"task_ids": ["missing", "t-2", "t-1"]},
        )

    assert response.status_code == 200
    results = response.json()["results"]
    assert [record["task_id"] for record in results] == ["missing", "t-2", "t-1"]
    assert results[0]["status"] == "failed"
    assert results[0]["result"] == "Task not found"
    assert results[1]["status"] == "success"
    assert results[2]["status"] == "success"
    assert json.loads(results[1]["result"])["text"] == "批量成功"
    assert len(fake.calls) == 2


def test_http_batch_status_empty_and_non_list_shapes():
    with _client(_env()) as (client, _runtime):
        empty = client.post("/v1/audio/async/status/batch", json={"task_ids": []})
        bad = client.post("/v1/audio/async/status/batch", json={"task_ids": "not-a-list"})

    assert empty.status_code == 200
    assert empty.json() == {"results": []}
    assert bad.status_code == 400
    assert bad.json()["detail"] == "task_ids must be a list"
