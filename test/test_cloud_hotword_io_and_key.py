"""云端热词：Key 按需校验、网络 IO 移出 GPU 槽位、HTTP 显式超时与准备/计算拆分。"""

import contextlib
import json
import os
import tempfile
import threading
import time
import warnings
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

import cloud_hotword
import request_codec
from app_factory import create_app
from env_config import AudioUrlPolicy, ServerEnv


def _env(*, key="test-key"):
    return ServerEnv(
        device="cpu",
        host="127.0.0.1",
        port=6008,
        asr_model_path="unused",
        fa_model_path="unused",
        dashscope_apikey=key,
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
    def __init__(self):
        self.asr_model = object()
        self.fa_model = object()
        self.fa_lock = threading.Lock()
        self.fa_calls = 0

    def process_audio_fa_only(self, audio_path, reference_text=None, **kwargs):
        return {"text": reference_text or "ok", "words": []}


class BlockingCloudPipeline(FakePipeline):
    def __init__(self):
        super().__init__()
        self.prepare_started = threading.Event()
        self.prepare_release = threading.Event()
        self.prepare_calls = []
        self.prepared_calls = []

    def prepare_audio(self, audio_path, reference_text=None, language_code=None, req_id="Unknown"):
        self.prepare_calls.append((audio_path, reference_text, language_code, req_id))
        self.prepare_started.set()
        self.prepare_release.wait(5.0)
        return SimpleNamespace(prepared_for=req_id)

    def process_prepared_audio(self, prepared, audio_path, req_id="Unknown"):
        self.prepared_calls.append((prepared, audio_path, req_id))
        return {"text": "cloud-ok", "words": []}


@contextlib.contextmanager
def _client(env, pipeline, *, cloud_pipeline=None, capacity=1):
    warnings.filterwarnings("ignore")
    app = create_app(env, lifespan_enabled=False)
    runtime = app.state.runtime
    runtime.install_pipelines(
        pipeline,
        cloud_pipeline_instance=cloud_pipeline or pipeline,
        capacity=capacity,
    )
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


def _cloud_form():
    return {
        "model": request_codec.VALID_CLOUD_HOTWORD_MODELS[0],
        "prompt": "你好世界",
        "response_format": "verbose_json",
        "language": "zh",
    }


def test_missing_key_allows_local_fa_but_rejects_cloud_hotword_400():
    fake = FakePipeline()
    with _client(_env(key=""), fake) as (client, _runtime):
        local = client.post(
            "/v1/audio/async/speech?task_id=t-local",
            files={"file": ("chapter.wav", b"RIFF0000WAVEfmt ", "audio/wav")},
            data={
                "model": request_codec.VALID_FA_ONLY_MODELS[0],
                "prompt": "你好。",
                "response_format": "verbose_json",
            },
        )
        local_record = _settle(client, "t-local")

        cloud = client.post(
            "/v1/audio/async/speech?task_id=t-cloud",
            files={"file": ("chapter.wav", b"RIFF0000WAVEfmt ", "audio/wav")},
            data=_cloud_form(),
        )

    assert local.status_code == 200
    assert local_record["status"] == "success"
    assert cloud.status_code == 400
    body = cloud.json()
    assert body["error"]["type"] == "invalid_request_error"
    assert "百炼 API Key" in body["error"]["message"]
    assert fake.fa_calls == 0


def test_ws_multipart_cloud_request_without_key_is_rejected():
    boundary = "b"
    fields = _cloud_form()
    chunks = []
    for name, value in fields.items():
        chunks.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'
        )
    chunks.append(
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n'
        f"Content-Type: audio/wav\r\n\r\nRIFF\r\n"
    )
    chunks.append(f"--{boundary}--\r\n")
    body = "".join(chunks).encode()
    content_type = f"multipart/form-data; boundary={boundary}"

    with _client(_env(key=""), FakePipeline()) as (_client_obj, runtime):
        with pytest.raises(request_codec.InvalidRequest) as error:
            runtime._build_multipart_request(content_type, body)
    assert error.value.error_type == "invalid_request_error"
    assert "百炼 API Key" in str(error.value)


def test_cloud_network_io_runs_outside_gpu_slot_and_compute_runs_inside():
    cloud = BlockingCloudPipeline()
    with _client(_env(), FakePipeline(), cloud_pipeline=cloud, capacity=1) as (client, runtime):
        submitted = client.post(
            "/v1/audio/async/speech?task_id=t-cloud-io",
            files={"file": ("chapter.wav", b"RIFF0000WAVEfmt ", "audio/wav")},
            data=_cloud_form(),
        )
        assert submitted.status_code == 200
        assert cloud.prepare_started.wait(5.0)
        during = {
            "available_slots": runtime.guard.available_slots,
            "active_requests": runtime.guard.active_requests,
            "prepared_calls": len(cloud.prepared_calls),
        }
        cloud.prepare_release.set()
        record = _settle(client, "t-cloud-io")

    assert during == {"available_slots": 1, "active_requests": 0, "prepared_calls": 0}
    assert record["status"] == "success"
    assert json.loads(record["result"])["text"] == "cloud-ok"
    assert len(cloud.prepare_calls) == 1
    assert len(cloud.prepared_calls) == 1
    assert cloud.prepared_calls[0][0].prepared_for == cloud.prepare_calls[0][3]


def test_prepare_audio_does_only_network_and_text_prep_without_audio_or_fa():
    pipeline = cloud_hotword.CloudHotwordAlignPipeline(None, threading.Lock(), {"language": "zh"})
    transcription = {"transcripts": [{"text": "你好世界", "sentences": []}]}
    with (
        patch("cloud_hotword.server_env", return_value=SimpleNamespace(dashscope_apikey="sk-test")),
        patch("cloud_hotword.select_hotword_terms", return_value=[]),
        patch("cloud_hotword._upload_oss", return_value="oss://bucket/a.wav") as upload,
        patch("cloud_hotword._submit_cloud_asr", return_value="task-1") as submit,
        patch("cloud_hotword._poll_cloud_asr", return_value=transcription) as poll,
        patch("cloud_hotword.load_mono_16k", side_effect=AssertionError("prepare 不得加载音频")),
    ):
        prepared = pipeline.prepare_audio("/tmp/a.wav", "你好世界", language_code="zh", req_id="r1")

    assert prepared.run_lang == "zh"
    assert prepared.clean_reference_text == "你好世界"
    assert prepared.transcription is transcription
    assert prepared.terms == []
    upload.assert_called_once_with("/tmp/a.wav", "r1")
    submit.assert_called_once_with("oss://bucket/a.wav", "zh", {}, "r1")
    poll.assert_called_once_with("task-1", "r1")


def test_prepare_audio_rejects_missing_key_before_any_network_call():
    pipeline = cloud_hotword.CloudHotwordAlignPipeline(None, threading.Lock(), {"language": "zh"})
    with (
        patch("cloud_hotword.server_env", return_value=SimpleNamespace(dashscope_apikey="")),
        patch.dict(os.environ, {"dashscope_apikey": "", "DASHSCOPE_API_KEY": ""}),
        patch("cloud_hotword._upload_oss") as upload,
    ):
        with pytest.raises(ValueError, match="百炼 API Key"):
            pipeline.prepare_audio("/tmp/a.wav", "你好世界", language_code="zh")
    upload.assert_not_called()


class _Resp:
    def __init__(self, data=None, status_code=200, text=""):
        self._data = {} if data is None else data
        self.status_code = status_code
        self.text = text

    def raise_for_status(self):
        if self.status_code >= 400:
            raise cloud_hotword.requests.HTTPError(str(self.status_code))

    def json(self):
        return self._data


def test_cloud_http_calls_always_use_explicit_connect_read_timeout_tuple():
    assert isinstance(cloud_hotword.CLOUD_HTTP_TIMEOUT, tuple)
    connect, read = cloud_hotword.CLOUD_HTTP_TIMEOUT
    assert connect > 0 and read > 0

    policy_resp = _Resp({
        "data": {
            "upload_dir": "dir",
            "upload_host": "https://oss.example/upload",
            "oss_access_key_id": "id",
            "signature": "sig",
            "policy": "pol",
            "x_oss_object_acl": "private",
            "x_oss_forbid_overwrite": "true",
        }
    })
    upload_resp = _Resp()
    submit_resp = _Resp({"output": {"task_id": "task-1"}})
    task_resp = _Resp({
        "output": {
            "task_status": "SUCCEEDED",
            "results": [{"transcription_url": "https://tr.example/result.json"}],
        }
    })
    tr_resp = _Resp({"transcripts": []})

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(b"RIFF")
        local_path = tmp.name
    try:
        with (
            patch("cloud_hotword.server_env", return_value=SimpleNamespace(dashscope_apikey="sk-test")),
            patch("cloud_hotword.requests.get", side_effect=[policy_resp, task_resp, tr_resp]) as get,
            patch("cloud_hotword.requests.post", side_effect=[upload_resp, submit_resp]) as post,
        ):
            url = cloud_hotword._upload_oss(local_path, "r1")
            task_id = cloud_hotword._submit_cloud_asr(url, "zh", {"热词": 4}, "r1")
            transcription = cloud_hotword._poll_cloud_asr(task_id, "r1")
    finally:
        os.remove(local_path)

    assert transcription == {"transcripts": []}
    assert get.call_count == 3
    assert post.call_count == 2
    for call in list(get.call_args_list) + list(post.call_args_list):
        timeout = call.kwargs["timeout"]
        assert timeout == cloud_hotword.CLOUD_HTTP_TIMEOUT
        assert isinstance(timeout, tuple) and len(timeout) == 2
