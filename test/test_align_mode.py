"""显式 align_mode、旧模型/旧 IPA 路径退场与 cloud_hotword 词切分对齐。"""

import contextlib
import json
import threading
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import app_factory
import cloud_hotword
import language_maps
import request_codec
from app_factory import create_app
from env_config import AudioUrlPolicy, ServerEnv
from fa_word_rebuild import iter_space_lang_pieces, tokenize_space_lang

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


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


class ModePipeline:
    def __init__(self):
        self.calls = []
        self.asr_model = object()
        self.fa_model = object()
        self.fa_lock = threading.Lock()

    def process_audio(self, **kwargs):
        self.calls.append("cloud")
        return {"text": "cloud-result", "words": []}

    def process_audio_fa_only(self, **kwargs):
        self.calls.append("fa_only")
        return {"text": "fa-result", "words": []}

    def process_audio_asr_only(self, audio_path, **kwargs):
        self.calls.append("asr")
        return {"text": "asr-result", "segments": []}


def _form(**overrides):
    base = {
        "model": request_codec.VALID_FA_ONLY_MODELS[0],
        "prompt": "你好。",
        "response_format": "verbose_json",
    }
    base.update(overrides)
    return base


def _load(form):
    return request_codec.load_request(
        b"RIFF0000WAVEfmt ",
        "chapter.wav",
        request_codec.TranscriptionForm(**form),
    )


def test_model_inference_is_preserved_when_align_mode_missing_or_blank():
    fa = _load(_form())
    cloud = _load(_form(model=request_codec.VALID_CLOUD_HOTWORD_MODELS[0], language="zh"))
    asr = _load({"model": "Qwen/Qwen3-ASR-0.6B"})
    blank = _load(_form(align_mode="   "))

    assert fa.mode == request_codec.MODE_FA_ONLY
    assert cloud.mode == request_codec.MODE_CLOUD_HOTWORD
    assert asr.mode == request_codec.MODE_ASR
    assert blank.mode == request_codec.MODE_FA_ONLY


def test_explicit_align_mode_overrides_model_and_validates_value():
    fa = _load(_form(model=request_codec.VALID_CLOUD_HOTWORD_MODELS[0], language="zh", align_mode="fa_only"))
    cloud = _load(_form(align_mode="cloud_hotword", language="zh"))
    assert fa.mode == request_codec.MODE_FA_ONLY
    assert cloud.mode == request_codec.MODE_CLOUD_HOTWORD

    with pytest.raises(request_codec.InvalidRequest) as error:
        _load(_form(align_mode="ASR+ForcedAligner"))
    assert error.value.error_type == "invalid_request_error"
    assert "align_mode" in str(error.value)


def test_legacy_alignment_model_is_rejected():
    with pytest.raises(request_codec.InvalidRequest) as error:
        request_codec.load_request(
            b"RIFF0000WAVEfmt ",
            "chapter.wav",
            request_codec.TranscriptionForm(
                model="Qwen/Qwen3-ASR-0.6B + Qwen/Qwen3-ForcedAligner-0.6B",
                prompt="你好。",
                response_format="verbose_json",
            ),
        )
    assert error.value.error_type == "invalid_request_error"


def test_multipart_submit_reads_align_mode():
    boundary = "boundary-mode"

    def multipart(fields):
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
        return "".join(chunks).encode()

    body = multipart(
        _form(
            model=request_codec.VALID_CLOUD_HOTWORD_MODELS[0],
            language="zh",
            align_mode="fa_only",
        )
    )
    request = request_codec._multipart_submit(
        f"multipart/form-data; boundary={boundary}", body
    )
    import os

    if os.path.exists(request.audio_path):
        os.remove(request.audio_path)
    assert request.mode == request_codec.MODE_FA_ONLY


@contextlib.contextmanager
def _client(pipeline):
    warnings.filterwarnings("ignore")
    app = create_app(_env(), lifespan_enabled=False)
    runtime = app.state.runtime
    runtime.install_pipelines(pipeline, capacity=2)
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


def test_http_align_mode_dispatches_to_requested_pipeline():
    pipeline = ModePipeline()
    with _client(pipeline) as (client, _runtime):
        fa_response = client.post(
            "/v1/audio/async/speech?task_id=t-fa",
            files={"file": ("a.wav", b"RIFF", "audio/wav")},
            data=_form(align_mode="fa_only"),
        )
        cloud_response = client.post(
            "/v1/audio/async/speech?task_id=t-cloud",
            files={"file": ("a.wav", b"RIFF", "audio/wav")},
            data={
                "model": request_codec.VALID_FA_ONLY_MODELS[0],
                "prompt": "你好。",
                "response_format": "verbose_json",
                "language": "zh",
                "align_mode": "cloud_hotword",
            },
        )
        fa_record = _settle(client, "t-fa")
        cloud_record = _settle(client, "t-cloud")

        bad = client.post(
            "/v1/audio/async/speech?task_id=t-bad-mode",
            files={"file": ("a.wav", b"RIFF", "audio/wav")},
            data=_form(align_mode="nope"),
        )

    assert fa_response.status_code == 200
    assert cloud_response.status_code == 200
    assert json.loads(fa_record["result"])["text"] == "fa-result"
    assert json.loads(cloud_record["result"])["text"] == "cloud-result"
    assert pipeline.calls == ["fa_only", "cloud"]
    assert bad.status_code == 400
    assert bad.json()["error"]["type"] == "invalid_request_error"


def test_cloud_tokenization_matches_fa_word_rebuild_pieces():
    pipeline = cloud_hotword.CloudHotwordAlignPipeline(None, threading.Lock(), {})
    cases = {
        "价1500元": ["价", "1500", "元"],
        "Kun's don't black-haired trifles—for": [
            "Kun's", "don't", "black-haired", "trifles—for"
        ],
        "你好Kun's，世界don't know black-haired": [
            "你", "好", "Kun's", "世", "界", "don't", "know", "black-haired"
        ],
        "' hello": ["'", "hello"],
        "hello, world": ["hello", "world"],
        "l'homme est là": ["l'homme", "est", "là"],
    }
    for text, expected_valid in cases.items():
        tokens, is_valid = pipeline._tokenize_reference(text, "en-US")
        assert "".join(tokens) == text
        valid_tokens = [token for token in tokens if is_valid(token)]
        assert valid_tokens == expected_valid
        assert len(valid_tokens) == len(tokenize_space_lang(text))
        expected_pieces = [
            display for display, fa_text in iter_space_lang_pieces(text)
            if fa_text is not None
        ]
        assert valid_tokens == expected_pieces


def test_cloud_rebuild_keeps_contractions_as_one_valid_word():
    pipeline = cloud_hotword.CloudHotwordAlignPipeline(None, threading.Lock(), {})
    text = "Kun's don't black-haired"
    fa_words = [
        SimpleNamespace(text="Kun's", start_time=0.0, end_time=0.5),
        SimpleNamespace(text="don't", start_time=0.5, end_time=1.2),
        SimpleNamespace(text="black-haired", start_time=1.2, end_time=2.0),
    ]

    rebuilt, stats = pipeline._rebuild_words(text, fa_words, "en-US", 2.0)

    assert [w["text"] for w in rebuilt] == [
        "Kun's", " ", "don't", " ", "black-haired"
    ]
    assert [(w["start"], w["end"]) for w in rebuilt if w["text"] != " "] == [
        (0.0, 0.5), (0.5, 1.2), (1.2, 2.0)
    ]
    assert stats["uncovered"] == 0
    assert stats["located_words"] == 3


def test_legacy_ipa_route_and_dependencies_are_removed():
    for filename in (
        "pipeline.py",
        "request_codec.py",
        "app_factory.py",
        "language_maps.py",
        "alignment_metrics.py",
        "fa_only_runner.py",
    ):
        source = (_PROJECT_ROOT / filename).read_text(encoding="utf-8").lower()
        for banned in ("epitran", "zhconv", "flite", "asr+forcedaligner", "mode_align", "valid_alignment_models"):
            assert banned not in source, f"{filename} 仍包含 {banned}"

    assert not hasattr(language_maps, "resolve_epitran_code")
    assert not hasattr(request_codec, "MODE_ALIGN")
    assert not hasattr(request_codec, "VALID_ALIGNMENT_MODELS")

    pyproject = (_PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "zhconv" not in pyproject
    assert "epitran" not in pyproject
    install = (_PROJECT_ROOT / "autoInstall.sh").read_text(encoding="utf-8")
    assert "flite" not in install.lower()
    assert "epitran" not in install.lower()
    readme = (_PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    assert "epitran" not in readme.lower()
    assert "flite" not in readme.lower()
    assert "ASR+ForcedAligner" not in readme
