"""alignServer 的 HTTP 端点：提交立刻返回，查询取结果。

怕的是：端点又退回「一路同步到底」，客户端占着一条连接等模型算完。
接口形状与 asyncProxyServer 一致：提交拿任务号，轮询取状态与结果。

这些用例都跑在子进程里、都走 TestClient 打 HTTP 面。alignServer 的 main
一导入就加载 torch、填充 env_config 的模块级配置缓存、接管日志输出；同进程的
其他用例会被这些副作用改写前提，子进程让每个用例从干净状态开始。

属慢测试：每个用例起一个子进程导入 main，各约 5 秒，慢在 torch 等重依赖的导入。
不走共享进程，是因为 torch 与日志接管都无法在进程内复原。
"""

import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytestmark = pytest.mark.imports_main

_PROJECT_ROOT = Path(__file__).resolve().parent.parent

# lifespan 会加载真实模型权重（约 45 秒）。这些用例只验网络层与任务表的接线，
# 故把 lifespan 换成空实现，模型实例换成能记录调用的假货。
_PRELUDE = """
import os, sys, tempfile, time, json
sys.path.insert(0, {root!r})
os.environ["LOGGING_FILE"] = tempfile.mkdtemp() + "/alignServer.log"
os.environ["dashscope_apikey"] = "test-key"
os.environ["AUDIO_URL_ALLOWED_ORIGINS"] = "http://audio.example:18080"
import env_config
env_config.check_lockfile = lambda problems: None
env_config.check_device_capability = lambda device, problems: ""
env_config._check_model_path = lambda name, value, problems: None
import main

class FakePipeline:
    def __init__(self, delay_seconds=0.0, error=None, result=None):
        self.delay_seconds = delay_seconds
        self.error = error
        self.result = result or {{"text": "你好", "segments": [{{"id": 0, "start": 0.0, "end": 1.0}}]}}
        self.calls = []
        # 纯 ASR 模式会读 asr_model 拼采样参数。这里只验接线，给个占位即可。
        self.asr_model = object()

    def _finish(self, audio_path, reference_text=None, **kwargs):
        self.calls.append({{"audio_path": audio_path, "reference_text": reference_text}})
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


def install(fake):
    '''把假 pipeline 与固定并行上限装进 main，绕开 lifespan 的模型加载。'''
    import asyncio
    main.pipeline_instance = fake
    main.cloud_pipeline_instance = fake
    main.gpu_semaphore = asyncio.Semaphore(4)
    main.world_frozen_event = asyncio.Event()
    main.world_frozen_event.set()
    return fake


def client_with_app():
    '''把 lifespan 换成空实现，再进入它并返客户端。

    lifespan 会加载真实模型权重（约 45 秒）。这里只验网络层与任务表的接线，
    模型实例由 install() 注入假货，故 lifespan 无需真跑。
    必须进入 lifespan 上下文：后台任务派发在当前事件循环上，不进入时
    TestClient 每次请求各起一个循环，请求一结束循环关闭，执行中的任务随即被取消。
    '''
    import contextlib
    import logging
    import warnings
    warnings.filterwarnings("ignore")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    from fastapi.testclient import TestClient

    @contextlib.asynccontextmanager
    async def no_model_loading(app):
        yield

    main.app.router.lifespan_context = no_model_loading
    client = TestClient(main.app)
    client.__enter__()
    return client


def settle(client, task_id, timeout_seconds=10.0):
    '''轮询到终态。'''
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        record = client.get(f"/v1/audio/async/status/{{task_id}}").json()
        if record["status"] in ("success", "failed"):
            return record
        time.sleep(0.01)
    raise AssertionError(f"任务 {{task_id}} 未在 {{timeout_seconds}}s 内到达终态")
"""


def _run(body: str) -> str:
    source = _PRELUDE.format(root=str(_PROJECT_ROOT)) + textwrap.dedent(body)
    completed = subprocess.run(
        [sys.executable, "-c", source],
        cwd=str(_PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    return completed.stdout.strip().splitlines()[-1] if completed.stdout.strip() else ""


def test_submit_returns_a_task_id_without_waiting_for_the_model():
    """提交立刻返回任务号。模型用时 3 秒，提交必须在此之前返回。"""
    body = """
    payload = {"text": "你好", "segments": [{"id": 0, "start": 0.0, "end": 1.0}]}
    install(FakePipeline(delay_seconds=3.0, result=payload))
    client = client_with_app()

    started_at = time.time()
    response = client.post(
        "/v1/audio/async/speech?task_id=t-submit",
        files={"file": ("chapter.wav", b"RIFF0000WAVEfmt ", "audio/wav")},
        data={"model": "Qwen/Qwen3-ASR-0.6B"},
    )
    elapsed = time.time() - started_at
    print(json.dumps([response.status_code, response.json(), round(elapsed, 2)]))
    """
    status_code, record, elapsed = json.loads(_run(body))

    assert status_code == 200
    assert record["task_id"] == "t-submit"
    assert record["status"] == "pending"
    assert elapsed < 3.0, f"提交等满了模型用时 {elapsed}s，没有立刻返回"


def test_query_returns_success_with_the_full_verbose_json():
    """对齐模式的 verbose_json 字段一个不少地经查询端点取回。"""
    body = """
    result = {
        "text": "你好。",
        "language": "zh",
        "duration": 1.0,
        "segments": [{"id": 0, "seek": 0, "start": 0.0, "end": 1.0, "text": "你好。",
                      "tokens": [1, 2], "temperature": 0.0, "avg_logprob": -0.1,
                      "compression_ratio": 1.0, "no_speech_prob": 0.0}],
        "words": [{"word": "你好", "start": 0.0, "end": 0.9}],
    }
    install(FakePipeline(result=result))
    client = client_with_app()

    client.post(
        "/v1/audio/async/speech?task_id=t-ok",
        files={"file": ("chapter.wav", b"RIFF0000WAVEfmt ", "audio/wav")},
        data={"model": main.VALID_ALIGNMENT_MODELS[0], "prompt": "你好。",
              "response_format": "verbose_json"},
    )
    record = settle(client, "t-ok")
    print(json.dumps([record["status"], json.loads(record["result"])]))
    """
    status, result = json.loads(_run(body))

    assert status == "success"
    assert result == {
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


def test_model_failure_is_reported_as_failed_with_a_distinguishable_error_type():
    """模型报错时查询返回 failed，error 首行必须是请求级错误类型。

    调用方靠首行区分「音频有缺陷、该重生成」与「对齐失败、该人工处理」，
    两种处置不同。若首行都是 InvalidRequest，这个区分就丢了。
    """
    body = """
    from fa_timestamp_validation import FaTimestampError

    install(FakePipeline(error=FaTimestampError("时间戳校验未通过")))
    client = client_with_app()

    client.post(
        "/v1/audio/async/speech?task_id=t-bad",
        files={"file": ("chapter.wav", b"RIFF0000WAVEfmt ", "audio/wav")},
        data={"model": main.VALID_ALIGNMENT_MODELS[0], "prompt": "你好。",
              "response_format": "verbose_json"},
    )
    record = settle(client, "t-bad")
    print(json.dumps([record["status"], record["error_code"]]))
    """
    status, error_code = json.loads(_run(body))

    assert status == "failed"
    # 类型读结构化字段，不从 error 文本切行。
    assert error_code == "fa_timestamp_error"


def test_audio_defect_failure_is_recorded_with_chapter_identity_and_error_code():
    """音频缺陷在异步任务体里抛出：查询返回 failed + error_code=audio_defect。

    error 首行必须带章节身份，诊断文本完整保留，调用方据此作废本章产物并触发重跑。
    """
    body = """
    diagnosis = "━━━ ASR 文本覆盖不足 ━━━\\n中间缺失 116 字，超过单段容差。"
    install(FakePipeline(error=main.AudioDefectError(diagnosis, reason="coverage-gap")))
    client = client_with_app()

    client.post(
        "/v1/audio/async/speech?task_id=t-defect",
        files={"file": ("merged_某书_zh-Hans_34_第34章.opus", b"OggS-fake", "audio/opus")},
        data={"model": main.VALID_ALIGNMENT_MODELS[0], "prompt": "你好。",
              "response_format": "verbose_json"},
    )
    record = settle(client, "t-defect")
    print(json.dumps([record["status"], record["error_code"], record["error"]]))
    """
    status, error_code, error = json.loads(_run(body))

    assert status == "failed"
    assert error_code == "audio_defect"
    assert error.startswith("章节文件：merged_某书_zh-Hans_34_第34章.opus\n")
    assert "━━━ ASR 文本覆盖不足 ━━━" in error
    assert "中间缺失 116 字，超过单段容差。" in error


def test_temporary_audio_is_deleted_once_the_task_reaches_a_terminal_state():
    """临时音频跟任务走：任务结束后不留残留。

    断言的是 pipeline 实际收到的那条路径，不是通配符扫来的文件名，
    否则换个临时目录就静默漏掉。
    """
    body = """
    fake = install(FakePipeline())
    client = client_with_app()

    client.post(
        "/v1/audio/async/speech?task_id=t-clean",
        files={"file": ("chapter.wav", b"RIFF0000WAVEfmt ", "audio/wav")},
        data={"model": "Qwen/Qwen3-ASR-0.6B"},
    )
    settle(client, "t-clean")
    used_path = fake.calls[0]["audio_path"]
    print(json.dumps([os.path.exists(used_path)]))
    """
    assert json.loads(_run(body)) == [False]


def test_synchronous_transcriptions_endpoint_is_gone():
    """旧的同步端点必须删掉。

    留着它等于留一条同步路径：客户端又能占着连接等模型算完，
    而这条路径与异步路径不共享任务表，测出来的东西不一样。
    """
    body = """
    client = client_with_app()
    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("chapter.wav", b"RIFF0000WAVEfmt ", "audio/wav")},
        data={"model": "Qwen/Qwen3-ASR-0.6B"},
    )
    print(json.dumps(response.status_code))
    """
    assert json.loads(_run(body)) == 404


def test_concurrent_submissions_never_exceed_the_gpu_parallel_limit():
    """提交 8 个任务、并行上限 2：同时执行的不超过 2 个。

    gpu_semaphore 是 GPU 侧事实，与传输形态无关。改成异步后若漏掉对它的
    获取，显存会被并发任务一起打穿。
    """
    body = """
    executing = []
    peak = {"value": 0}

    class SlowPipeline:
        asr_model = object()

        def process_audio_asr_only(self, audio_path, **kwargs):
            executing.append(audio_path)
            peak["value"] = max(peak["value"], len(executing))
            time.sleep(0.2)
            executing.remove(audio_path)
            return {"text": "x"}

    fake = SlowPipeline()
    install(fake)
    main.gpu_semaphore = __import__("asyncio").Semaphore(2)
    client = client_with_app()

    for index in range(8):
        client.post(
            f"/v1/audio/async/speech?task_id=t-{index}",
            files={"file": ("chapter.wav", b"RIFF0000WAVEfmt ", "audio/wav")},
            data={"model": "Qwen/Qwen3-ASR-0.6B"},
        )
    for index in range(8):
        settle(client, f"t-{index}")
    print(json.dumps(peak["value"]))
    """
    assert json.loads(_run(body)) == 2


def test_audio_url_submit_downloads_to_temp_and_cleans_it_up():
    """给 audio_url 不比上传文件：提交后由任务体下载到临时文件，任务结束清理。"""
    body = """
    fetched = []

    def fake_fetch(url, dest_path, policy):
        fetched.append({"url": url, "dest": dest_path, "origins": list(policy.allowed_origins)})
        with open(dest_path, "wb") as f:
            f.write(b"OggS-fake-opus")
        return 14

    main.audio_url.fetch_audio_url = fake_fetch
    fake = install(FakePipeline())
    client = client_with_app()

    response = client.post(
        "/v1/audio/async/speech?task_id=t-url",
        data={"model": "Qwen/Qwen3-ASR-0.6B", "audio_url": "http://audio.example:18080/download/seg1.opus"},
    )
    record = settle(client, "t-url")
    used_path = fake.calls[0]["audio_path"]
    print(json.dumps({
        "submit": [response.status_code, response.json()["status"]],
        "result": [record["status"], json.loads(record["result"])["text"]],
        "fetched": fetched,
        "used_opus": used_path.endswith(".opus"),
        "used_path_matches": used_path == fetched[0]["dest"],
        "temp_removed": not os.path.exists(used_path),
    }))
    """
    answer = json.loads(_run(body))

    assert answer["submit"] == [200, "pending"]
    assert answer["result"] == ["success", "你好"]
    assert answer["fetched"] == [{
        "url": "http://audio.example:18080/download/seg1.opus",
        "dest": answer["fetched"][0]["dest"],
        "origins": ["http://audio.example:18080"],
    }]
    assert answer["used_opus"] is True
    assert answer["used_path_matches"] is True
    assert answer["temp_removed"] is True


def test_audio_url_and_file_both_missing_returns_400():
    body = """
    install(FakePipeline())
    client = client_with_app()
    response = client.post(
        "/v1/audio/async/speech?task_id=t-none",
        data={"model": "Qwen/Qwen3-ASR-0.6B"},
    )
    print(json.dumps([response.status_code, response.json()["error"]["type"]]))
    """
    assert json.loads(_run(body)) == [400, "invalid_request_error"]


def test_audio_url_download_failure_is_recorded_as_failed_and_cleans_temp_file():
    body = """
    attempted = []

    def failing_fetch(url, dest_path, policy):
        with open(dest_path, "wb") as f:
            f.write(b"partial")
        attempted.append(dest_path)
        raise main.audio_url.AudioUrlError("拒绝拉取非公网地址: audio.example -> 169.254.169.254")

    main.audio_url.fetch_audio_url = failing_fetch
    fake = install(FakePipeline())
    client = client_with_app()
    client.post(
        "/v1/audio/async/speech?task_id=t-fail",
        data={"model": "Qwen/Qwen3-ASR-0.6B", "audio_url": "http://audio.example:18080/download/seg.opus"},
    )
    record = settle(client, "t-fail")
    print(json.dumps([
        record["status"],
        record["error_code"],
        record["error"],
        os.path.exists(attempted[0]),
        fake.calls,
    ]))
    """
    status, error_code, error, temp_exists, pipeline_calls = json.loads(_run(body))

    assert status == "failed"
    assert error_code == "audio_url_error"
    assert "169.254.169.254" in error
    assert temp_exists is False
    assert pipeline_calls == []


def test_audio_url_download_does_not_hold_gpu_semaphore():
    """下载发生在获取 gpu_semaphore 之前：下载阻塞期间 GPU 槽位仍空闲、模型未调用。"""
    body = """
    import asyncio, threading
    started = threading.Event()
    release = threading.Event()

    def slow_fetch(url, dest_path, policy):
        started.set()
        release.wait(5.0)
        with open(dest_path, "wb") as f:
            f.write(b"OggS-fake-opus")
        return 14

    main.audio_url.fetch_audio_url = slow_fetch
    fake = install(FakePipeline())
    main.gpu_semaphore = asyncio.Semaphore(1)
    client = client_with_app()
    client.post(
        "/v1/audio/async/speech?task_id=t-slow",
        data={"model": "Qwen/Qwen3-ASR-0.6B", "audio_url": "http://audio.example:18080/download/seg.opus"},
    )
    assert started.wait(5.0)
    during = {
        "gpu_free": main.gpu_semaphore._value == 1,
        "active_gpu_requests": main.active_gpu_requests,
        "pipeline_calls": len(fake.calls),
    }
    release.set()
    record = settle(client, "t-slow")
    print(json.dumps([during, record["status"]]))
    """
    during, status = json.loads(_run(body))

    assert during == {"gpu_free": True, "active_gpu_requests": 0, "pipeline_calls": 0}
    assert status == "success"


def test_audio_url_log_line_redacts_query_string():
    body = """
    logs = []
    main.log = lambda *args, **kwargs: logs.append(" ".join(str(a) for a in args))

    def fake_fetch(url, dest_path, policy):
        with open(dest_path, "wb") as f:
            f.write(b"OggS-fake-opus")
        return 14

    main.audio_url.fetch_audio_url = fake_fetch
    install(FakePipeline())
    client = client_with_app()
    client.post(
        "/v1/audio/async/speech?task_id=t-log",
        data={
            "model": "Qwen/Qwen3-ASR-0.6B",
            "audio_url": "http://audio.example:18080/download/seg.opus?token=secret-123",
        },
    )
    record = settle(client, "t-log")
    print(json.dumps([record["status"], logs]))
    """
    status, logs = json.loads(_run(body))

    assert status == "success"
    assert any("audio_url" in line and "?***" in line for line in logs)
    assert all("secret-123" not in line for line in logs)


def test_multipart_submit_accepts_audio_url_and_rejects_both_missing():
    body = """
    boundary = "boundary123"

    def multipart(fields):
        chunks = []
        for name, value in fields.items():
            chunks.append(
                f'--{boundary}\\r\\n'
                f'Content-Disposition: form-data; name="{name}"\\r\\n\\r\\n'
                f'{value}\\r\\n'
            )
        chunks.append(f'--{boundary}--\\r\\n')
        return "".join(chunks).encode("utf-8")

    content_type = f"multipart/form-data; boundary={boundary}"
    request = main._multipart_submit(
        content_type,
        multipart({"model": "Qwen/Qwen3-ASR-0.6B", "audio_url": "http://audio.example:18080/download/seg1.opus"}),
    )
    url_ok = [request.audio_url, request.file_name, request.audio_path.endswith(".opus")]
    os.remove(request.audio_path)
    try:
        main._multipart_submit(content_type, multipart({"model": "Qwen/Qwen3-ASR-0.6B"}))
        missing = "accepted"
    except main.InvalidRequest as error:
        missing = error.error_type
    print(json.dumps([url_ok, missing]))
    """
    url_ok, missing = json.loads(_run(body))

    assert url_ok == ["http://audio.example:18080/download/seg1.opus", "seg1.opus", True]
    assert missing == "invalid_request_error"
