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
