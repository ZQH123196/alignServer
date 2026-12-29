"""WS 入口挂进同进程 `create_app()` 装配：路由、启动校验、真实请求往返。

不再起子进程导入 main，也不再改写 env_config 的模块级全局缓存；
每个用例通过 `create_app()` 得到独立 FastAPI 应用与 AppRuntime。
"""

import contextlib
import json
import threading
import time
import warnings

import pytest
import uvicorn
import websockets.sync.client

import env_config
import main as main_entry
import request_codec
import runtime_observability
from app_factory import create_app
from env_config import AudioUrlPolicy, ServerEnv, StartupConfigError

pytestmark = [pytest.mark.ws]


def _env() -> ServerEnv:
    return ServerEnv(
        device="cpu",
        host="127.0.0.1",
        port=6008,
        asr_model_path="unused",
        fa_model_path="unused",
        dashscope_apikey="test-key",
        logging_file="/tmp/align-server-ws-test.log",
        audio_url_policy=AudioUrlPolicy(
            allowed_origins=(),
            timeout_seconds=5,
            max_bytes=1024 * 1024,
            total_timeout_seconds=30,
            allow_private_ips=False,
        ),
    )


def _header_of(raw):
    """头结束的位置：从左往右数括号深度，回到零处即头尾。"""
    depth, inside_string = 0, False
    for index, byte in enumerate(raw):
        if inside_string:
            inside_string = byte != 0x22
        elif byte == 0x22:
            inside_string = True
        elif byte == 0x7B:
            depth += 1
        elif byte == 0x7D:
            depth -= 1
            if depth == 0:
                return json.loads(raw[: index + 1])


def _call(client, operation_id, op, meta, body=b""):
    header = json.dumps({"v": 1, "id": operation_id, "op": op, "meta": meta, "length": len(body)})
    client.send(header.encode() + body)
    raw = client.recv()
    raw = raw if isinstance(raw, bytes) else raw.encode()
    return _header_of(raw)


@contextlib.contextmanager
def _serve(app, port):
    server = uvicorn.Server(
        uvicorn.Config(
            app,
            host="127.0.0.1",
            port=port,
            log_level="warning",
            lifespan="off",
            ws_max_size=None,
            ws_ping_interval=None,
        )
    )
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(3000):
        if server.started:
            break
        time.sleep(0.01)
    assert server.started, "uvicorn 未在 30 秒内就绪"
    try:
        yield server
    finally:
        server.should_exit = True


def _app_with_fake_task(fake_task, *, port):
    warnings.filterwarnings("ignore")
    app = create_app(_env())
    runtime = app.state.runtime
    runtime.executor._run = fake_task
    return app, runtime


def test_main_registers_the_websocket_route():
    """WS 路由挂在同一个 HTTP 应用的 `/ws` 上，不开第二个端口。"""
    app = create_app(_env())
    routes = sorted(getattr(route, "path", None) or "" for route in app.routes)
    assert "/ws" in routes


def test_startup_fails_when_the_websocket_protocol_library_is_missing():
    """缺 websockets 时启动校验失败，不留「服务起来了但 WS 不可用」。"""

    def missing_websockets():
        raise ModuleNotFoundError("No module named 'websockets'")

    with pytest.raises(StartupConfigError) as error:
        main_entry.run_startup_checks(
            env_loader=_env,
            lockfile_checker=lambda problems: None,
            device_checker=lambda device, problems: "CPU 回执",
            websockets_check=missing_websockets,
        )
    assert "websockets" in str(error.value)


def test_bootstrap_exits_with_code_1_and_fatal_block_when_startup_check_fails():
    """生产入口校验失败：FATAL 日志块 + exit code 1。"""
    captured = []
    original_log_block = runtime_observability.log_block
    runtime_observability.log_block = lambda lines, **kwargs: captured.extend(lines)
    try:
        with pytest.raises(SystemExit) as exited:
            main_entry.bootstrap(
                env_loader=lambda: (_ for _ in ()).throw(StartupConfigError(["缺少 websockets"])),
                lockfile_checker=lambda problems: None,
                device_checker=lambda device, problems: "",
                websockets_check=lambda: None,
                log_path_installer=lambda path: None,
            )
    finally:
        runtime_observability.log_block = original_log_block

    assert exited.value.code == 1
    assert any("启动检查未通过" in line for line in captured)
    assert any("websockets" in line for line in captured)


def test_submit_then_query_over_a_real_connection():
    """WS 上提交拿任务号，WS 上查得到终态与结果，全程走 create_app 装配的操作集。"""

    async def fake_task(task_id, request):
        return json.dumps({"text": "你好", "echo": len(request)}, ensure_ascii=False)

    app, _runtime = _app_with_fake_task(fake_task, port=47302)
    with _serve(app, 47302):
        with websockets.sync.client.connect(
            "ws://127.0.0.1:47302/ws", max_size=None, ping_interval=None
        ) as client:
            submitted = _call(client, "req-submit", "submit", {"task_id": "t-1"}, b"\x00raw bytes\xff")
            for _ in range(200):
                queried = _call(client, "req-query", "query", {"task_id": "t-1"})
                if queried["status"] == "success":
                    break
                time.sleep(0.01)
            pinged = _call(client, "req-ping", "ping", {})

    assert submitted == {"task_id": "t-1", "status": "pending", "id": "req-submit", "length": 0}
    assert queried["status"] == "success"
    assert json.loads(queried["result"]) == {"text": "你好", "echo": len(b"\x00raw bytes\xff")}
    assert pinged == {"op": "pong", "id": "req-ping", "length": 0}


def test_submit_of_a_multipart_body_builds_the_same_request_as_http():
    """multipart 体经 WS 进来：字段、文件名与音频都进 `AlignmentRequest`，与 HTTP 同一裁决。"""

    async def fake_task(task_id, request):
        with open(request.audio_path, "rb") as audio_file:
            audio = audio_file.read()
        return json.dumps(
            {
                "task_id": task_id,
                "mode": request.mode,
                "file_name": request.file_name,
                "prompt": request.prompt,
                "language": request.language,
                "response_format": request.response_format,
                "audio": audio.decode("utf-8"),
            },
            ensure_ascii=False,
        )

    boundary = "ws-multipart-boundary"

    def part(name, value, filename=None, content_type=None):
        head = f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"'
        if filename is not None:
            head += f'; filename="{filename}"'
        head += "\r\n"
        if content_type is not None:
            head += f"Content-Type: {content_type}\r\n"
        head += "\r\n"
        return head.encode() + value + b"\r\n"

    audio = b"RIFF0000WAVEfmt "
    multipart_body = (
        part("file", audio, "chapter.wav", "audio/wav")
        + part("model", request_codec.VALID_ALIGNMENT_MODELS[0].encode())
        + part("prompt", "第4章 家族".encode())
        + part("response_format", b"verbose_json")
        + f"--{boundary}--\r\n".encode()
    )

    app, _runtime = _app_with_fake_task(fake_task, port=47303)
    with _serve(app, 47303):
        with websockets.sync.client.connect(
            "ws://127.0.0.1:47303/ws", max_size=None, ping_interval=None
        ) as client:
            meta = {
                "task_id": "t-multipart",
                "headers": {"Content-Type": f"multipart/form-data; boundary={boundary}"},
            }
            submitted = _call(client, "req-submit", "submit", meta, multipart_body)
            for _ in range(200):
                queried = _call(client, "req-query", "query", {"task_id": "t-multipart"})
                if queried["status"] in ("success", "failed"):
                    break
                time.sleep(0.01)

    assert submitted == {"task_id": "t-multipart", "status": "pending", "id": "req-submit", "length": 0}
    assert queried["status"] == "success"
    assert json.loads(queried["result"]) == {
        "task_id": "t-multipart",
        "mode": "ASR+ForcedAligner",
        "file_name": "chapter.wav",
        "prompt": "第4章 家族",
        "language": None,
        "response_format": "verbose_json",
        "audio": "RIFF0000WAVEfmt ",
    }


def test_multipart_submit_missing_model_replies_an_error_frame():
    """multipart 缺 model：立刻回错误帧，不进入任务表，不让调用方等到超时。"""
    boundary = "ws-multipart-boundary"

    def part(name, value, filename=None):
        head = f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"'
        if filename is not None:
            head += f'; filename="{filename}"'
        head += "\r\n\r\n"
        return head.encode() + value + b"\r\n"

    multipart_body = part("file", b"RIFF0000WAVEfmt ", "chapter.wav") + f"--{boundary}--\r\n".encode()

    async def never_runs(task_id, request):
        raise AssertionError("不应执行任务")

    app, runtime = _app_with_fake_task(never_runs, port=47304)
    with _serve(app, 47304):
        with websockets.sync.client.connect(
            "ws://127.0.0.1:47304/ws", max_size=None, ping_interval=None
        ) as client:
            meta = {
                "task_id": "t-bad",
                "headers": {"Content-Type": f"multipart/form-data; boundary={boundary}"},
            }
            rejected = _call(client, "req-reject", "submit", meta, multipart_body)

    assert rejected == {
        "status": "error",
        "error": "The 'model' parameter is required.",
        "id": "req-reject",
        "length": 0,
    }
    assert runtime.tasks.task_ids() == []
