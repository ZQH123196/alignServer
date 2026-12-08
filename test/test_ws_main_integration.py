"""WS 入口挂进 `main`：路由、启动期依赖检查、真实请求往返。

`main` 的导入会加载 torch、填充配置缓存、接管日志，副作用不可逆。故碰 `main`
的用例一律起子进程跑，不去污染同进程的其他用例。

属慢测试：每个用例起一个子进程导入 main，各约 5 秒，慢在 torch 等重依赖的导入。
WS 往返另走真 socket 回环。
"""

import json
import subprocess
import sys
import textwrap
import threading
from pathlib import Path

import pytest

pytestmark = [pytest.mark.imports_main, pytest.mark.ws]

_PROJECT_ROOT = Path(__file__).resolve().parent.parent

# lifespan 会加载真实模型权重（约 45 秒）。这些用例只验网络层的接线，
# 故照 test_http_async_endpoint 的做法把启动检查与 lifespan 换成空实现。
_PRELUDE = """
import json, os, sys, tempfile, threading
sys.path.insert(0, {root!r})
os.environ["LOGGING_FILE"] = tempfile.mkdtemp() + "/alignServer.log"
os.environ["dashscope_apikey"] = "test-key"
import env_config
env_config.check_lockfile = lambda problems: None
env_config.check_device_capability = lambda device, problems: ""
env_config._check_model_path = lambda name, value, problems: None


def _header_of(raw):
    '''头结束的位置：从左往右数括号深度，回到零处即头尾。'''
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
                return json.loads(raw[:index + 1])


def call(client, operation_id, op, meta, body=b""):
    header = json.dumps({{"v": 1, "id": operation_id, "op": op, "meta": meta, "length": len(body)}})
    client.send(header.encode() + body)
    raw = client.recv()
    raw = raw if isinstance(raw, bytes) else raw.encode()
    return _header_of(raw)
"""


def _run(body: str) -> str:
    """在子进程里跑一段用 `main` 的代码，返回它的最后一行输出。"""
    source = _PRELUDE.format(root=str(_PROJECT_ROOT)) + textwrap.dedent(body)
    completed = subprocess.run(
        [sys.executable, "-c", source],
        cwd=str(_PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    return completed.stdout.strip().splitlines()[-1]


def test_main_registers_the_websocket_route():
    """WS 路由挂在同一个 HTTP 应用的 `/ws` 上，不开第二个端口。"""
    body = """
    import main
    routes = sorted(getattr(route, "path", None) or "" for route in main.app.routes)
    print(json.dumps(routes))
    """
    routes = json.loads(_run(body))

    assert "/ws" in routes


def test_startup_fails_when_the_websocket_protocol_library_is_missing():
    """缺 websockets 时启动即失败，不留「服务起来了但 WS 不可用」。"""
    body = """
    import sys
    sys.modules["websockets"] = None
    import main
    """
    completed = subprocess.run(
        [sys.executable, "-c", _PRELUDE.format(root=str(_PROJECT_ROOT)) + textwrap.dedent(body)],
        cwd=str(_PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=300,
    )

    assert completed.returncode != 0
    assert "websockets" in completed.stdout + completed.stderr


def test_submit_then_query_over_a_real_connection():
    """WS 上提交拿任务号，WS 上查得到终态与结果，全程走 main 装配的操作集。"""
    body = """
    import json, time
    import main, uvicorn
    import websockets.sync.client

    async def fake_task(task_id, request):
        return json.dumps({"text": "你好", "echo": len(request)}, ensure_ascii=False)

    main._TASKS_EXECUTOR._run = fake_task

    # 起真的 app：路由、握手、帧都由 ASGI 服务器处理，不经单独监听的入口。
    server = uvicorn.Server(uvicorn.Config(
        main.app, host="127.0.0.1", port=47302, log_level="warning", lifespan="off",
        ws_max_size=None, ws_ping_interval=None))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(3000):
        if server.started:
            break
        time.sleep(0.01)
    assert server.started, "uvicorn 未在 30 秒内就绪"

    try:
        with websockets.sync.client.connect(
            "ws://127.0.0.1:47302/ws", max_size=None, ping_interval=None
        ) as client:
            submitted = call(client, "req-submit", "submit", {"task_id": "t-1"}, b"\\x00raw bytes\\xff")
            for _ in range(200):
                queried = call(client, "req-query", "query", {"task_id": "t-1"})
                if queried["status"] == "success":
                    break
                time.sleep(0.01)
            pinged = call(client, "req-ping", "ping", {})
        print(json.dumps({"submitted": submitted, "queried": queried, "pinged": pinged}, ensure_ascii=False))
    finally:
        server.should_exit = True
    """
    answer = json.loads(_run(body))

    assert answer["submitted"] == {"task_id": "t-1", "status": "pending", "id": "req-submit", "length": 0}
    assert answer["queried"]["status"] == "success"
    assert json.loads(answer["queried"]["result"]) == {"text": "你好", "echo": len(b"\x00raw bytes\xff")}
    assert answer["pinged"] == {"op": "pong", "id": "req-ping", "length": 0}


def test_submit_of_a_multipart_body_builds_the_same_request_as_http():
    """multipart 体经 WS 进来：字段、文件名与音频都进 `AlignmentRequest`，与 HTTP 同一裁决。"""
    body = """
    import json, time
    import main, uvicorn
    import websockets.sync.client

    async def fake_task(task_id, request):
        with open(request.audio_path, "rb") as audio_file:
            audio = audio_file.read()
        return json.dumps({
            "task_id": task_id,
            "mode": request.mode,
            "file_name": request.file_name,
            "prompt": request.prompt,
            "language": request.language,
            "response_format": request.response_format,
            "audio": audio.decode("utf-8"),
        }, ensure_ascii=False)

    main._TASKS_EXECUTOR._run = fake_task

    boundary = "ws-multipart-boundary"

    def part(name, value, filename=None, content_type=None):
        head = f'--{boundary}\\r\\nContent-Disposition: form-data; name="{name}"'
        if filename is not None:
            head += f'; filename="{filename}"'
        head += "\\r\\n"
        if content_type is not None:
            head += f"Content-Type: {content_type}\\r\\n"
        head += "\\r\\n"
        return head.encode() + value + b"\\r\\n"

    audio = "RIFF0000WAVEfmt ".encode()
    multipart_body = (
        part("file", audio, "chapter.wav", "audio/wav")
        + part("model", main.VALID_ALIGNMENT_MODELS[0].encode())
        + part("prompt", "第4章 家族".encode())
        + part("response_format", b"verbose_json")
        + f"--{boundary}--\\r\\n".encode()
    )

    server = uvicorn.Server(uvicorn.Config(
        main.app, host="127.0.0.1", port=47303, log_level="warning", lifespan="off",
        ws_max_size=None, ws_ping_interval=None))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(3000):
        if server.started:
            break
        time.sleep(0.01)
    assert server.started, "uvicorn 未在 30 秒内就绪"

    try:
        with websockets.sync.client.connect(
            "ws://127.0.0.1:47303/ws", max_size=None, ping_interval=None
        ) as client:
            meta = {
                "task_id": "t-multipart",
                "headers": {"Content-Type": f"multipart/form-data; boundary={boundary}"},
            }
            submitted = call(client, "req-submit", "submit", meta, multipart_body)
            for _ in range(200):
                queried = call(client, "req-query", "query", {"task_id": "t-multipart"})
                if queried["status"] in ("success", "failed"):
                    break
                time.sleep(0.01)
        print(json.dumps({"submitted": submitted, "queried": queried}, ensure_ascii=False))
    finally:
        server.should_exit = True
    """
    answer = json.loads(_run(body))

    assert answer["submitted"] == {"task_id": "t-multipart", "status": "pending", "id": "req-submit", "length": 0}
    assert answer["queried"]["status"] == "success"
    assert json.loads(answer["queried"]["result"]) == {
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
    body = """
    import json, time
    import main, uvicorn
    import websockets.sync.client

    boundary = "ws-multipart-boundary"

    def part(name, value, filename=None):
        head = f'--{boundary}\\r\\nContent-Disposition: form-data; name="{name}"'
        if filename is not None:
            head += f'; filename="{filename}"'
        head += "\\r\\n\\r\\n"
        return head.encode() + value + b"\\r\\n"

    multipart_body = part("file", b"RIFF0000WAVEfmt ", "chapter.wav") + f"--{boundary}--\\r\\n".encode()

    server = uvicorn.Server(uvicorn.Config(
        main.app, host="127.0.0.1", port=47304, log_level="warning", lifespan="off",
        ws_max_size=None, ws_ping_interval=None))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(3000):
        if server.started:
            break
        time.sleep(0.01)
    assert server.started, "uvicorn 未在 30 秒内就绪"

    try:
        with websockets.sync.client.connect(
            "ws://127.0.0.1:47304/ws", max_size=None, ping_interval=None
        ) as client:
            meta = {
                "task_id": "t-bad",
                "headers": {"Content-Type": f"multipart/form-data; boundary={boundary}"},
            }
            rejected = call(client, "req-reject", "submit", meta, multipart_body)
        print(json.dumps({"rejected": rejected, "tasks": main._TASKS.task_ids()}, ensure_ascii=False))
    finally:
        server.should_exit = True
    """
    answer = json.loads(_run(body))

    assert answer["rejected"] == {
        "status": "error",
        "error": "The 'model' parameter is required.",
        "id": "req-reject",
        "length": 0,
    }
    assert answer["tasks"] == []
