"""alignServer 应用层：提交与查询。

怕的是：端点又退回「一路同步到底」，任务不进任务表；
或者模型报错时查询拿不到 failed 与原因。

这些用例都跑在子进程里。alignServer 的 main 一导入就加载 torch、
填充 env_config 的模块级配置缓存、接管日志输出；同进程的其他用例
（env_config / async_logging 的契约用例）会被这些副作用改写前提。
子进程让每个用例都从干净状态开始。

属慢测试：每个用例起一个子进程导入 main，各约 5 秒，慢在 torch 等重依赖的导入。
不走共享进程，是因为 torch 与日志接管都无法在进程内复原。
"""

import json
import subprocess
import sys
import textwrap
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent

_PRELUDE = """
import os, sys, tempfile
sys.path.insert(0, {root!r})
os.environ["LOGGING_FILE"] = tempfile.mkdtemp() + "/alignServer.log"
os.environ["dashscope_apikey"] = "test-key"
import env_config
env_config.check_lockfile = lambda problems: None
env_config.check_device_capability = lambda device, problems: ""
env_config._check_model_path = lambda name, value, problems: None
import main, task_store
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


def test_loaded_request_is_pending_in_the_task_table():
    body = """
    import asyncio, json
    request = main.load_request(b"RIFF0000WAVEfmt ", "chapter.wav",
                                main.TranscriptionForm(model="Qwen/Qwen3-ASR-0.6B"))

    async def scenario():
        return await main._TASKS_EXECUTOR.submit("t1", request)

    record = asyncio.run(scenario())
    print(json.dumps([record.task_id, record.status]))
    """
    assert json.loads(_run(body)) == ["t1", "pending"]


def test_query_returns_the_encoded_result_after_success():
    body = """
    import asyncio, json
    request = main.load_request(b"RIFF0000WAVEfmt ", "chapter.wav",
                                main.TranscriptionForm(model="Qwen/Qwen3-ASR-0.6B"))

    async def finish(task_id, payload):
        return json.dumps({"text": "你好"})

    main._TASKS_EXECUTOR = main.executor.Executor(main._TASKS, finish)

    async def scenario():
        await main._TASKS_EXECUTOR.submit("t1", request)
        return await main._TASKS_EXECUTOR.wait("t1")

    record = asyncio.run(scenario())
    print(json.dumps([record.status, json.loads(record.result)]))
    """
    assert json.loads(_run(body)) == ["success", {"text": "你好"}]


def test_failed_task_reports_failed_with_a_readable_reason():
    body = """
    import asyncio, json
    from fa_timestamp_validation import FaTimestampError
    request = main.load_request(b"RIFF0000WAVEfmt ", "chapter.wav",
                                main.TranscriptionForm(model="Qwen/Qwen3-ASR-0.6B"))

    async def broken(task_id, payload):
        raise FaTimestampError("时间戳校验未通过")

    main._TASKS_EXECUTOR = main.executor.Executor(main._TASKS, broken)

    async def scenario():
        await main._TASKS_EXECUTOR.submit("t1", request)
        return await main._TASKS_EXECUTOR.wait("t1")

    record = asyncio.run(scenario())
    print(json.dumps([record.status, record.error_code, record.error]))
    """
    # 类型与原因分两个字段：不再断言 error 的首行是类型。
    assert json.loads(_run(body)) == [
        "failed",
        "FaTimestampError",
        "时间戳校验未通过",
    ]


def test_invalid_model_is_rejected_before_it_reaches_the_task_table():
    body = """
    import json
    try:
        main.load_request(b"RIFF0000WAVEfmt ", "chapter.wav",
                          main.TranscriptionForm(model="no-such-model"))
        print(json.dumps("accepted"))
    except main.InvalidRequest as error:
        print(json.dumps([error.error_type, main._TASKS.task_ids()]))
    """
    assert json.loads(_run(body)) == ["invalid_request_error", []]


def test_alignment_mode_requires_a_prompt():
    body = """
    import json
    try:
        main.load_request(
            b"RIFF0000WAVEfmt ", "chapter.wav",
            main.TranscriptionForm(model=main.VALID_ALIGNMENT_MODELS[0], response_format="verbose_json"),
        )
        print(json.dumps("accepted"))
    except main.InvalidRequest as error:
        print(json.dumps(error.error_type))
    """
    assert json.loads(_run(body)) == "invalid_request_error"


def test_asr_json_result_keeps_only_text():
    body = """
    import json
    request = main.load_request(b"RIFF0000WAVEfmt ", "chapter.wav",
                                main.TranscriptionForm(model="Qwen/Qwen3-ASR-0.6B"))
    print(json.dumps(request.result_payload({"text": "你好", "segments": []})))
    """
    assert json.loads(_run(body)) == {"text": "你好"}
