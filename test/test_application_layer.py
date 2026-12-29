"""alignServer 应用层：提交与查询（纯同进程，直接在 request_codec / executor / task_store 上测）。

原先依赖子进程导入 main 只因 main 有顶层副作用；拆出 request_codec 后，
本文件不需加载 torch、不接管日志、也不需要任何进程级隔离。
"""

import asyncio
import json

import executor
import request_codec
import task_store
from fa_timestamp_validation import FaTimestampError


def test_loaded_request_is_pending_in_the_task_table():
    request = request_codec.load_request(
        b"RIFF0000WAVEfmt ",
        "chapter.wav",
        request_codec.TranscriptionForm(model="Qwen/Qwen3-ASR-0.6B"),
    )
    store = task_store.TaskStore()

    async def scenario():
        return await executor.Executor(store, _never_runs).submit("t1", request)

    record = asyncio.run(scenario())
    assert [record.task_id, record.status] == ["t1", "pending"]


async def _never_runs(task_id, payload):
    raise AssertionError("本用例不应执行任务体")


def test_query_returns_the_encoded_result_after_success():
    request = request_codec.load_request(
        b"RIFF0000WAVEfmt ",
        "chapter.wav",
        request_codec.TranscriptionForm(model="Qwen/Qwen3-ASR-0.6B"),
    )

    async def finish(task_id, payload):
        return json.dumps({"text": "你好"})

    operations = executor.Executor(task_store.TaskStore(), finish, on_failure=lambda *_: None)

    async def scenario():
        await operations.submit("t1", request)
        return await operations.wait("t1")

    record = asyncio.run(scenario())
    assert [record.status, json.loads(record.result)] == ["success", {"text": "你好"}]


def test_failed_task_reports_failed_with_a_readable_reason():
    request = request_codec.load_request(
        b"RIFF0000WAVEfmt ",
        "chapter.wav",
        request_codec.TranscriptionForm(model="Qwen/Qwen3-ASR-0.6B"),
    )

    async def broken(task_id, payload):
        raise FaTimestampError("时间戳校验未通过")

    operations = executor.Executor(task_store.TaskStore(), broken)

    async def scenario():
        await operations.submit("t1", request)
        return await operations.wait("t1")

    record = asyncio.run(scenario())
    assert record.status == "failed"
    assert record.error_code == "FaTimestampError"
    assert record.error == "时间戳校验未通过"


def test_invalid_model_is_rejected_before_it_reaches_the_task_table():
    store = task_store.TaskStore()
    try:
        request_codec.load_request(
            b"RIFF0000WAVEfmt ",
            "chapter.wav",
            request_codec.TranscriptionForm(model="no-such-model"),
        )
        raised = "accepted"
    except request_codec.InvalidRequest as error:
        raised = [error.error_type, store.task_ids()]

    assert raised == ["invalid_request_error", []]


def test_alignment_mode_requires_a_prompt():
    try:
        request_codec.load_request(
            b"RIFF0000WAVEfmt ",
            "chapter.wav",
            request_codec.TranscriptionForm(
                model=request_codec.VALID_ALIGNMENT_MODELS[0],
                response_format="verbose_json",
            ),
        )
        raised = "accepted"
    except request_codec.InvalidRequest as error:
        raised = error.error_type

    assert raised == "invalid_request_error"


def test_asr_json_result_keeps_only_text():
    request = request_codec.load_request(
        b"RIFF0000WAVEfmt ",
        "chapter.wav",
        request_codec.TranscriptionForm(model="Qwen/Qwen3-ASR-0.6B"),
    )
    assert request.result_payload({"text": "你好", "segments": []}) == {"text": "你好"}
