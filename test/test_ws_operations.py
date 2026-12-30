"""本服务 WS 操作集：submit / query / queryBatch / download / ping。

怕的是：WS 入口另写一套业务，与 HTTP 端点对状态与结果的理解漂移；
下载分块弄坏产物；操作集缺项，客户端对着空表发请求。

操作集由 `main` 装配后交给网络层。本文件只观察注册表里的处理函数，
因此不导入 `main`（`main` 的导入期副作用会污染同进程其他用例）。
"""

import asyncio
import json
import threading

import pytest

import executor
import task_store
import ws_endpoint
import ws_operations


def _run(coroutine):
    return asyncio.run(coroutine)


def _call(operations: dict, op: str, meta: dict | None = None, body: bytes | None = None) -> dict:
    """调一次操作处理函数，返回它交给网络层的响应。"""
    return _run(operations[op]("req-1", meta or {}, body))


async def _never_runs(task_id, payload):
    raise AssertionError("本用例不应真的执行任务体")


def _executor(run=None):
    return executor.Executor(task_store.TaskStore(), run or _never_runs)


def _operations(read_chunks=ws_operations.read_file_chunks) -> dict:
    """默认用真实的按块读文件，块的划分因此由被测代码决定。"""
    return ws_operations.build_operations(_executor(), read_chunks)


def test_operation_set_is_exactly_the_five_operations():
    """操作集就是这五项，多一项少一项都要能被发现。"""
    assert sorted(_operations()) == sorted(["submit", "query", "queryBatch", "download", "ping"])


def test_ping_answers_pong():
    """心跳由客户端发起，服务端只回 pong，不主动发。"""
    assert _call(_operations(), "ping") == {"text": {"op": "pong"}}


def test_submit_returns_task_number_before_the_task_runs():
    """提交立刻返回待执行。任务体卡着，提交也已经返回。"""
    gate = threading.Event()
    store = task_store.TaskStore()

    async def blocked(task_id, payload):
        await asyncio.to_thread(gate.wait, 30.0)
        return "unused"

    async def scenario():
        operations = ws_operations.build_operations(executor.Executor(store, blocked), lambda path: [])
        answer = await operations["submit"]("req-1", {"task_id": "t-1"}, b'{"input": "hi"}')
        # 任务体此刻还卡在 gate 上，提交已经返回：这就证明了「不等执行」。
        while store.query("t-1").status != task_store.RUNNING:
            await asyncio.sleep(0.005)
        during_run = store.query("t-1")
        gate.set()
        return answer["text"], during_run

    answer, during_run = _run(scenario())

    assert answer == {"task_id": "t-1", "status": "pending"}
    assert during_run.status == task_store.RUNNING


def test_submit_hands_the_binary_body_to_the_application_layer():
    """请求体原样交给任务体，WS 入口不解读也不改写它。"""
    store = task_store.TaskStore()
    received = []

    async def recording(task_id, payload):
        received.append(payload)
        return "ok"

    async def scenario():
        operations = ws_operations.build_operations(executor.Executor(store, recording), lambda path: [])
        await operations["submit"]("req-1", {"task_id": "t-1"}, b"RIFF\x00\xffWAVE")
        await operations["query"]("req-2", {"task_id": "t-1"}, None)
        while store.query("t-1").status != task_store.SUCCESS:
            await asyncio.sleep(0.005)

    _run(scenario())

    assert received == [b"RIFF\x00\xffWAVE"]


def test_submit_builds_a_multipart_body_with_the_injected_builder():
    """Content-Type 是 multipart 时交给注入的构造器，载荷用它返回的请求对象。"""
    store = task_store.TaskStore()
    received = []
    built = []

    async def recording(task_id, payload):
        received.append(payload)
        return "ok"

    def build(content_type, body):
        built.append((content_type, body))
        return {"built": True}

    async def scenario():
        operations = ws_operations.build_operations(executor.Executor(store, recording), lambda path: [], build)
        await operations["submit"](
            "req-1",
            {"task_id": "t-1", "headers": {"Content-Type": "multipart/form-data; boundary=x"}},
            b"raw multipart bytes",
        )
        while store.query("t-1").status != task_store.SUCCESS:
            await asyncio.sleep(0.005)

    _run(scenario())

    assert built == [("multipart/form-data; boundary=x", b"raw multipart bytes")]
    assert received == [{"built": True}]


def test_submit_treats_the_content_type_header_name_case_insensitively():
    """HTTP 头名大小写不敏感；构造器不能因头写成小写就收不到 multipart 体。"""
    built = []

    def build(content_type, body):
        built.append(content_type)
        return b"built"

    async def scenario():
        operations = ws_operations.build_operations(_executor(), lambda path: [], build)
        await operations["submit"](
            "req-1",
            {"task_id": "t-1", "headers": {"content-type": "multipart/form-data; boundary=x"}},
            b"raw",
        )

    _run(scenario())

    assert built == ["multipart/form-data; boundary=x"]


def test_submit_rejects_a_multipart_body_when_no_builder_is_injected():
    """没注入构造器的服务不接受 multipart，不猜它的含义。"""
    with pytest.raises(ValueError):
        _run(_operations()["submit"](
            "req-1",
            {"task_id": "t-1", "headers": {"Content-Type": "multipart/form-data; boundary=x"}},
            b"raw",
        ))


def test_submit_without_task_number_is_rejected():
    """任务号是必填项。缺了就报错，不凭空造任务。"""
    with pytest.raises(ValueError):
        _run(_operations()["submit"]("req-1", {}, b"{}"))


def test_query_reads_the_task_table_of_the_application_layer():
    """查询读的是应用层任务表：WS 入口不自建状态。"""
    store = task_store.TaskStore()
    store.submit("t-1", b"")
    store.finish("t-1", '{"text": "你好"}')
    operations = ws_operations.build_operations(executor.Executor(store, _never_runs), lambda path: [])

    answer = _call(operations, "query", {"task_id": "t-1"})["text"]

    assert answer == {
        "task_id": "t-1",
        "status": "success",
        "result": '{"text": "你好"}',
        "error": None,
        "error_code": None,
    }


def test_unknown_task_queries_as_failed_with_reason():
    """没接过的任务号按失败回报，原因写在 result 上。"""
    answer = _call(_operations(), "query", {"task_id": "never-seen"})["text"]

    assert (answer["status"], answer["result"]) == ("failed", task_store.TASK_NOT_FOUND_RESULT)


def test_query_batch_reads_task_ids_from_the_body_in_requested_order():
    """批量查询从请求体读任务号，按请求顺序返回，未知任务逐条标失败。

    帧头里的同名键不参与判定：任务号是业务字段，只认体。
    """
    store = task_store.TaskStore()
    store.submit("t-1", b"")
    store.submit("t-2", b"")
    operations = ws_operations.build_operations(executor.Executor(store, _never_runs), lambda path: [])

    body = json.dumps({"task_ids": ["t-2", "t-gone", "t-1"]}).encode()
    answer = _call(operations, "queryBatch", {"task_ids": ["t-1"]}, body)["text"]

    assert [record["task_id"] for record in answer["results"]] == ["t-2", "t-gone", "t-1"]
    assert answer["results"][1]["status"] == task_store.FAILED


def test_download_pushes_the_artifact_in_fixed_size_chunks(tmp_path):
    """下载：块大小固定，拼起来与文件一致。"""
    payload = bytes(range(256)) * ((ws_endpoint.CHUNK_SIZE // 256) * 2) + b"tail"
    artifact = tmp_path / "aligned.json"
    artifact.write_bytes(payload)

    chunks = list(_call(_operations(), "download", {"path": str(artifact)})["chunks"])

    assert [len(chunk) for chunk in chunks] == [ws_endpoint.CHUNK_SIZE, ws_endpoint.CHUNK_SIZE, 4]
    assert b"".join(chunks) == payload


def test_download_reads_the_file_lazily():
    """分块是边读边发，不把整个产物先读进内存。"""
    reads = []

    def recording(path):
        reads.append(path)
        return []

    operations = ws_operations.build_operations(_executor(), recording)

    _call(operations, "download", {"path": "/artifacts/aligned.json"})

    assert [str(path) for path in reads] == ["/artifacts/aligned.json"]


def test_download_decodes_the_percent_encoded_path():
    """URL 路径里的百分号编码在交给读取函数前解开，中文产物名能对上盘上文件。"""
    reads = []
    operations = ws_operations.build_operations(_executor(), lambda path: reads.append(path) or [])

    _call(operations, "download", {"path": "/download/%E4%B8%AD%E6%96%87.opus"})

    assert [str(path) for path in reads] == ["/download/中文.opus"]


def test_submit_normalizes_task_id_when_callback_injected():
    """装配方注入归一化回调后，任务号在进入执行器前先归一化。"""
    store = task_store.TaskStore()
    received = []

    async def recording(task_id, payload):
        received.append(task_id)
        return "ok"

    async def scenario():
        executor_instance = executor.Executor(store, recording)
        operations = ws_operations.build_operations(
            executor_instance,
            lambda path: [],
            normalize_task_id=lambda raw: raw.replace("\\", "/").split("/")[-1].removesuffix(".wav"),
        )
        record = await operations["submit"](
            "req-1",
            {"task_id": "../x.wav"},
            b'{"input": "hi"}',
        )
        while store.query("x").status != task_store.SUCCESS:
            await asyncio.sleep(0.005)
        return record

    record = _run(scenario())

    assert record == {"text": {"task_id": "x", "status": "pending"}}
    assert received == ["x"]


def test_submit_rejects_task_id_that_normalizes_to_empty():
    """归一化后为空的任务号同样拒绝，不凭空建任务。"""
    operations = ws_operations.build_operations(
        _executor(),
        lambda path: [],
        normalize_task_id=lambda raw: "",
    )

    with pytest.raises(ValueError):
        _run(operations["submit"]("req-1", {"task_id": "../x.wav"}, b"{}"))


def test_delete_operation_is_registered_only_when_callback_is_injected():
    """未注入删除回调的服务不暴露 delete；注入后按协议调用并回传删除结果。"""
    assert "delete" not in _operations()

    calls = []

    def delete_artifact(task_id):
        calls.append(task_id)
        return [f"{task_id}.opus"]

    operations = ws_operations.build_operations(
        _executor(),
        lambda path: [],
        normalize_task_id=lambda raw: raw.strip(),
        delete_artifact=delete_artifact,
    )
    answer = _call(operations, "delete", {"task_id": " t-1 "})

    assert calls == ["t-1"]
    assert answer == {"text": {"task_id": "t-1", "deleted": ["t-1.opus"]}}


def test_delete_rejects_missing_task_id():
    operations = ws_operations.build_operations(
        _executor(),
        lambda path: [],
        delete_artifact=lambda task_id: [],
    )

    with pytest.raises(ValueError):
        _call(operations, "delete", {})


def test_submit_keeps_raw_task_id_when_no_normalizer_is_injected():
    """未注入归一化回调时行为不变，任务号原样进入执行器。"""
    store = task_store.TaskStore()
    received = []

    async def recording(task_id, payload):
        received.append(task_id)
        return "ok"

    async def scenario():
        executor_instance = executor.Executor(store, recording)
        operations = ws_operations.build_operations(executor_instance, lambda path: [])
        record = await operations["submit"]("req-1", {"task_id": "raw-id"}, b"{}")
        await executor_instance.drain()
        return record

    record = _run(scenario())

    assert record["text"]["task_id"] == "raw-id"
    assert received == ["raw-id"]
