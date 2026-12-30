"""本服务在 WS 上的操作集：submit / query / queryBatch / download / ping。

网络层 `ws_endpoint.py` 不认识业务。本文件把应用层（`executor.Executor`）的处理函数
装成一张注册表交给它，业务体与 HTTP 端点共用同一份。

怕的是：WS 入口自己另写一套业务，两条入口对状态与结果的理解漂移。

提交体按帧头 `meta.headers` 里的 Content-Type 分两种形态：
- `multipart/form-data`：交给装配方注入的 `build_multipart_payload` 解析并构造请求对象
  （对齐服务用 `python-multipart`，见 `main._multipart_submit`）。
- 其余（含 `application/json`）：原始字节原样交给应用层（TTS 服务）。
两个服务的本文件逐字节相同，差异只在装配时注入的处理函数。
"""

import json
from pathlib import Path
from typing import Callable
from urllib.parse import unquote

import executor
import ws_endpoint

_MULTIPART_MEDIA_TYPE = "multipart/form-data"

MultipartPayloadBuilder = Callable[[str, bytes], object]
"""multipart 提交体的构造器：`(content_type, body) → 应用层载荷`。"""

TaskIdNormalizer = Callable[[str], str]
"""任务号归一化回调：`原始任务号 → 规范化后的任务号`。"""

DeleteArtifact = Callable[[str], object]
"""产物删除回调：`任务号 → 删除结果`。未注入的服务不注册 WS `delete` 操作。"""


def _content_type_of(meta: dict) -> str:
    """帧头 `meta.headers` 里的 Content-Type。头名大小写不敏感，缺省为空串。"""
    headers = meta.get("headers")
    if not isinstance(headers, dict):
        return ""
    for name, value in headers.items():
        if isinstance(name, str) and name.lower() == "content-type" and isinstance(value, str):
            return value
    return ""


def _is_multipart(content_type: str) -> bool:
    """媒体类型部分是 multipart/form-data 才算；boundary 等参数不参与判断。"""
    return content_type.split(";", 1)[0].strip().lower() == _MULTIPART_MEDIA_TYPE


def _query(executor_instance: executor.Executor, meta: dict) -> dict:
    """单条查询。任务号缺失时按未知任务回报，不造记录。"""
    return executor_instance.query(meta.get("task_id") or "").as_mapping()


def _query_batch(executor_instance: executor.Executor, body: bytes | None) -> dict:
    """批量查询。任务号在请求体里，不放帧头：`{"task_ids": [...]}`。

    任务号是业务字段。网络层只搬运体，本文件从体里取。
    """
    request = json.loads(body or b"{}")
    return {"results": [record.as_mapping() for record in executor_instance.query_many(request.get("task_ids") or [])]}


def _normalize_task_id(meta: dict, normalize_task_id: TaskIdNormalizer | None) -> str:
    task_id = meta.get("task_id")
    if not task_id:
        raise ValueError("task_id is required and must be non-empty")
    if normalize_task_id is not None:
        task_id = normalize_task_id(task_id)
        if not task_id:
            raise ValueError("task_id is required and must be non-empty")
    return task_id


async def _submit(
    executor_instance: executor.Executor,
    meta: dict,
    body: bytes | None,
    build_multipart_payload: MultipartPayloadBuilder | None,
    normalize_task_id: TaskIdNormalizer | None = None,
) -> dict:
    """提交：任务号在头上，请求体在二进制体里。

    multipart 体交给装配方注入的构造器；其余体原样交给应用层。
    装配方注入了 `normalize_task_id` 时，非空任务号在进入执行器前先归一化。
    """
    task_id = _normalize_task_id(meta, normalize_task_id)
    content_type = _content_type_of(meta)
    if _is_multipart(content_type):
        if build_multipart_payload is None:
            raise ValueError("本服务不接受 multipart 提交")
        payload = build_multipart_payload(content_type, body or b"")
    else:
        payload = body or b""
    record = await executor_instance.submit(task_id, payload)
    return {"task_id": record.task_id, "status": record.status}


def _delete(
    meta: dict,
    normalize_task_id: TaskIdNormalizer | None,
    delete_artifact: DeleteArtifact,
) -> dict:
    """删除产物：任务号在头上，实际删除动作由装配方注入的回调完成。"""
    task_id = _normalize_task_id(meta, normalize_task_id)
    return {"task_id": task_id, "deleted": delete_artifact(task_id)}


def build_operations(
    executor_instance: executor.Executor,
    read_chunks,
    build_multipart_payload: MultipartPayloadBuilder | None = None,
    normalize_task_id: TaskIdNormalizer | None = None,
    delete_artifact: DeleteArtifact | None = None,
) -> dict:
    """装出 WS 入口的操作表。业务处理函数全部来自应用层，本文件只做转接。

    `read_chunks(path)` 由调用方注入：本文件不决定产物放在哪、也不认识 HTTP 的下载地址。

    `build_multipart_payload` 同样由调用方注入：只有接受 multipart 提交的服务需要给。
    不给时收到 multipart 体即报错，不猜它的含义。

    `normalize_task_id` 可选：注入后在提交/删除进入执行器前统一规范化任务号，
    保证同一任务号经不同入口落到同一任务键；不给时保持原样。

    `delete_artifact` 可选：注入后注册 WS `delete` 操作；不给时操作表不含该项，
    调用方收到 `unknown_operation`，不猜本服务是否支持删除。
    """

    async def submit(operation_id, meta, body):
        return {
            "text": await _submit(
                executor_instance,
                meta,
                body,
                build_multipart_payload,
                normalize_task_id,
            )
        }

    async def query(operation_id, meta, body):
        return {"text": _query(executor_instance, meta)}

    async def query_batch(operation_id, meta, body):
        return {"text": _query_batch(executor_instance, body)}

    async def download(operation_id, meta, body):
        return {"chunks": read_chunks(Path(unquote(meta["path"])))}

    async def ping(operation_id, meta, body):
        return {"text": {"op": "pong"}}

    operations = {
        "submit": submit,
        "query": query,
        "queryBatch": query_batch,
        "download": download,
        "ping": ping,
    }
    if delete_artifact is not None:
        async def delete(operation_id, meta, body):
            return {"text": _delete(meta, normalize_task_id, delete_artifact)}

        operations["delete"] = delete
    return operations


def read_file_chunks(path: Path):
    """按网络层约定的块大小读文件。块大小只在 `ws_endpoint.CHUNK_SIZE` 一处。"""
    with path.open("rb") as file:
        while chunk := file.read(ws_endpoint.CHUNK_SIZE):
            yield chunk
