"""WS 入口的网络层。

它不认识业务，只认识一张注册表：操作名 → 处理函数。
处理函数由调用方的装配函数注入，本文件不 import 任何业务模块。

本文件在网络层的职责只有四件事：
1. 接受 WebSocket 连接与握手。
2. 解帧：JSON 头 + 可选二进制体。
3. 按操作名把请求交给注册表里的处理函数。
4. 编帧回传。

帧约定：一帧 = JSON 头 + 可选二进制体，整条作为一次二进制发送。
头里 `length` 是体的字节数。只发二进制帧：文本帧装不下任意字节的体，
而 `length` 与实际载荷不符即按坏帧拒收，不进入业务。
响应可以乱序，调用方靠头里的 `id` 关联，不靠顺序。

握手与协议帧交给 ASGI 服务器：`uvicorn` 用 `websockets` 实现 WebSocket 协议，
Starlette 把它包成 `WebSocket`。本文件只调用 `accept()` / `receive()` / `send_bytes()`。
发送背压同样由 ASGI 服务器负责：`send` 在发送缓冲到高水位时暂停，本文件不轮询缓冲。
"""

import asyncio
import hashlib
import json
import logging
from typing import Awaitable, Callable, Protocol

PROTOCOL_VERSION = 1
PATH = "/ws"
"""WS 入口路径。两个服务都用这一条，客户端不用按服务分路。"""

CHUNK_SIZE = 1 << 20
"""下载分块的块大小：1 MiB。"""

MAX_ERROR_REASON_CHARS = 200
"""错误帧里原因文本的字符上限。帧头给人看，完整堆栈只进服务端日志。"""

MAX_HEADER_BYTES = 64 * 1024
"""JSON 帧头的硬上限：64 KiB。超过即按坏帧拒收，防止畸形头耗尽内存。"""

Handler = Callable[[str, dict, bytes | None], Awaitable[dict]]
"""处理函数：`(id, meta, body)` → `{"text": {...}, "body": bytes | None}`。"""

_LOG = logging.getLogger(__name__)


class ServerSession(Protocol):
    """本入口需要的一条已握手连接。Starlette 的 `WebSocket` 满足这个形状。"""

    async def accept(self) -> None: ...

    async def receive(self) -> dict: ...

    async def send_bytes(self, data: bytes) -> None: ...


class _Session:
    """一条连接。发送串行化：同一时刻只调一次 ASGI 的 `send`。"""

    def __init__(self, connection: ServerSession) -> None:
        self._connection = connection
        self._send_lock = asyncio.Lock()

    async def receive(self) -> dict:
        return await self._connection.receive()

    async def send(self, header: bytes, body: bytes = b"") -> None:
        async with self._send_lock:
            await self._connection.send_bytes(header + body)


class WsEndpoint:
    """一条注册表上的 WS 服务。"""

    def __init__(self, operations: dict[str, Handler]) -> None:
        self._operations = operations

    async def handle(self, connection: ServerSession) -> None:
        """Starlette 路由入口：把一条新连接交给本入口。"""
        await connection.accept()
        await self._serve(_Session(connection))

    async def _serve(self, session: _Session) -> None:
        dispatches: set[asyncio.Task] = set()
        """执行中的请求。持有引用，防止被垃圾回收提前取消。"""
        try:
            await self._read(session, dispatches)
            await asyncio.gather(*dispatches, return_exceptions=True)
        finally:
            for dispatch in dispatches:
                dispatch.cancel()

    async def _read(self, session: _Session, dispatches: set) -> None:
        """收信。只有这里读连接：一次收信只能有一个读者。

        解帧与派发另起任务，故同一连接上的请求互不等待。
        """
        while True:
            message = await session.receive()
            if message["type"] == "websocket.disconnect":
                return
            frame = message.get("bytes")
            if frame is not None:
                self._dispatch(dispatches, self._frame(session, frame))
            else:
                self._dispatch(dispatches, self._reply(session, None, {"text": _error("not_a_frame")}))

    @staticmethod
    def _dispatch(dispatches: set, coroutine) -> None:
        dispatch = asyncio.ensure_future(coroutine)
        dispatches.add(dispatch)
        dispatch.add_done_callback(dispatches.discard)

    async def _frame(self, session: _Session, frame: bytes) -> None:
        """解一帧并交给处理函数。每个请求独立派发，不串行等待前一个。"""
        header, body = _decode_frame(frame)
        if header is None:
            await self._reply(session, _request_id(frame), {"text": _error("bad_frame")})
            return
        handler = self._operations.get(header["op"])
        if handler is None:
            await self._reply(session, header["id"], {"text": _error("unknown_operation")})
            return
        try:
            answer = await handler(header["id"], header["meta"], body)
        except Exception as error:
            # 处理函数抛异常 = 这一条请求被拒。回错误帧让客户端按编号立刻失败；
            # 不回帧时对端只能等到超时，把「请求被拒」误判成「服务无响应」。
            _LOG.exception("WS 处理函数抛异常：id=%s op=%s", header["id"], header["op"])
            await self._reply(session, header["id"], {"text": _error(_reason_of(error))})
            return
        if "chunks" in answer:
            await self._reply_chunks(session, header["id"], answer["chunks"])
        else:
            await self._reply(session, header["id"], answer)

    @staticmethod
    async def _reply_chunks(session: _Session, operation_id, chunks) -> None:
        """分块推送一条响应。每块带序号、长度与摘要，最后一块带结束标记。

        块是边取边发：不先把整个产物读进内存。
        """
        index = 0
        for chunk in chunks:
            content = chunk if isinstance(chunk, bytes) else bytes(chunk)
            await _send_pair(session, _chunk_header(operation_id, index, content, end=False), content)
            index += 1
        await _send_pair(session, _chunk_header(operation_id, index, b"", end=True), b"")

    @staticmethod
    async def _reply(session: _Session, operation_id, answer: dict) -> None:
        """编一条单帧响应。无体也发二进制帧：客户端只处理二进制消息。

        头里 `length` 是体的字节数，与请求头同一口径；客户端按它校验载荷。
        """
        body = answer.get("body")
        content = b"" if body is None else body
        header = json.dumps(dict(answer["text"], id=operation_id, length=len(content))).encode("utf-8")
        await session.send(header, content)


def _chunk_header(operation_id, index: int, content: bytes, end: bool) -> bytes:
    header = {
        "id": operation_id,
        "index": index,
        "size": len(content),
        "length": len(content),
        "digest": hashlib.sha256(content).hexdigest(),
        "end": end,
    }
    return json.dumps(header).encode("utf-8")


def _decode_header(message: str) -> dict | None:
    """校验一条头的形状。形状不对返回 None，由调用方按坏帧拒收。"""
    try:
        header = json.loads(message)
    except ValueError:
        return None
    if not isinstance(header, dict) or not isinstance(header.get("id"), str):
        return None
    if not isinstance(header.get("op"), str):
        return None
    header.setdefault("meta", {})
    return header


def _decode_frame(frame: bytes) -> tuple[dict | None, bytes | None]:
    """把一帧拆成「头 + 体」。头用内联长度定界，不等分隔符。

    只用分隔符时会撞上体里恰好出现的分隔符，截断就成了静默错误。
    长度与实际载荷不符即返回 (None, None)，由调用方按坏帧拒收。
    """
    end = _header_end(frame)
    if end is None:
        return None, None
    header = _decode_header(frame[:end].decode("utf-8"))
    if header is None:
        return None, None
    body = frame[end:]
    if len(body) != header.get("length", 0):
        return None, None
    return header, body or None


async def _send_pair(session: _Session, header: bytes, body: bytes) -> None:
    """「头 + 体」作为一条二进制消息发出。体是任意字节。"""
    await session.send(header, body)


def _request_id(frame: bytes) -> str | None:
    """从坏帧的头上尽力取出编号，让调用方能认出是哪条请求被拒。

    头本身没坏时取得到；头坏了就返回 None，响应里 id 落空。
    """
    end = _header_end(frame)
    if end is None:
        return None
    try:
        operation_id = json.loads(frame[:end]).get("id")
    except (ValueError, AttributeError):
        return None
    return operation_id if isinstance(operation_id, str) else None


def _header_end(frame: bytes) -> int | None:
    """找头结束的位置：从最左开始数括号深度，回到零处即头尾。

    只有头会被解码成文本，体是任意字节。故不能按字节扫描 `}`：
    体里的 `}` 一旦被当成头尾，截断就变成静默错误。
    头长度超过 `MAX_HEADER_BYTES` 直接判坏帧，不再继续扫描。
    """
    depth = 0
    inside_string = False
    escaped = False
    for index, byte in enumerate(frame):
        if index >= MAX_HEADER_BYTES:
            return None
        if escaped:
            # 上一个字节是反斜杠：本字节无条件属于字符串内容，不再按引号或括号解释。
            escaped = False
            continue
        if inside_string:
            if byte == ord('\\'):
                escaped = True
            elif byte == ord('"'):
                inside_string = False
        elif byte == ord('"'):
            inside_string = True
        elif byte == ord("{"):
            depth += 1
        elif byte == ord("}"):
            depth -= 1
            if depth == 0:
                return index + 1
    return None


def _error(reason: str) -> dict:
    return {"status": "error", "error": reason}


def _reason_of(error: Exception) -> str:
    """错误帧里的可读原因。堆栈与内部路径只进服务端日志，不进帧。

    `ValueError` 是两侧业务约定的请求级拒绝（缺任务号、multipart 缺字段等），
    消息本就是写给人看的。其余异常只报固定原因：它们的消息可能带本机路径。
    """
    if not isinstance(error, ValueError):
        return "internal_error"
    reason = " ".join(str(error).split())
    return reason[:MAX_ERROR_REASON_CHARS] if reason else "invalid_request"
