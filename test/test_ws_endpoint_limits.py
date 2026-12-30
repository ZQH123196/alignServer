"""WS 帧头硬上限行为：超过 64 KiB 的 JSON 头按坏帧拒收，不进入业务。"""

import asyncio
import json

import ws_endpoint


class _FakeConnection:
    """内存假连接：按顺序给一条帧后断开，并记录服务端回帧。"""

    def __init__(self, frame: bytes) -> None:
        self._messages = [
            {"type": "websocket.receive", "bytes": frame},
            {"type": "websocket.disconnect"},
        ]
        self.sent: list[bytes] = []

    async def accept(self) -> None:
        pass

    async def receive(self) -> dict:
        return self._messages.pop(0)

    async def send_bytes(self, data: bytes) -> None:
        self.sent.append(data)


def test_oversized_header_is_rejected_as_bad_frame_without_reaching_operation():
    handled = []

    async def ping(operation_id, meta, body):
        handled.append(operation_id)
        return {"text": {"op": "pong"}}

    oversized_header = json.dumps(
        {
            "v": 1,
            "id": "req-big",
            "op": "ping",
            "meta": {"pad": "x" * (ws_endpoint.MAX_HEADER_BYTES + 1)},
            "length": 0,
        }
    ).encode("utf-8")
    assert len(oversized_header) > ws_endpoint.MAX_HEADER_BYTES

    connection = _FakeConnection(oversized_header)
    endpoint = ws_endpoint.WsEndpoint({"ping": ping})
    asyncio.run(endpoint.handle(connection))

    assert handled == []
    assert len(connection.sent) == 1
    answer = json.loads(connection.sent[0])
    assert answer["status"] == "error"
    assert answer["error"] == "bad_frame"


def test_header_at_the_limit_is_still_accepted():
    handled = []

    async def ping(operation_id, meta, body):
        handled.append(operation_id)
        return {"text": {"op": "pong"}}

    base = json.dumps({"v": 1, "id": "req-fit", "op": "ping", "meta": {"pad": ""}, "length": 0}).encode("utf-8")
    padding = ws_endpoint.MAX_HEADER_BYTES - len(base)
    header = json.dumps(
        {
            "v": 1,
            "id": "req-fit",
            "op": "ping",
            "meta": {"pad": "x" * padding},
            "length": 0,
        }
    ).encode("utf-8")
    assert len(header) <= ws_endpoint.MAX_HEADER_BYTES

    connection = _FakeConnection(header)
    endpoint = ws_endpoint.WsEndpoint({"ping": ping})
    asyncio.run(endpoint.handle(connection))

    assert handled == ["req-fit"]
    answer = json.loads(connection.sent[0])
    assert answer["op"] == "pong"
