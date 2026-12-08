"""两个服务的应用层必须逐字相同，且不出现网络层符号。

怕的是：复制出来的两份实现静默漂移，以为行为一致，实际各走各的。
"""

from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_PEER_ROOT = _PROJECT_ROOT.parent / "asyncProxyServer"
APPLICATION_MODULES = ("task_store.py", "executor.py")
FORBIDDEN_SYMBOLS = ("fastapi", "starlette", "Request", "UploadFile", "WebSocket", "uvicorn")


def test_application_modules_are_identical_to_the_peer_service():
    missing = [name for name in APPLICATION_MODULES if not (_PEER_ROOT / name).is_file()]
    if missing:
        pytest.skip(
            f"对岸 asyncProxyServer 未检出：{_PEER_ROOT} 下缺 {missing}，无法逐字节比对。"
            "先初始化该子模块再跑本用例。"
        )
    differing = [
        name
        for name in APPLICATION_MODULES
        if (_PROJECT_ROOT / name).read_bytes() != (_PEER_ROOT / name).read_bytes()
    ]

    assert differing == []


def test_application_modules_carry_no_network_symbols():
    offenders = {
        name: [
            symbol
            for symbol in FORBIDDEN_SYMBOLS
            if symbol in (_PROJECT_ROOT / name).read_text(encoding="utf-8")
        ]
        for name in APPLICATION_MODULES
    }

    assert offenders == {name: [] for name in APPLICATION_MODULES}
