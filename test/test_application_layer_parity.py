"""两个服务的共享内核必须逐字相同，且不出现网络层符号。

怕的是：复制出来的两份实现静默漂移，以为行为一致，实际各走各的。
本文件覆盖三个应用/协议操作模块；`ws_endpoint.py` 由
`test_ws_endpoint_parity.py` 单独守门。两份文件都钉住 sha256，任一侧漂移即失败。
"""

import hashlib
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_PEER_ROOT = _PROJECT_ROOT.parent / "asyncProxyServer"
APPLICATION_MODULES = ("task_store.py", "executor.py", "ws_operations.py")
FORBIDDEN_SYMBOLS = ("fastapi", "starlette", "Request", "UploadFile", "WebSocket", "uvicorn")

PINNED_SHA256 = {
    "task_store.py": "182d3701cf6284615a056721b81790e6a60e8528bfedf4a6a2e9477ccfe51b8d",
    "executor.py": "e6094b36c59826a90598157697498f1edcb4fc34c6680351c2b25053b45bb847",
    "ws_operations.py": "1749bf7c9ff3a3fb0cf7b280fd0f2dfa35d43288cf5c3be9ca9d37ec048968d9",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_application_modules_match_pinned_hashes():
    """本服务的共享内核就是钉住的那一份。改动必须同步两个服务并更新常量。"""
    actual = {name: _sha256(_PROJECT_ROOT / name) for name in APPLICATION_MODULES}

    assert actual == PINNED_SHA256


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
