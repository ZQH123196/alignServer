"""两份 WS 入口逐字相同：哈希守门。

怕的是：两个服务各改各的，`ws_endpoint.py` 悄悄漂移。
网络层两份靠复制保持一致，一致与否只能由字节比对来判。

本文件守两件事：

1. 本服务的 `ws_endpoint.py` 与本文件钉住的 sha256 相同。这条不依赖对岸，
   任一侧改动了网络层都会在此失败。
2. 对岸 asyncProxyServer 的 `ws_endpoint.py` 与本服务的逐字节相同。

对岸是独立子模块，本服务的测试环境里未必检出。对岸文件不存在时，
第 2 条以 skip 报出并写明原因，不静默通过；第 1 条照跑，守门不会因此失守。
"""

import hashlib
from pathlib import Path

import pytest

import ws_endpoint

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
"""alignServer 根目录。测试文件在 `test/` 下，故上跳一层。"""

_PEER_ENDPOINT = _PROJECT_ROOT.parent / "asyncProxyServer" / "ws_endpoint.py"
"""对岸的 WS 入口。两服务同属 `apps/supportProject/`，故与本服务目录同级。"""

PINNED_SHA256 = "5c86d7894810992a43ab5650ee707b804d2e78ff26eaaf410a8c08daebbe5e66"
"""两份 `ws_endpoint.py` 共同的 sha256。

改动网络层必须同时改两个服务，并同步改这里。只改一个服务时，本文件立刻失败。
"""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_endpoint_matches_the_pinned_hash():
    """本服务的网络层就是钉住的那一份。改动了就必须同步改两个服务与这里的常量。"""
    assert _sha256(_PROJECT_ROOT / "ws_endpoint.py") == PINNED_SHA256


def test_endpoint_is_byte_identical_to_the_peer_service():
    """对岸的网络层与本服务逐字节相同。缺对岸文件时 skip 并说明，不静默通过。"""
    if not _PEER_ENDPOINT.is_file():
        pytest.skip(
            f"对岸 asyncProxyServer 未检出：{_PEER_ENDPOINT} 不存在，"
            "无法逐字节比对。先初始化该子模块再跑本用例。"
        )

    assert _PEER_ENDPOINT.read_bytes() == (_PROJECT_ROOT / "ws_endpoint.py").read_bytes()


def test_imported_endpoint_is_the_file_on_disk():
    """注册表与协议常量来自同一份文件，不是另装的一份 websockets 入口。"""
    assert Path(ws_endpoint.__file__).resolve() == (_PROJECT_ROOT / "ws_endpoint.py").resolve()
