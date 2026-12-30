"""`audio_url` 拉取策略与最小安全防护。

规则（对齐服务收链接 = 收一个服务端出网请求，必须收敛 SSRF 面）：

1. 仅允许配置 origin 白名单（scheme + host + port）；白名单为空拒绝全部 `audio_url`。
2. 拉取前 DNS 解析（进程内短 TTL 缓存 + 同主机并发单飞合并 + 临时解析失败短退避重试），
   默认拒绝私网 / 回环 / 链路本地 / 云元数据等非公网地址；显式启用
   `AUDIO_URL_ALLOW_PRIVATE_IPS=true` 时，仅对已命中白名单的 origin 额外放行
   RFC1918 / IPv6 ULA 私网地址，仍显式拒绝回环 / 链路本地 / 云元数据 / 多播 / 未指定 / 保留地址。
3. 连接阶段固定连到已校验 IP，避免二次 DNS 解析被重绑定到内网；HTTPS 仍按原主机名做 SNI 与证书校验。
4. 禁止重定向（`allow_redirects=False`），不自动跳转到白名单外目标。
5. 显式 `trust_env=False`，不受环境代理变量干扰。
6. 连接/读取超时、下载总时长与最大下载字节数可配，超限即失败并清理半截文件。
7. 日志与错误文本中的 URL query 参数脱敏。
"""

from __future__ import annotations

import errno
import ipaddress
import math
import os
import re
import socket
import threading
import time
from dataclasses import dataclass
from urllib.parse import urlsplit, urlunsplit

import requests
from requests.adapters import HTTPAdapter
from urllib3.connection import HTTPConnection as Urllib3HTTPConnection
from urllib3.connection import HTTPSConnection as Urllib3HTTPSConnection
from urllib3.connectionpool import HTTPConnectionPool, HTTPSConnectionPool
from urllib3.exceptions import ConnectTimeoutError, NewConnectionError

DEFAULT_AUDIO_URL_TIMEOUT_SECONDS = 60
DEFAULT_AUDIO_URL_TOTAL_TIMEOUT_SECONDS = 300
DEFAULT_AUDIO_URL_MAX_BYTES = 32 * 1024 * 1024
DEFAULT_AUDIO_URL_ALLOW_PRIVATE_IPS = False
DEFAULT_AUDIO_URL_DNS_CACHE_TTL_SECONDS = 60.0
DEFAULT_AUDIO_URL_MAX_WORKERS = 4
DEFAULT_DNS_RESOLUTION_TIMEOUT_SECONDS = 5.0
_AUDIO_URL_DNS_CACHE_TTL_ENV = "AUDIO_URL_DNS_CACHE_TTL_SEC"
_DNS_RETRY_BACKOFF_SECONDS = (0.15, 0.35)
_DNS_TRANSIENT_ERRNOS = frozenset(
    code for code in (getattr(errno, "EAGAIN", None), getattr(errno, "ETIMEDOUT", None))
    if code is not None
)
_CHUNK_SIZE = 64 * 1024
_DEFAULT_PORTS = {"http": 80, "https": 443}
_URL_QUERY_PATTERN = re.compile(r"([A-Za-z][A-Za-z0-9+.-]*://[^\s?#]+)\?[^\s#]*")
_RFC1918_IPV4_NETWORKS = (
    ipaddress.IPv4Network("10.0.0.0/8"),
    ipaddress.IPv4Network("172.16.0.0/12"),
    ipaddress.IPv4Network("192.168.0.0/16"),
)
_ULA_IPV6_NETWORK = ipaddress.IPv6Network("fc00::/7")


class AudioUrlError(ValueError):
    """`audio_url` 被策略拒绝或拉取失败。"""


@dataclass(frozen=True)
class AudioUrlPolicy:
    """启动期解析后的 audio_url 拉取策略。"""

    allowed_origins: tuple[str, ...]
    timeout_seconds: int
    max_bytes: int
    total_timeout_seconds: int = DEFAULT_AUDIO_URL_TOTAL_TIMEOUT_SECONDS
    allow_private_ips: bool = DEFAULT_AUDIO_URL_ALLOW_PRIVATE_IPS
    dns_cache_ttl_seconds: float = DEFAULT_AUDIO_URL_DNS_CACHE_TTL_SECONDS
    max_workers: int = DEFAULT_AUDIO_URL_MAX_WORKERS

    def describe(self) -> str:
        origins = ", ".join(self.allowed_origins) if self.allowed_origins else "(空：拒绝全部 audio_url)"
        allow_private = "true" if self.allow_private_ips else "false"
        return (
            f"AUDIO_URL 白名单={origins} 允许私网IP={allow_private} 超时={self.timeout_seconds}s "
            f"总时长={self.total_timeout_seconds}s 最大字节={self.max_bytes} "
            f"DNS缓存TTL={self.dns_cache_ttl_seconds}s 并发={self.max_workers}"
        )


@dataclass(frozen=True)
class UrlSecurityPolicy(AudioUrlPolicy):
    """策略层对象：origin 白名单、IP 判据与脱敏。

    继承 ``AudioUrlPolicy`` 的字段与默认值，供装配层与下载门面以对象方式调用；
    模块级同名函数继续保留为薄包装，公开签名不变。
    """

    def validate_target_url(self, url: str) -> tuple[str, str, int]:
        return validate_target_url(url, self)

    def is_public_ip(self, address: str) -> bool:
        return is_public_ip(address)

    def is_allowed_ip(self, address: str) -> bool:
        return is_allowed_ip(address, allow_private_ips=self.allow_private_ips)

    def resolve_allowed_addresses(
        self,
        host: str,
        port: int,
        *,
        allow_private_ips: bool | None = None,
        deadline: float | None = None,
        resolver: "SingleFlightDnsResolver | None" = None,
    ) -> tuple[str, ...]:
        effective_allow_private = (
            self.allow_private_ips if allow_private_ips is None else allow_private_ips
        )
        addresses = _resolve_host_addresses(host, port, deadline=deadline, resolver=resolver)
        blocked = [
            address
            for address in addresses
            if not is_allowed_ip(address, allow_private_ips=effective_allow_private)
        ]
        if blocked:
            if effective_allow_private:
                raise AudioUrlError(
                    f"拒绝拉取受限地址（仅允许公网或 RFC1918/ULA 私网）: {host} -> {', '.join(blocked)}"
                )
            raise AudioUrlError(
                f"拒绝拉取非公网地址: {host} -> {', '.join(blocked)}"
            )
        return tuple(addresses)

    @staticmethod
    def redact_url_for_log(url: str) -> str:
        return redact_url_for_log(url)

    @staticmethod
    def redact_url_queries(text: str) -> str:
        return redact_url_queries(text)


def _format_origin(scheme: str, host: str, port: int) -> str:
    display_host = f"[{host}]" if ":" in host else host
    if port == _DEFAULT_PORTS[scheme]:
        return f"{scheme}://{display_host}"
    return f"{scheme}://{display_host}:{port}"


def _parse_origin_entry(raw: str) -> tuple[str, str, int]:
    parts = urlsplit(raw)
    scheme = parts.scheme.lower()
    if scheme not in _DEFAULT_PORTS:
        raise ValueError("scheme 必须是 http 或 https")
    if parts.username is not None or parts.password is not None:
        raise ValueError("不允许包含用户信息")
    host = parts.hostname
    if not host:
        raise ValueError("缺少主机名")
    if parts.path not in ("", "/") or parts.query or parts.fragment:
        raise ValueError("只能写 origin（scheme + host + port），不能带路径、查询串或片段")
    try:
        port = parts.port or _DEFAULT_PORTS[scheme]
    except ValueError as error:
        raise ValueError(f"端口非法：{error}") from error
    return scheme, host.lower(), port


def parse_allowed_origins(raw: str) -> tuple[tuple[str, ...], list[str]]:
    """解析逗号分隔的 origin 白名单；返回规范化白名单与全部问题项。"""
    origins: list[str] = []
    problems: list[str] = []
    for entry in raw.split(","):
        entry = entry.strip()
        if not entry:
            continue
        try:
            scheme, host, port = _parse_origin_entry(entry)
        except ValueError as error:
            problems.append(f"AUDIO_URL_ALLOWED_ORIGINS 条目 {entry!r} 非法：{error}")
            continue
        origin = _format_origin(scheme, host, port)
        if origin not in origins:
            origins.append(origin)
    return tuple(origins), problems


def _parse_ip_address(address: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        ip = ipaddress.ip_address(address.split("%", 1)[0])
    except ValueError:
        return None
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return ip.ipv4_mapped
    return ip


def _is_forbidden_special_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """始终禁止的特殊地址：回环、链路本地（含云元数据）、多播、保留、未指定。"""
    return (
        ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def _is_private_rfc_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """是否为 RFC1918 IPv4 私网或 RFC4193 IPv6 ULA 地址，且显式排除所有特殊地址。"""
    if _is_forbidden_special_ip(ip) or not ip.is_private:
        return False
    if isinstance(ip, ipaddress.IPv4Address):
        return any(ip in network for network in _RFC1918_IPV4_NETWORKS)
    return ip in _ULA_IPV6_NETWORK


def is_public_ip(address: str) -> bool:
    """地址是否属于可出网拉取的公网 IP（拒绝私网/回环/链路本地/保留/多播）。"""
    ip = _parse_ip_address(address)
    if ip is None:
        return False
    if ip.is_private or _is_forbidden_special_ip(ip):
        return False
    return ip.is_global


def is_allowed_ip(address: str, *, allow_private_ips: bool = False) -> bool:
    """地址是否满足当前拉取策略。

    默认仅放行公网 IP；`allow_private_ips=True` 时额外放行 RFC1918 / IPv6 ULA 私网地址，
    但显式继续拒绝回环、链路本地（含云元数据）、多播、未指定与保留地址。
    """
    if is_public_ip(address):
        return True
    if not allow_private_ips:
        return False
    ip = _parse_ip_address(address)
    if ip is None:
        return False
    return _is_private_rfc_ip(ip)


def validate_target_url(url: str, policy: AudioUrlPolicy) -> tuple[str, str, int]:
    """校验 `audio_url` 形态与 origin 白名单，返回 (规范化 URL, 主机, 端口)。"""
    raw = (url or "").strip()
    if not raw:
        raise AudioUrlError("audio_url 为空")
    parts = urlsplit(raw)
    scheme = parts.scheme.lower()
    if scheme not in _DEFAULT_PORTS:
        raise AudioUrlError(f"audio_url 协议不受支持: {parts.scheme or '(空)'}")
    if parts.username is not None or parts.password is not None:
        raise AudioUrlError("audio_url 不允许包含用户信息")
    host = parts.hostname
    if not host:
        raise AudioUrlError("audio_url 缺少主机名")
    try:
        port = parts.port or _DEFAULT_PORTS[scheme]
    except ValueError as error:
        raise AudioUrlError(f"audio_url 端口非法：{error}") from error
    if not policy.allowed_origins:
        raise AudioUrlError("未配置 AUDIO_URL_ALLOWED_ORIGINS 白名单，拒绝拉取 audio_url")
    origin = _format_origin(scheme, host.lower(), port)
    if origin not in policy.allowed_origins:
        raise AudioUrlError(f"audio_url 的 origin {origin} 不在白名单内")
    return raw, host, port


@dataclass
class _DnsCacheEntry:
    expires_at: float
    addresses: tuple[str, ...]


@dataclass
class _DnsResolutionFlight:
    event: threading.Event
    addresses: tuple[str, ...] | None = None
    error: BaseException | None = None


class SingleFlightDnsResolver:
    """进程内 DNS TTL 缓存 + 同主机并发单飞合并 + 临时错误退避重试。

    通过构造函数注入 ``query_fn``、``clock``、``sleep_fn`` 与 ``ttl_fn``，生产默认使用
    标准库适配；测试可注入虚拟时钟与假查询，不必 monkeypatch 全局函数。
    """

    def __init__(
        self,
        *,
        query_fn=None,
        clock=None,
        sleep_fn=None,
        ttl_fn=None,
        resolution_timeout_seconds: float = DEFAULT_DNS_RESOLUTION_TIMEOUT_SECONDS,
        resolution_budget_seconds: float | None = None,
    ) -> None:
        self._query_fn = query_fn or (lambda host, port: _query_dns_addresses(host, port))
        self._clock = clock or (lambda: time.monotonic())
        self._sleep_fn = sleep_fn or (lambda delay: time.sleep(delay))
        self._ttl_fn = ttl_fn or (lambda: _dns_cache_ttl_seconds())
        budget = (
            resolution_timeout_seconds
            if resolution_budget_seconds is None
            else resolution_budget_seconds
        )
        self._resolution_timeout_seconds = max(0.0, float(budget))
        self._lock = threading.Lock()
        self._cache: dict[tuple[str, int], _DnsCacheEntry] = {}
        self._inflight: dict[tuple[str, int], _DnsResolutionFlight] = {}

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()

    def _resolve_with_retry(
        self,
        host: str,
        port: int,
        *,
        deadline: float | None = None,
    ) -> tuple[str, ...]:
        last_error: OSError | None = None
        max_attempts = len(_DNS_RETRY_BACKOFF_SECONDS) + 1
        for attempt in range(max_attempts):
            if deadline is not None and self._clock() >= deadline:
                break
            try:
                return self._query_fn(host, port)
            except OSError as error:
                last_error = error
                if attempt >= max_attempts - 1 or not _is_transient_dns_error(error):
                    break
                delay = _DNS_RETRY_BACKOFF_SECONDS[attempt]
                if deadline is not None:
                    remaining = deadline - self._clock()
                    if remaining <= 0 or delay >= remaining:
                        break
                self._sleep_fn(delay)
        if last_error is None:
            raise AudioUrlError(f"audio_url 主机解析超时（超过总时长上限）: {host}")
        raise AudioUrlError(f"audio_url 主机解析失败: {host}: {last_error}") from last_error

    def _await_flight(
        self,
        host: str,
        flight: _DnsResolutionFlight,
        deadline: float | None,
    ) -> tuple[str, ...]:
        if not flight.event.is_set():
            if deadline is not None:
                remaining = deadline - self._clock()
                if remaining <= 0 or not flight.event.wait(remaining):
                    raise AudioUrlError(f"audio_url 主机解析超时（超过总时长上限）: {host}")
            else:
                flight.event.wait()
        if flight.error is not None:
            raise flight.error
        if flight.addresses is None:
            raise AudioUrlError(f"audio_url 主机解析失败: {host}: 解析结果为空")
        return flight.addresses

    def resolve(
        self,
        host: str,
        port: int,
        *,
        deadline: float | None = None,
    ) -> tuple[str, ...]:
        """只返回原始解析 IP 元组；失败不缓存，也不做私网/公网策略校验。"""
        literal = _ip_literal_addresses(host)
        if literal is not None:
            return literal
        key = (host.strip().lower(), port)
        ttl = self._ttl_fn()
        now = self._clock()
        with self._lock:
            if ttl > 0:
                entry = self._cache.get(key)
                if entry is not None:
                    if entry.expires_at > now:
                        return entry.addresses
                    self._cache.pop(key, None)
            flight = self._inflight.get(key)
            if flight is None:
                flight = _DnsResolutionFlight(event=threading.Event())
                self._inflight[key] = flight
                is_leader = True
            else:
                is_leader = False
        if is_leader:
            self._start_flight(host, port, key, flight)
        return self._await_flight(host, flight, deadline)

    def _start_flight(
        self,
        host: str,
        port: int,
        key: tuple[str, int],
        flight: _DnsResolutionFlight,
    ) -> None:
        """在后台线程完成共享解析：解析预算与任何调用者的等待 deadline 无关。

        leader 即使等不及自己的 deadline 返回超时，后台解析仍会跑完并写缓存、
        唤醒其他等待者；短 deadline 不会截断同主机共享的单飞解析。
        """
        def run() -> None:
            try:
                budget_deadline = self._clock() + self._resolution_timeout_seconds
                addresses = self._resolve_with_retry(host, port, deadline=budget_deadline)
            except BaseException as error:
                flight.error = error
                with self._lock:
                    if self._inflight.get(key) is flight:
                        self._inflight.pop(key, None)
                flight.event.set()
                return

            flight.addresses = addresses
            with self._lock:
                if self._inflight.get(key) is flight:
                    self._inflight.pop(key, None)
                current_ttl = self._ttl_fn()
                if current_ttl > 0:
                    self._cache[key] = _DnsCacheEntry(
                        expires_at=self._clock() + current_ttl,
                        addresses=addresses,
                    )
            flight.event.set()

        thread = threading.Thread(
            target=run,
            name="audio-url-dns",
            daemon=True,
        )
        thread.start()


_DEFAULT_DNS_RESOLVER = SingleFlightDnsResolver()
"""进程内默认 DNS 解析器；``fetch_audio_url`` 与 ``clear_dns_cache`` 共用。"""


def clear_dns_cache() -> None:
    """清空进程内 DNS 缓存；供测试隔离与排障使用。"""
    _DEFAULT_DNS_RESOLVER.clear_cache()


def _dns_cache_ttl_seconds() -> float:
    """读取 DNS 缓存 TTL（秒）；环境变量非法时回退默认值，0 或负数禁用缓存。"""
    raw = os.environ.get(_AUDIO_URL_DNS_CACHE_TTL_ENV)
    if raw is None or not raw.strip():
        return DEFAULT_AUDIO_URL_DNS_CACHE_TTL_SECONDS
    try:
        ttl = float(raw)
    except ValueError:
        return DEFAULT_AUDIO_URL_DNS_CACHE_TTL_SECONDS
    if not math.isfinite(ttl) or ttl < 0:
        return DEFAULT_AUDIO_URL_DNS_CACHE_TTL_SECONDS
    return ttl


def _ip_literal_addresses(host: str) -> tuple[str, ...] | None:
    """主机名本身是 IP 字面量时直接返回，避免无谓的 DNS 查询。"""
    candidate = host.strip()
    if candidate.startswith("[") and candidate.endswith("]"):
        candidate = candidate[1:-1]
    try:
        ipaddress.ip_address(candidate.split("%", 1)[0])
    except ValueError:
        return None
    return (candidate,)


def _is_transient_dns_error(error: OSError) -> bool:
    """区分临时解析失败（可短退避重试）与永久失败（不等待）。"""
    if isinstance(error, socket.gaierror):
        code = getattr(error, "errno", None)
        if code is None and error.args:
            code = error.args[0]
        if code == socket.EAI_AGAIN:
            return True
        return code in _DNS_TRANSIENT_ERRNOS
    if isinstance(error, TimeoutError):
        return True
    return getattr(error, "errno", None) in _DNS_TRANSIENT_ERRNOS


def _query_dns_addresses(host: str, port: int) -> tuple[str, ...]:
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    addresses: list[str] = []
    for info in infos:
        address = info[4][0]
        if address not in addresses:
            addresses.append(address)
    if not addresses:
        raise AudioUrlError(f"audio_url 主机未解析出地址: {host}")
    return tuple(addresses)


def _resolve_host_addresses(
    host: str,
    port: int,
    *,
    deadline: float | None = None,
    resolver: SingleFlightDnsResolver | None = None,
) -> tuple[str, ...]:
    """兼容入口：默认使用进程内单飞解析器。"""
    return (resolver or _DEFAULT_DNS_RESOLVER).resolve(host, port, deadline=deadline)


def _resolve_allowed_addresses(
    host: str,
    port: int,
    *,
    allow_private_ips: bool = False,
    deadline: float | None = None,
    resolver: SingleFlightDnsResolver | None = None,
) -> tuple[str, ...]:
    addresses = _resolve_host_addresses(host, port, deadline=deadline, resolver=resolver)
    blocked = [
        address
        for address in addresses
        if not is_allowed_ip(address, allow_private_ips=allow_private_ips)
    ]
    if blocked:
        if allow_private_ips:
            raise AudioUrlError(
                f"拒绝拉取受限地址（仅允许公网或 RFC1918/ULA 私网）: {host} -> {', '.join(blocked)}"
            )
        raise AudioUrlError(
            f"拒绝拉取非公网地址: {host} -> {', '.join(blocked)}"
        )
    return tuple(addresses)

def redact_url_for_log(url: str) -> str:
    """日志用的 URL：把查询串整体替换为 `***`，避免泄露签名或令牌。"""
    raw = (url or "").strip()
    parts = urlsplit(raw)
    if not parts.query:
        return raw
    return urlunsplit((parts.scheme, parts.netloc, parts.path, "***", parts.fragment))


def redact_url_queries(text: str) -> str:
    """脱敏任意外部错误文本里的绝对 URL 查询串。"""
    return _URL_QUERY_PATTERN.sub(r"\1?***", text)


def _redact_error_text(error: BaseException, target: str) -> str:
    message = str(error)
    query = urlsplit(target).query
    if query:
        message = message.replace(query, "***")
    message = message.replace(target, redact_url_for_log(target))
    return redact_url_queries(message)


def _connect_pinned_address(
    address: str,
    port: int,
    timeout: float | int | None,
    source_address: tuple[str, int] | None,
    socket_options: tuple[tuple[int, int, int], ...] | None,
) -> socket.socket:
    """直接连接已校验 IP 字面量，不再触发 DNS 解析。"""
    family = socket.AF_INET6 if ipaddress.ip_address(address).version == 6 else socket.AF_INET
    sock = socket.socket(family, socket.SOCK_STREAM)
    try:
        if socket_options:
            for option in socket_options:
                sock.setsockopt(*option)
        sock.settimeout(timeout)
        if source_address:
            sock.bind(source_address)
        sock.connect((address, port))
        return sock
    except BaseException:
        sock.close()
        raise


class _DownloadDeadlineGuard:
    """总时长截止看门狗：到点 shutdown 已注册 socket 的 dup 句柄，打断阻塞读写。

    注册的是原始 socket 的 dup：TLS wrap 会 detach 原 socket 对象但在同 fd 上建立
    SSLSocket，直接持有原对象会失效；dup 与被 wrap 的 socket 共享底层连接，
    shutdown dup 即可打断 TLS 握手、响应头与 chunk 读取内部的阻塞。
    """

    def __init__(self, deadline: float, *, clock=None):
        self._deadline = deadline
        self._clock = clock or (lambda: time.monotonic())
        self._lock = threading.Lock()
        self._sockets: set[socket.socket] = set()
        self._stopped = False
        self._expired = False
        self._stop_event = threading.Event()
        self._thread = threading.Thread(
            target=self._run,
            name="audio-url-deadline",
            daemon=True,
        )
        self._thread.start()

    @property
    def expired(self) -> bool:
        with self._lock:
            return self._expired

    def remaining(self) -> float:
        return max(0.0, self._deadline - self._clock())

    def register(self, sock: socket.socket) -> None:
        try:
            watched = sock.dup()
        except OSError:
            return
        with self._lock:
            if self._stopped:
                stopped = True
                expired = False
            else:
                self._sockets.add(watched)
                stopped = False
                expired = self._expired
        if stopped:
            self._close_socket(watched)
            return
        if expired:
            self._shutdown_socket(watched)

    def stop(self) -> None:
        with self._lock:
            self._stopped = True
            sockets = tuple(self._sockets)
            self._sockets.clear()
        self._stop_event.set()
        self._thread.join()
        for sock in sockets:
            self._close_socket(sock)

    def _run(self) -> None:
        while True:
            remaining = self._deadline - self._clock()
            if remaining <= 0:
                break
            if self._stop_event.wait(remaining):
                return
        with self._lock:
            if self._stopped:
                return
            self._expired = True
            sockets = tuple(self._sockets)
            self._sockets.clear()
        for sock in sockets:
            self._shutdown_socket(sock)

    @staticmethod
    def _close_socket(sock: socket.socket) -> None:
        try:
            sock.close()
        except OSError:
            pass

    @classmethod
    def _shutdown_socket(cls, sock: socket.socket) -> None:
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        cls._close_socket(sock)


class _PinnedAddressMixin:
    """连接层固定目标 IP；`self.host` 仍是原主机名，供 Host 头与 HTTPS SNI/校验证书使用。"""

    pinned_addresses: tuple[str, ...] = ()
    deadline_guard: _DownloadDeadlineGuard | None = None

    def _new_conn(self) -> socket.socket:
        last_error: OSError | None = None
        timed_out = False
        for address in self.pinned_addresses:
            connect_timeout = self.timeout
            if self.deadline_guard is not None:
                remaining = self.deadline_guard.remaining()
                if remaining <= 0:
                    raise ConnectTimeoutError(
                        self,
                        "audio_url 下载总时长超过上限",
                    )
                if connect_timeout is None or connect_timeout > remaining:
                    connect_timeout = remaining
            try:
                sock = _connect_pinned_address(
                    address,
                    self.port,
                    connect_timeout,
                    self.source_address,
                    self.socket_options,
                )
            except socket.timeout as error:
                last_error = error
                timed_out = True
                continue
            except OSError as error:
                last_error = error
                continue
            if self.deadline_guard is not None:
                self.deadline_guard.register(sock)
            return sock
        if last_error is None:
            raise NewConnectionError(self, "audio_url 目标没有可连接的已校验地址")
        if timed_out:
            raise ConnectTimeoutError(
                self,
                f"Connection to {self.host} timed out. (connect timeout={self.timeout})",
            ) from last_error
        raise NewConnectionError(self, f"Failed to establish a new connection: {last_error}") from last_error


def _pinned_pool_classes(
    addresses: tuple[str, ...],
    deadline_guard: _DownloadDeadlineGuard | None = None,
) -> tuple[type[HTTPConnectionPool], type[HTTPSConnectionPool]]:
    class PinnedHTTPConnection(_PinnedAddressMixin, Urllib3HTTPConnection):
        pinned_addresses = addresses
        deadline_guard = None

    class PinnedHTTPSConnection(_PinnedAddressMixin, Urllib3HTTPSConnection):
        pinned_addresses = addresses
        deadline_guard = None

    PinnedHTTPConnection.deadline_guard = deadline_guard
    PinnedHTTPSConnection.deadline_guard = deadline_guard

    class PinnedHTTPConnectionPool(HTTPConnectionPool):
        ConnectionCls = PinnedHTTPConnection

    class PinnedHTTPSConnectionPool(HTTPSConnectionPool):
        ConnectionCls = PinnedHTTPSConnection

    return PinnedHTTPConnectionPool, PinnedHTTPSConnectionPool


class _PinnedAddressHTTPAdapter(HTTPAdapter):
    """把 urllib3 连接池的连接类替换为固定 IP 版本，阻断校验后二次解析。"""

    def __init__(
        self,
        addresses: tuple[str, ...],
        deadline_guard: _DownloadDeadlineGuard | None = None,
    ):
        self._addresses = tuple(addresses)
        self._deadline_guard = deadline_guard
        super().__init__(max_retries=0)

    def init_poolmanager(
        self,
        connections: int,
        maxsize: int,
        block: bool = False,
        **pool_kwargs: object,
    ) -> None:
        super().init_poolmanager(connections, maxsize, block=block, **pool_kwargs)
        http_pool, https_pool = _pinned_pool_classes(self._addresses, self._deadline_guard)
        pool_classes = dict(self.poolmanager.pool_classes_by_scheme)
        pool_classes["http"] = http_pool
        pool_classes["https"] = https_pool
        self.poolmanager.pool_classes_by_scheme = pool_classes


def _build_pinned_session(
    addresses: tuple[str, ...],
    deadline_guard: _DownloadDeadlineGuard | None = None,
) -> requests.Session:
    session = requests.Session()
    session.trust_env = False
    adapter = _PinnedAddressHTTPAdapter(addresses, deadline_guard)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session


def _remove_if_exists(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


class PinnedHttpDownloader:
    """固定 IP 下载器：封装连接池适配、看门狗、流式落盘、大小上限与失败清理。"""

    def __init__(
        self,
        policy: AudioUrlPolicy,
        *,
        session_factory=None,
        deadline_guard_factory=None,
        clock=None,
        remove_file_fn=None,
    ) -> None:
        self.policy = policy
        self._session_factory = session_factory or _build_pinned_session
        self._clock = clock or (lambda: time.monotonic())
        self._deadline_guard_factory = deadline_guard_factory or (
            lambda deadline: _DownloadDeadlineGuard(deadline, clock=self._clock)
        )
        self._remove_file = remove_file_fn or _remove_if_exists
        self._total_timeout_message = (
            f"audio_url 下载总时长超过上限（{policy.total_timeout_seconds}s）"
        )

    def download(
        self,
        target: str,
        addresses: tuple[str, ...],
        dest_path: str,
        deadline: float,
    ) -> int:
        """把 ``target`` 下载到 ``dest_path``，返回写入字节数；失败清理半截文件。"""
        policy = self.policy
        total_timeout_message = self._total_timeout_message
        deadline_guard = self._deadline_guard_factory(deadline)
        session: requests.Session | None = None
        written = 0
        try:
            session = self._session_factory(addresses, deadline_guard)
            if self._clock() >= deadline:
                raise AudioUrlError(total_timeout_message)
            with session.get(
                target,
                stream=True,
                timeout=(policy.timeout_seconds, policy.timeout_seconds),
                allow_redirects=False,
            ) as response:
                if response.is_redirect or 300 <= response.status_code < 400:
                    raise AudioUrlError(f"禁止 audio_url 重定向（HTTP {response.status_code}）")
                if not 200 <= response.status_code < 300:
                    raise AudioUrlError(f"audio_url 拉取失败（HTTP {response.status_code}）")
                content_length = response.headers.get("Content-Length")
                if content_length is not None:
                    try:
                        declared_bytes = int(content_length)
                    except (TypeError, ValueError):
                        declared_bytes = None
                    if declared_bytes is not None and declared_bytes > policy.max_bytes:
                        raise AudioUrlError(
                            f"audio_url 内容超过最大字节限制 {policy.max_bytes}"
                        )
                with open(dest_path, "wb") as output:
                    for chunk in response.iter_content(chunk_size=_CHUNK_SIZE):
                        if self._clock() >= deadline or deadline_guard.expired:
                            raise AudioUrlError(total_timeout_message)
                        if not chunk:
                            continue
                        written += len(chunk)
                        if written > policy.max_bytes:
                            raise AudioUrlError(
                                f"audio_url 内容超过最大字节限制 {policy.max_bytes}"
                            )
                        output.write(chunk)
        except AudioUrlError:
            self._remove_file(dest_path)
            raise
        except requests.Timeout as error:
            self._remove_file(dest_path)
            if deadline_guard.expired or self._clock() >= deadline:
                raise AudioUrlError(total_timeout_message) from error
            raise AudioUrlError(f"audio_url 拉取超时（{policy.timeout_seconds}s）") from error
        except requests.RequestException as error:
            self._remove_file(dest_path)
            if deadline_guard.expired or self._clock() >= deadline:
                raise AudioUrlError(total_timeout_message) from error
            raise AudioUrlError(
                f"audio_url 拉取失败: {_redact_error_text(error, target)}"
            ) from error
        except OSError as error:
            self._remove_file(dest_path)
            if deadline_guard.expired or self._clock() >= deadline:
                raise AudioUrlError(total_timeout_message) from error
            raise AudioUrlError(f"audio_url 落盘失败: {error}") from error
        finally:
            deadline_guard.stop()
            if session is not None:
                session.close()

        if deadline_guard.expired or self._clock() >= deadline:
            self._remove_file(dest_path)
            raise AudioUrlError(total_timeout_message)
        if written == 0:
            self._remove_file(dest_path)
            raise AudioUrlError("audio_url 返回空内容")
        return written


def fetch_audio_url(url: str, dest_path: str, policy: AudioUrlPolicy) -> int:
    """把 `url` 下载到 `dest_path`，返回写入字节数。

    任何策略拒绝、HTTP 失败、超时、超字节或落盘失败都抛 `AudioUrlError`，
    并清理已写入的半截目标文件。
    """
    deadline = time.monotonic() + policy.total_timeout_seconds
    target, host, port = validate_target_url(url, policy)
    # 连接失败不主动失效缓存：缓存只存原始解析 IP，使用前重新校验策略；
    # 短 TTL 到期后自动重查，避免连接抖动时放大 DNS 查询。
    addresses = _resolve_allowed_addresses(
        host,
        port,
        allow_private_ips=policy.allow_private_ips,
        deadline=deadline,
    )
    downloader = PinnedHttpDownloader(policy)
    return downloader.download(target, addresses, dest_path, deadline)
