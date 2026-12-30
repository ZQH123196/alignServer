"""`audio_url` 拉取策略：origin 白名单、公网 IP 校验、固定 IP 连接、禁重定向、超时与字节上限。"""

import http.server
import os
import socket
import ssl
import tempfile
import threading
import time
import unittest
import warnings
from unittest.mock import patch

import audio_url
import requests

from audio_url import (
    AudioUrlError,
    AudioUrlPolicy,
    fetch_audio_url,
    is_allowed_ip,
    is_public_ip,
    parse_allowed_origins,
    redact_url_for_log,
    redact_url_queries,
    validate_target_url,
)


def _policy(
    origins=("http://audio.example:18080",),
    timeout=5,
    max_bytes=100,
    total_timeout=300,
    allow_private_ips=False,
) -> AudioUrlPolicy:
    return AudioUrlPolicy(
        allowed_origins=origins,
        timeout_seconds=timeout,
        total_timeout_seconds=total_timeout,
        max_bytes=max_bytes,
        allow_private_ips=allow_private_ips,
    )


PUBLIC_INFO = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 18080))]

# 本地 TLS 测试自签证书（CN/SAN=127.0.0.1，有效期 100 年），仅用于测试。
_TLS_CERT_PEM = """-----BEGIN CERTIFICATE-----
MIIDHDCCAgSgAwIBAgIUQQaivqAmZffeecnljhzK7ITunq4wDQYJKoZIhvcNAQEL
BQAwFDESMBAGA1UEAwwJMTI3LjAuMC4xMCAXDTI2MTIyMjA0NDcxOFoYDzIxMjYx
MTI4MDQ0NzE4WjAUMRIwEAYDVQQDDAkxMjcuMC4wLjEwggEiMA0GCSqGSIb3DQEB
AQUAA4IBDwAwggEKAoIBAQCjmJ2FuMfgpugLhjg6WTdCJ32Ynkn/iL++kFZpuIMd
z6uahpkOg/m+uk0MozyyeXzR2cT2taZVrcVsLC6j1QJXrUKjT0vSjEJlgmzOQK4Z
5a0Y5ynMVv2z1aKQstnuUfaq2xIufpiq4NkwRTAgn4KPoHnMMfxixdTBdsdKZLWW
RKMF2TC8jp4cLC7DZNgPXT8t1KX4hF440MevFPeERnkcPvzwv+W42Tlqw+49Zqz2
0uWHBMx4DmURLAhwF1TzOebAmKilBx2O1jqAJ89T0kSWAUoHdOzWp5s9gP0UihMi
a/iyLl8sMl5S41YIJqrKSnQzK4+kfo+urzHJLCsCac5tAgMBAAGjZDBiMB0GA1Ud
DgQWBBQfrXU854BNOrfysCu0Oj1s6CcHgDAfBgNVHSMEGDAWgBQfrXU854BNOrfy
sCu0Oj1s6CcHgDAPBgNVHRMBAf8EBTADAQH/MA8GA1UdEQQIMAaHBH8AAAEwDQYJ
KoZIhvcNAQELBQADggEBAACSLLOtrvm1jECLNVn0hoi/1n+dU/qdPDKxc96x3W8N
nsx1U3Y2C0paRZyxxvSmnw2lfnebxsrqfZO2T2YSRQyU8YyhztUFk9K3l10ulxWX
yx/XmoNaw8SI4F2ekdfgv9qtI7LnEaYYUjcbz9ELWkbel7mYTG9I8F41g1KjiEJo
cxf9CZk06yEL7CeDzYBK4LfiOYV8AgPaAZsXXhxaBS93IaEJl6ILKJcegMhwFD4P
JXL+e+N3bvWnF2589DIbHgdx6dZNLErvYOopid10JwW4xehPHJknwSquHlrO7rG6
ZiDdfV/Eus4hn+R/YG3afzqaIQEXmZedRqNYzLP9rtM=
-----END CERTIFICATE-----"""

_TLS_KEY_PEM = """-----BEGIN PRIVATE KEY-----
MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQCjmJ2FuMfgpugL
hjg6WTdCJ32Ynkn/iL++kFZpuIMdz6uahpkOg/m+uk0MozyyeXzR2cT2taZVrcVs
LC6j1QJXrUKjT0vSjEJlgmzOQK4Z5a0Y5ynMVv2z1aKQstnuUfaq2xIufpiq4Nkw
RTAgn4KPoHnMMfxixdTBdsdKZLWWRKMF2TC8jp4cLC7DZNgPXT8t1KX4hF440Mev
FPeERnkcPvzwv+W42Tlqw+49Zqz20uWHBMx4DmURLAhwF1TzOebAmKilBx2O1jqA
J89T0kSWAUoHdOzWp5s9gP0UihMia/iyLl8sMl5S41YIJqrKSnQzK4+kfo+urzHJ
LCsCac5tAgMBAAECggEAC89k28ui/lL+SyAFkiIbrPZt3jqFzAvtZQ6ay7y1a82w
rTyh8wbQXOuqdqBC2FLl5xO0tjzB2nXrhoDKsyrEUFu32lNLUtKrqRQD0oCf26Bq
4R0wYB84PHx5Omn29U9Md+QjHrZ77fttInYe4H6zbbafjwAIINdNodPMf6Xf6A5E
btttP+wjG1RB6jxUsI0BDjOdbQ1Yipeg+7X/ZYsw0/ovwtaYwH/hbjZGCAxypA05
W99RDr11t9XP+hVy94u3fAqi8jzfiClZPVwUtPJbMqFrka/9vXVkYO5qcDqNvpl4
clQ0EzwPbS2vwL5n8xpuMiyknCv6GwNVHKeHUeTK/wKBgQDfiIu9GMmUZ6knx/J2
5guHDrGgUEbSk+5Glt3ILcqqVmyxsZvgwqWSLTGJr1NpDs3QCNLiKrIWVHHHB2SI
4bG+76t/dzuRikY3AoayAay7YMFuoZvK4vfntxLerHYThXDrgGGcM9e7eSOMos+l
06ZC8hzpVys6GJlDTpy4SITxqwKBgQC7W3lK4GVvK71szqYoOhCHozny0XBd+F2+
OoyHB1gVoPaWnpjfXA4oyoiTqq6hOhDbiWUmyMYciz4zvjRANt3IJV3MiqW6Xpta
2RDRzQZ/GWv/1/hrtJ+z54gGsJpfDb3lhCeyitRdQM2dhqmiP+TPSunwaiuKPDIL
KEniD2hYRwKBgBqREvKVeJe/vjXxKJsC+knB8FB6WgB6/m27Tn6VGqol/WMdFcaf
u6fk4SdZBBPPY5ye/9lLc8D9pkweT8+I62Qi/gH3PMguY+vzy+hqFIpslHC+mlKB
qS8L7h0y6BGn4WTL7E3xR2mLmzMCwqUVw4PfXJpK9uM/uy9pr2yjidFjAoGAP2B1
CjAX/+Ai5qCMskTZ/JfpbUsNoKv4QfYaPT7tu/tEDrU9byj7nS7Nvm3ZPq6erzSt
4828vkEX3Hb1w9cLdL23Gg64eu+vy65rsxyQmwPldZj/7qcd8sRaTjEFNyw11WK7
7vhpV9Yo96Vq0niclMZ5lhrD+bHdF8scGv0tRdcCgYEAtr5YnYzlKzDNWiYztlyK
TSqU5jph3WaFZBlp45V0bus++lVx1Puf5xXJWMpfrr2HlxV8nL+Eo4SOpjF3HaLZ
mT98SiLsa5xZPPEkQ/Y5yU5P7gHMXldIVYAVWYxfF4ZHo4RhfIlzFMbNSlGLJYjT
qKZPYKK2dgQSRR7DwmXa5uA=
-----END PRIVATE KEY-----"""


def _server_ssl_context() -> ssl.SSLContext:
    with tempfile.TemporaryDirectory() as tmp:
        cert_path = os.path.join(tmp, "cert.pem")
        key_path = os.path.join(tmp, "key.pem")
        with open(cert_path, "w", encoding="utf-8") as cert_file:
            cert_file.write(_TLS_CERT_PEM)
        with open(key_path, "w", encoding="utf-8") as key_file:
            key_file.write(_TLS_KEY_PEM)
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(certfile=cert_path, keyfile=key_path)
    return context


class _SlowDripHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Length", "100000")
        self.end_headers()
        end_time = time.monotonic() + 5.0
        while time.monotonic() < end_time:
            try:
                self.wfile.write(b"x")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                return
            time.sleep(0.2)

    def log_message(self, format, *args):
        pass


class FakeResponse:
    def __init__(self, status_code=200, chunks=(), headers=None, is_redirect=False, error=None):
        self.status_code = status_code
        self._chunks = list(chunks)
        self.headers = headers or {}
        self.is_redirect = is_redirect
        self._error = error

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def iter_content(self, chunk_size=64 * 1024):
        for chunk in self._chunks:
            if callable(chunk):
                chunk = chunk()
            yield chunk
        if self._error is not None:
            raise self._error


class FakeSession:
    instances: list["FakeSession"] = []
    response: FakeResponse | Exception = FakeResponse()

    def __init__(self):
        self.trust_env = True
        self.closed = False
        self.get_calls: list[tuple[tuple, dict]] = []
        self.adapters: dict[str, object] = {}
        FakeSession.instances.append(self)

    def mount(self, prefix, adapter):
        self.adapters[prefix] = adapter

    def get(self, *args, **kwargs):
        self.get_calls.append((args, kwargs))
        if isinstance(self.response, Exception):
            raise self.response
        return self.response

    def close(self):
        self.closed = True


def _fake_session(response: FakeResponse | Exception):
    class Session(FakeSession):
        pass

    FakeSession.instances = []
    Session.response = response
    return Session


class _DnsCacheIsolatedTestCase(unittest.TestCase):
    def setUp(self):
        super().setUp()
        audio_url.clear_dns_cache()


class OriginParsingTests(unittest.TestCase):
    def test_canonicalizes_default_ports_and_dedupes(self):
        origins, problems = parse_allowed_origins(
            " http://A.EXAMPLE:80 , https://b.example:443/, http://a.example "
        )

        self.assertEqual(problems, [])
        self.assertEqual(origins, ("http://a.example", "https://b.example"))

    def test_rejects_entries_with_path_userinfo_or_bad_scheme(self):
        origins, problems = parse_allowed_origins(
            "ftp://x.example, http://u:p@x.example, http://x.example/path, http://x.example?q=1"
        )

        self.assertEqual(origins, ())
        self.assertEqual(len(problems), 4)
        self.assertTrue(all("AUDIO_URL_ALLOWED_ORIGINS" in p for p in problems))


class TargetValidationTests(unittest.TestCase):
    def test_empty_whitelist_rejects_every_audio_url(self):
        with self.assertRaises(AudioUrlError) as ctx:
            validate_target_url("http://audio.example:18080/a.opus", _policy(origins=()))
        self.assertIn("未配置 AUDIO_URL_ALLOWED_ORIGINS", str(ctx.exception))

    def test_origin_mismatch_is_rejected(self):
        url = "http://audio.example:18081/a.opus"
        with self.assertRaises(AudioUrlError) as ctx:
            validate_target_url(url, _policy())
        self.assertIn("不在白名单", str(ctx.exception))

    def test_scheme_or_userinfo_or_bad_scheme_is_rejected(self):
        for url in (
            "https://audio.example:18080/a.opus",
            "http://user:pass@audio.example:18080/a.opus",
            "ftp://audio.example/a.opus",
            "http:///a.opus",
        ):
            with self.assertRaises(AudioUrlError):
                validate_target_url(url, _policy())

    def test_matching_origin_passes(self):
        target, host, port = validate_target_url(
            "http://audio.example:18080/download/a.opus?x=1", _policy()
        )
        self.assertEqual(target, "http://audio.example:18080/download/a.opus?x=1")
        self.assertEqual((host, port), ("audio.example", 18080))


class PublicIpTests(_DnsCacheIsolatedTestCase):
    def test_public_addresses_allowed(self):
        for address in ("93.184.216.34", "8.8.8.8", "2606:2800:220:1:248:1893:25c8:1946"):
            self.assertTrue(is_public_ip(address), address)

    def test_private_loopback_link_local_and_metadata_rejected(self):
        for address in (
            "127.0.0.1",
            "::1",
            "10.0.0.1",
            "192.168.1.10",
            "172.16.0.5",
            "169.254.169.254",
            "100.100.100.200",
            "0.0.0.0",
            "224.0.0.1",
            "fc00::1",
            "fe80::1",
            "::ffff:127.0.0.1",
        ):
            self.assertFalse(is_public_ip(address), address)

    def test_dns_resolution_rejecting_any_non_public_address(self):
        infos = [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 18080)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", 18080)),
        ]
        with (
            patch("audio_url.socket.getaddrinfo", return_value=infos),
            patch("audio_url.requests.Session", FakeSession),
        ):
            FakeSession.instances = []
            with self.assertRaises(AudioUrlError) as ctx:
                fetch_audio_url(
                    "http://audio.example:18080/a.opus", "/tmp/never-written.opus", _policy()
                )
        self.assertIn("非公网地址", str(ctx.exception))
        self.assertEqual(FakeSession.instances, [])

    def test_default_policy_still_rejects_private_ip_172_30_54_2(self):
        # Arrange
        infos = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("172.30.54.2", 18080))]

        # Act & Assert
        with (
            patch("audio_url.socket.getaddrinfo", return_value=infos),
            patch("audio_url.requests.Session", FakeSession),
        ):
            FakeSession.instances = []
            with self.assertRaises(AudioUrlError) as ctx:
                fetch_audio_url(
                    "http://audio.example:18080/a.opus",
                    "/tmp/never-written.opus",
                    _policy(),
                )
        self.assertIn("非公网地址", str(ctx.exception))
        self.assertEqual(FakeSession.instances, [])

    def test_allow_private_ips_permits_rfc1918_and_ula_on_whitelisted_origin(self):
        # Arrange
        cases = (
            ("172.30.54.2", socket.AF_INET),
            ("10.0.0.1", socket.AF_INET),
            ("192.168.1.10", socket.AF_INET),
            ("fc00::1", socket.AF_INET6),
            ("::ffff:172.30.54.2", socket.AF_INET6),
        )
        with tempfile.TemporaryDirectory() as tmp:
            dest = os.path.join(tmp, "seg.opus")
            for ip, family in cases:
                with self.subTest(ip=ip):
                    audio_url.clear_dns_cache()
                    infos = [(family, socket.SOCK_STREAM, 6, "", (ip, 18080))]
                    session_cls = _fake_session(FakeResponse(chunks=[b"OggS"]))
                    policy = _policy(allow_private_ips=True)

                    # Act
                    with (
                        patch("audio_url.socket.getaddrinfo", return_value=infos),
                        patch("audio_url.requests.Session", session_cls),
                    ):
                        written = fetch_audio_url(
                            "http://audio.example:18080/a.opus", dest, policy
                        )

                    # Assert
                    self.assertEqual(written, 4)
                    self.assertEqual(len(FakeSession.instances), 1)
                    session = FakeSession.instances[0]
                    self.assertFalse(session.trust_env)
                    self.assertEqual(session.adapters["http://"]._addresses, (ip,))

    def test_allow_private_ips_still_rejects_non_whitelisted_origin(self):
        # Arrange
        policy = _policy(allow_private_ips=True)

        # Act & Assert
        with (
            patch("audio_url.socket.getaddrinfo") as getaddrinfo,
            patch("audio_url.requests.Session", FakeSession),
        ):
            FakeSession.instances = []
            with self.assertRaises(AudioUrlError) as ctx:
                fetch_audio_url(
                    "http://other.example:18080/a.opus",
                    "/tmp/never-written.opus",
                    policy,
                )
        self.assertIn("不在白名单", str(ctx.exception))
        getaddrinfo.assert_not_called()
        self.assertEqual(FakeSession.instances, [])

    def test_allow_private_ips_still_rejects_loopback_link_local_metadata_multicast_unspecified_reserved(self):
        # Arrange
        forbidden = (
            ("127.0.0.1", socket.AF_INET),
            ("::1", socket.AF_INET6),
            ("::ffff:127.0.0.1", socket.AF_INET6),
            ("169.254.169.254", socket.AF_INET),
            ("fe80::1", socket.AF_INET6),
            ("::ffff:169.254.169.254", socket.AF_INET6),
            ("0.0.0.0", socket.AF_INET),
            ("::", socket.AF_INET6),
            ("224.0.0.1", socket.AF_INET),
            ("ff02::1", socket.AF_INET6),
            ("240.0.0.1", socket.AF_INET),
            ("255.255.255.255", socket.AF_INET),
            ("100.100.100.200", socket.AF_INET),
            ("192.0.2.1", socket.AF_INET),
            ("2001:db8::1", socket.AF_INET6),
        )
        policy = _policy(allow_private_ips=True)

        # Act & Assert
        for ip, family in forbidden:
            with self.subTest(ip=ip):
                audio_url.clear_dns_cache()
                self.assertFalse(is_allowed_ip(ip, allow_private_ips=True), ip)
                infos = [(family, socket.SOCK_STREAM, 6, "", (ip, 18080))]
                with (
                    patch("audio_url.socket.getaddrinfo", return_value=infos),
                    patch("audio_url.requests.Session", FakeSession),
                ):
                    FakeSession.instances = []
                    with self.assertRaises(AudioUrlError) as ctx:
                        fetch_audio_url(
                            "http://audio.example:18080/a.opus",
                            "/tmp/never-written.opus",
                            policy,
                        )
                self.assertIn(ip, str(ctx.exception))
                self.assertEqual(FakeSession.instances, [])

    def test_allow_private_ips_rejects_mixed_private_and_metadata_dns_result(self):
        # Arrange
        infos = [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("172.30.54.2", 18080)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", 18080)),
        ]
        policy = _policy(allow_private_ips=True)

        # Act & Assert
        with (
            patch("audio_url.socket.getaddrinfo", return_value=infos),
            patch("audio_url.requests.Session", FakeSession),
        ):
            FakeSession.instances = []
            with self.assertRaises(AudioUrlError) as ctx:
                fetch_audio_url(
                    "http://audio.example:18080/a.opus",
                    "/tmp/never-written.opus",
                    policy,
                )
        self.assertIn("169.254.169.254", str(ctx.exception))
        self.assertEqual(FakeSession.instances, [])

    def test_allow_private_ips_still_rejects_redirects_to_disallowed_targets(self):
        # Arrange
        infos = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("172.30.54.2", 18080))]
        policy = _policy(allow_private_ips=True)
        redirect_targets = (
            "http://evil.example:18080/a.opus",
            "http://127.0.0.1:18080/a.opus",
            "http://169.254.169.254/latest/meta-data/",
        )
        with tempfile.TemporaryDirectory() as tmp:
            dest = os.path.join(tmp, "seg.opus")
            for location in redirect_targets:
                with self.subTest(location=location):
                    session_cls = _fake_session(
                        FakeResponse(
                            status_code=302,
                            is_redirect=True,
                            headers={"Location": location},
                        )
                    )

                    # Act & Assert
                    with (
                        patch("audio_url.socket.getaddrinfo", return_value=infos),
                        patch("audio_url.requests.Session", session_cls),
                    ):
                        with self.assertRaises(AudioUrlError) as ctx:
                            fetch_audio_url(
                                "http://audio.example:18080/a.opus", dest, policy
                            )
                    self.assertIn("禁止", str(ctx.exception))
                    self.assertFalse(os.path.exists(dest))
                    self.assertEqual(len(FakeSession.instances), 1)
                    self.assertEqual(len(FakeSession.instances[0].get_calls), 1)
                    _, kwargs = FakeSession.instances[0].get_calls[0]
                    self.assertFalse(kwargs["allow_redirects"])


class PinnedConnectionTests(unittest.TestCase):
    def test_https_connection_uses_validated_ip_but_keeps_hostname_for_sni(self):
        # Arrange
        _, https_pool = audio_url._pinned_pool_classes(("93.184.216.34",))
        connection = https_pool.ConnectionCls(host="audio.example", port=443)
        fake_sock = object()

        # Act
        with (
            patch.object(audio_url, "_connect_pinned_address", return_value=fake_sock) as connect,
            patch("audio_url.socket.getaddrinfo") as getaddrinfo,
        ):
            sock = connection._new_conn()

        # Assert
        self.assertIs(sock, fake_sock)
        self.assertEqual(connection.host, "audio.example")
        self.assertEqual(connect.call_args.args[0], "93.184.216.34")
        self.assertEqual(connect.call_args.args[1], 443)
        getaddrinfo.assert_not_called()

    def test_https_connection_uses_validated_private_ip_and_keeps_original_hostname_for_sni(self):
        # Arrange
        origin_host = "u211364-example.westd.seetacloud.com"
        _, https_pool = audio_url._pinned_pool_classes(("172.30.54.2",))
        connection = https_pool.ConnectionCls(host=origin_host, port=443)
        fake_sock = object()

        # Act
        with (
            patch.object(audio_url, "_connect_pinned_address", return_value=fake_sock) as connect,
            patch("audio_url.socket.getaddrinfo") as getaddrinfo,
        ):
            sock = connection._new_conn()

        # Assert
        self.assertIs(sock, fake_sock)
        self.assertEqual(connection.host, origin_host)
        self.assertEqual(connect.call_args.args[0], "172.30.54.2")
        self.assertEqual(connect.call_args.args[1], 443)
        getaddrinfo.assert_not_called()

    def test_connect_pinned_address_connects_ip_literal_without_dns_lookup(self):
        # Arrange
        with (
            patch("audio_url.socket.socket") as socket_ctor,
            patch("audio_url.socket.getaddrinfo") as getaddrinfo,
        ):
            fake_sock = socket_ctor.return_value

            # Act
            sock = audio_url._connect_pinned_address(
                "93.184.216.34",
                18080,
                5,
                None,
                ((socket.IPPROTO_TCP, socket.TCP_NODELAY, 1),),
            )

        # Assert
        self.assertIs(sock, fake_sock)
        socket_ctor.assert_called_once_with(socket.AF_INET, socket.SOCK_STREAM)
        fake_sock.setsockopt.assert_called_once_with(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        fake_sock.settimeout.assert_called_once_with(5)
        fake_sock.connect.assert_called_once_with(("93.184.216.34", 18080))
        getaddrinfo.assert_not_called()

    def test_http_connection_retries_next_validated_address_without_dns(self):
        # Arrange
        http_pool, _ = audio_url._pinned_pool_classes(("93.184.216.34", "93.184.216.35"))
        connection = http_pool.ConnectionCls(host="audio.example", port=18080)
        fake_sock = object()

        # Act
        with (
            patch.object(
                audio_url,
                "_connect_pinned_address",
                side_effect=[OSError("first down"), fake_sock],
            ) as connect,
            patch("audio_url.socket.getaddrinfo") as getaddrinfo,
        ):
            sock = connection._new_conn()

        # Assert
        self.assertIs(sock, fake_sock)
        self.assertEqual([c.args[0] for c in connect.call_args_list], ["93.184.216.34", "93.184.216.35"])
        getaddrinfo.assert_not_called()


class DnsCacheAndRetryTests(_DnsCacheIsolatedTestCase):
    def test_concurrent_resolution_singleflight_calls_getaddrinfo_once(self):
        started = threading.Event()
        release = threading.Event()
        calls_lock = threading.Lock()
        calls = 0

        def fake_getaddrinfo(*args, **kwargs):
            nonlocal calls
            with calls_lock:
                calls += 1
            started.set()
            release.wait(5.0)
            return PUBLIC_INFO

        results = []
        errors = []
        results_lock = threading.Lock()

        def worker():
            try:
                addresses = audio_url._resolve_allowed_addresses("audio.example", 18080)
                with results_lock:
                    results.append(addresses)
            except BaseException as error:  # noqa: BLE001
                with results_lock:
                    errors.append(error)

        with (
            patch.dict(os.environ, {"AUDIO_URL_DNS_CACHE_TTL_SEC": "60"}),
            patch("audio_url.socket.getaddrinfo", side_effect=fake_getaddrinfo),
        ):
            threads = [threading.Thread(target=worker) for _ in range(20)]
            for thread in threads:
                thread.start()
            self.assertTrue(started.wait(2.0))
            time.sleep(0.1)
            release.set()
            for thread in threads:
                thread.join(5.0)
                self.assertFalse(thread.is_alive())

        self.assertEqual(errors, [])
        self.assertEqual(len(results), 20)
        self.assertTrue(all(addresses == ("93.184.216.34",) for addresses in results))
        self.assertEqual(calls, 1)

    def test_cache_hits_within_ttl_and_refreshes_after_expiry(self):
        clock = {"now": 100.0}
        calls = 0

        def fake_getaddrinfo(*args, **kwargs):
            nonlocal calls
            calls += 1
            return PUBLIC_INFO

        with (
            patch.dict(os.environ, {"AUDIO_URL_DNS_CACHE_TTL_SEC": "60"}),
            patch("audio_url.time.monotonic", side_effect=lambda: clock["now"]),
            patch("audio_url.socket.getaddrinfo", side_effect=fake_getaddrinfo),
        ):
            self.assertEqual(
                audio_url._resolve_allowed_addresses("audio.example", 18080),
                ("93.184.216.34",),
            )
            clock["now"] = 159.9
            audio_url._resolve_allowed_addresses("audio.example", 18080)
            self.assertEqual(calls, 1)

            clock["now"] = 160.1
            audio_url._resolve_allowed_addresses("audio.example", 18080)
            self.assertEqual(calls, 2)

            audio_url.clear_dns_cache()
            audio_url._resolve_allowed_addresses("audio.example", 18080)
            self.assertEqual(calls, 3)

    def test_zero_ttl_disables_cache(self):
        with (
            patch.dict(os.environ, {"AUDIO_URL_DNS_CACHE_TTL_SEC": "0"}),
            patch("audio_url.socket.getaddrinfo", return_value=PUBLIC_INFO) as getaddrinfo,
        ):
            audio_url._resolve_allowed_addresses("audio.example", 18080)
            audio_url._resolve_allowed_addresses("audio.example", 18080)
        self.assertEqual(getaddrinfo.call_count, 2)

    def test_ip_literal_skips_getaddrinfo_but_still_checks_policy(self):
        with patch("audio_url.socket.getaddrinfo") as getaddrinfo:
            self.assertEqual(
                audio_url._resolve_allowed_addresses("93.184.216.34", 18080),
                ("93.184.216.34",),
            )
            getaddrinfo.assert_not_called()
            with self.assertRaises(AudioUrlError) as ctx:
                audio_url._resolve_allowed_addresses("127.0.0.1", 18080)
            self.assertIn("非公网地址", str(ctx.exception))

    def test_transient_dns_error_retries_with_backoff_and_self_heals(self):
        transient = socket.gaierror(
            socket.EAI_AGAIN, "Temporary failure in name resolution"
        )
        calls = {"count": 0}

        def flaky(*args, **kwargs):
            calls["count"] += 1
            if calls["count"] <= 2:
                raise transient
            return PUBLIC_INFO

        with (
            patch.dict(os.environ, {"AUDIO_URL_DNS_CACHE_TTL_SEC": "0"}),
            patch("audio_url.socket.getaddrinfo", side_effect=flaky) as getaddrinfo,
            patch("audio_url.time.sleep") as sleep,
        ):
            self.assertEqual(
                audio_url._resolve_allowed_addresses("audio.example", 18080),
                ("93.184.216.34",),
            )
        self.assertEqual(getaddrinfo.call_count, 3)
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [0.15, 0.35])

    def test_exhausted_transient_retries_raise_and_failures_are_not_cached(self):
        failure = socket.gaierror(
            socket.EAI_AGAIN, "Temporary failure in name resolution"
        )
        with (
            patch.dict(os.environ, {"AUDIO_URL_DNS_CACHE_TTL_SEC": "60"}),
            patch("audio_url.time.monotonic", return_value=100.0),
            patch("audio_url.time.sleep"),
        ):
            with patch(
                "audio_url.socket.getaddrinfo", side_effect=failure
            ) as failing:
                with self.assertRaises(AudioUrlError) as ctx:
                    audio_url._resolve_allowed_addresses("audio.example", 18080)
            self.assertIn("主机解析失败", str(ctx.exception))
            self.assertEqual(failing.call_count, 3)

            with patch(
                "audio_url.socket.getaddrinfo", return_value=PUBLIC_INFO
            ) as succeeding:
                self.assertEqual(
                    audio_url._resolve_allowed_addresses("audio.example", 18080),
                    ("93.184.216.34",),
                )
            self.assertEqual(succeeding.call_count, 1)

    def test_permanent_dns_error_fails_fast_without_retry(self):
        failure = socket.gaierror(socket.EAI_NONAME, "Name or service not known")
        with (
            patch(
                "audio_url.socket.getaddrinfo", side_effect=failure
            ) as getaddrinfo,
            patch("audio_url.time.sleep") as sleep,
        ):
            with self.assertRaises(AudioUrlError) as ctx:
                audio_url._resolve_allowed_addresses("audio.example", 18080)
        self.assertIn("主机解析失败", str(ctx.exception))
        self.assertEqual(getaddrinfo.call_count, 1)
        sleep.assert_not_called()

    def test_retry_uses_resolution_budget_not_caller_deadline(self):
        clock = {"now": 200.0}
        sleep_calls = []

        def fake_sleep(delay):
            sleep_calls.append(delay)
            clock["now"] += delay

        failure = socket.gaierror(
            socket.EAI_AGAIN, "Temporary failure in name resolution"
        )

        def query(host, port):
            raise failure

        resolver = audio_url.SingleFlightDnsResolver(
            query_fn=query,
            clock=lambda: clock["now"],
            sleep_fn=fake_sleep,
            ttl_fn=lambda: 0.0,
            resolution_timeout_seconds=0.2,
        )
        # 调用者 deadline 只有 50ms，但共享解析预算 0.2s 决定重试节奏：
        # 第一次退避 0.15s 仍会执行，证明 deadline 未截断单飞解析。
        with self.assertRaises(AudioUrlError):
            resolver.resolve("audio.example", 18080, deadline=200.05)
        self.assertEqual(sleep_calls, [0.15])
        self.assertLessEqual(clock["now"], 200.2)

    def test_singleflight_waiter_respects_deadline(self):
        started = threading.Event()
        release = threading.Event()

        def blocking_getaddrinfo(*args, **kwargs):
            started.set()
            release.wait(5.0)
            return PUBLIC_INFO

        def leader():
            try:
                audio_url._resolve_allowed_addresses("audio.example", 18080)
            except BaseException:
                pass

        with (
            patch.dict(os.environ, {"AUDIO_URL_DNS_CACHE_TTL_SEC": "0"}),
            patch(
                "audio_url.socket.getaddrinfo", side_effect=blocking_getaddrinfo
            ),
        ):
            thread = threading.Thread(target=leader)
            thread.start()
            self.assertTrue(started.wait(2.0))
            started_at = time.monotonic()
            try:
                with self.assertRaises(AudioUrlError):
                    audio_url._resolve_allowed_addresses(
                        "audio.example",
                        18080,
                        deadline=time.monotonic() + 0.05,
                    )
            finally:
                release.set()
                thread.join(5.0)
        self.assertLess(time.monotonic() - started_at, 1.0)

    def test_cache_revalidates_allow_private_ips_policy_on_every_call(self):
        private_infos = [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("172.30.54.2", 18080))
        ]
        with (
            patch.dict(os.environ, {"AUDIO_URL_DNS_CACHE_TTL_SEC": "60"}),
            patch(
                "audio_url.socket.getaddrinfo", return_value=private_infos
            ) as getaddrinfo,
        ):
            self.assertEqual(
                audio_url._resolve_allowed_addresses(
                    "audio.example", 18080, allow_private_ips=True
                ),
                ("172.30.54.2",),
            )
            self.assertEqual(getaddrinfo.call_count, 1)
            with self.assertRaises(AudioUrlError) as ctx:
                audio_url._resolve_allowed_addresses(
                    "audio.example", 18080, allow_private_ips=False
                )
            self.assertIn("非公网地址", str(ctx.exception))
            self.assertEqual(getaddrinfo.call_count, 1)
            self.assertEqual(
                audio_url._resolve_allowed_addresses(
                    "audio.example", 18080, allow_private_ips=True
                ),
                ("172.30.54.2",),
            )
            self.assertEqual(getaddrinfo.call_count, 1)


class RedactionTests(unittest.TestCase):
    def test_url_for_log_replaces_query_string(self):
        self.assertEqual(
            redact_url_for_log("http://audio.example:18080/download/a.opus?token=secret&x=1"),
            "http://audio.example:18080/download/a.opus?***",
        )

    def test_url_for_log_keeps_url_without_query(self):
        url = "http://audio.example:18080/download/a.opus"
        self.assertEqual(redact_url_for_log(url), url)

    def test_url_queries_in_error_text_are_redacted(self):
        message = "failed http://audio.example:18080/a.opus?token=secret while saving"
        self.assertEqual(
            redact_url_queries(message),
            "failed http://audio.example:18080/a.opus?*** while saving",
        )


class FetchAudioUrlTests(_DnsCacheIsolatedTestCase):
    def setUp(self):
        super().setUp()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dest = os.path.join(self.tmp.name, "seg.opus")
        self.getaddrinfo = patch("audio_url.socket.getaddrinfo", return_value=PUBLIC_INFO)
        self.getaddrinfo.start()
        self.addCleanup(self.getaddrinfo.stop)

    def _fetch(self, response, policy=None, url="http://audio.example:18080/download/a.opus"):
        session_cls = _fake_session(response)
        with patch("audio_url.requests.Session", session_cls):
            result = fetch_audio_url(url, self.dest, policy or _policy())
        return result, session_cls

    def test_happy_path_writes_bytes_and_disables_env_proxy_and_redirects(self):
        result, _session_cls = self._fetch(FakeResponse(chunks=[b"OggS", b"-data"]))

        self.assertEqual(result, 9)
        with open(self.dest, "rb") as file:
            self.assertEqual(file.read(), b"OggS-data")
        instances = FakeSession.instances
        self.assertEqual(len(instances), 1)
        session = instances[0]
        self.assertFalse(session.trust_env)
        self.assertTrue(session.closed)
        _, kwargs = session.get_calls[0]
        self.assertFalse(kwargs["allow_redirects"])
        self.assertTrue(kwargs["stream"])
        self.assertEqual(kwargs["timeout"], (5, 5))
        self.assertEqual(set(session.adapters), {"http://", "https://"})
        self.assertEqual(session.adapters["http://"]._addresses, ("93.184.216.34",))

    def test_redirect_is_rejected(self):
        with self.assertRaises(AudioUrlError) as ctx:
            self._fetch(FakeResponse(status_code=302, is_redirect=True))
        self.assertIn("禁止", str(ctx.exception))
        self.assertFalse(os.path.exists(self.dest))

    def test_non_2xx_status_is_rejected(self):
        with self.assertRaises(AudioUrlError) as ctx:
            self._fetch(FakeResponse(status_code=500))
        self.assertIn("HTTP 500", str(ctx.exception))
        self.assertFalse(os.path.exists(self.dest))

    def test_content_length_over_limit_is_rejected(self):
        with self.assertRaises(AudioUrlError) as ctx:
            self._fetch(FakeResponse(headers={"Content-Length": "101"}), policy=_policy(max_bytes=100))
        self.assertIn("最大字节限制", str(ctx.exception))
        self.assertFalse(os.path.exists(self.dest))

    def test_streamed_over_limit_is_rejected_and_partial_file_removed(self):
        with self.assertRaises(AudioUrlError) as ctx:
            self._fetch(FakeResponse(chunks=[b"a" * 60, b"b" * 60]), policy=_policy(max_bytes=100))
        self.assertIn("最大字节限制", str(ctx.exception))
        self.assertFalse(os.path.exists(self.dest))

    def test_timeout_is_rejected(self):
        with self.assertRaises(AudioUrlError) as ctx:
            self._fetch(requests.Timeout("read timed out"))
        self.assertIn("超时", str(ctx.exception))
        self.assertFalse(os.path.exists(self.dest))

    def test_network_error_is_rejected(self):
        with self.assertRaises(AudioUrlError) as ctx:
            self._fetch(requests.ConnectionError("connection reset"))
        self.assertIn("拉取失败", str(ctx.exception))
        self.assertFalse(os.path.exists(self.dest))

    def test_empty_body_is_rejected(self):
        with self.assertRaises(AudioUrlError) as ctx:
            self._fetch(FakeResponse(chunks=[]))
        self.assertIn("空内容", str(ctx.exception))
        self.assertFalse(os.path.exists(self.dest))

    def test_total_duration_limit_rejects_slow_drip_and_removes_partial_file(self):
        clock = {"now": 0.0}

        def slow_chunk(payload):
            def produce():
                clock["now"] += 3.0
                return payload
            return produce

        response = FakeResponse(chunks=[slow_chunk(b"a"), slow_chunk(b"b")])
        with patch("audio_url.time.monotonic", side_effect=lambda: clock["now"]):
            with self.assertRaises(AudioUrlError) as ctx:
                self._fetch(response, policy=_policy(total_timeout=5))

        self.assertIn("总时长", str(ctx.exception))
        self.assertFalse(os.path.exists(self.dest))

    def test_total_duration_limit_interrupts_real_slow_drip_socket(self):
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _SlowDripHandler)
        server.daemon_threads = True
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{port}/slow.opus"
        policy = _policy(
            origins=(f"http://127.0.0.1:{port}",),
            timeout=5,
            total_timeout=1,
            max_bytes=1_000_000,
        )

        started = time.monotonic()
        with patch("audio_url._resolve_allowed_addresses", return_value=("127.0.0.1",)):
            with self.assertRaises(AudioUrlError) as ctx:
                fetch_audio_url(url, self.dest, policy)
        elapsed = time.monotonic() - started

        self.assertIn("总时长", str(ctx.exception))
        self.assertLess(elapsed, 3.0)
        self.assertFalse(os.path.exists(self.dest))

    def test_total_duration_limit_interrupts_slow_response_headers(self):
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        port = listener.getsockname()[1]
        release = threading.Event()

        def serve():
            try:
                conn, _ = listener.accept()
            except OSError:
                return
            with conn:
                try:
                    conn.recv(1024)
                except OSError:
                    pass
                release.wait(3.0)

        thread = threading.Thread(target=serve, daemon=True)
        thread.start()
        self.addCleanup(listener.close)
        self.addCleanup(release.set)
        url = f"http://127.0.0.1:{port}/slow.opus"
        policy = _policy(
            origins=(f"http://127.0.0.1:{port}",),
            timeout=5,
            total_timeout=1,
            max_bytes=1_000_000,
        )

        started = time.monotonic()
        with patch("audio_url._resolve_allowed_addresses", return_value=("127.0.0.1",)):
            with self.assertRaises(AudioUrlError) as ctx:
                fetch_audio_url(url, self.dest, policy)
        elapsed = time.monotonic() - started

        self.assertIn("总时长", str(ctx.exception))
        self.assertLess(elapsed, 2.5)
        self.assertFalse(os.path.exists(self.dest))

    def _fetch_tls_without_verify(self, url, policy):
        original_get = requests.Session.get

        def get_without_verify(session, request_url, **kwargs):
            kwargs.setdefault("verify", False)
            return original_get(session, request_url, **kwargs)

        with (
            warnings.catch_warnings(),
            patch("audio_url._resolve_allowed_addresses", return_value=("127.0.0.1",)),
            patch.object(requests.Session, "get", get_without_verify),
        ):
            warnings.simplefilter("ignore")
            fetch_audio_url(url, self.dest, policy)

    def _tls_policy(self, port):
        return _policy(
            origins=(f"https://127.0.0.1:{port}",),
            timeout=5,
            total_timeout=1,
            max_bytes=1_000_000,
        )

    def test_total_duration_limit_interrupts_tls_handshake_stall(self):
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        port = listener.getsockname()[1]
        release = threading.Event()

        def serve():
            try:
                conn, _ = listener.accept()
            except OSError:
                return
            with conn:
                release.wait(3.0)

        threading.Thread(target=serve, daemon=True).start()
        self.addCleanup(listener.close)
        self.addCleanup(release.set)
        url = f"https://127.0.0.1:{port}/slow.opus"

        started = time.monotonic()
        with self.assertRaises(AudioUrlError) as ctx:
            self._fetch_tls_without_verify(url, self._tls_policy(port))
        elapsed = time.monotonic() - started

        self.assertIn("总时长", str(ctx.exception))
        self.assertLess(elapsed, 2.5)
        self.assertFalse(os.path.exists(self.dest))

    def test_total_duration_limit_interrupts_https_slow_headers(self):
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        port = listener.getsockname()[1]
        release = threading.Event()
        context = _server_ssl_context()

        def serve():
            try:
                conn, _ = listener.accept()
            except OSError:
                return
            try:
                tls_conn = context.wrap_socket(conn, server_side=True)
            except (OSError, ssl.SSLError):
                conn.close()
                return
            with tls_conn:
                try:
                    tls_conn.recv(4096)
                except (OSError, ssl.SSLError):
                    pass
                release.wait(3.0)

        threading.Thread(target=serve, daemon=True).start()
        self.addCleanup(listener.close)
        self.addCleanup(release.set)
        url = f"https://127.0.0.1:{port}/slow.opus"

        started = time.monotonic()
        with self.assertRaises(AudioUrlError) as ctx:
            self._fetch_tls_without_verify(url, self._tls_policy(port))
        elapsed = time.monotonic() - started

        self.assertIn("总时长", str(ctx.exception))
        self.assertLess(elapsed, 2.5)
        self.assertFalse(os.path.exists(self.dest))

    def test_total_duration_limit_interrupts_https_slow_drip(self):
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        port = listener.getsockname()[1]
        context = _server_ssl_context()

        def serve():
            try:
                conn, _ = listener.accept()
            except OSError:
                return
            try:
                tls_conn = context.wrap_socket(conn, server_side=True)
            except (OSError, ssl.SSLError):
                conn.close()
                return
            with tls_conn:
                try:
                    tls_conn.recv(4096)
                    tls_conn.sendall(
                        b"HTTP/1.1 200 OK\r\n"
                        b"Content-Length: 100000\r\n"
                        b"Connection: close\r\n\r\n"
                    )
                except (OSError, ssl.SSLError):
                    return
                end_time = time.monotonic() + 5.0
                while time.monotonic() < end_time:
                    try:
                        tls_conn.sendall(b"x")
                    except (BrokenPipeError, ConnectionResetError, OSError, ssl.SSLError):
                        return
                    time.sleep(0.2)

        threading.Thread(target=serve, daemon=True).start()
        self.addCleanup(listener.close)
        url = f"https://127.0.0.1:{port}/slow.opus"

        started = time.monotonic()
        with self.assertRaises(AudioUrlError) as ctx:
            self._fetch_tls_without_verify(url, self._tls_policy(port))
        elapsed = time.monotonic() - started

        self.assertIn("总时长", str(ctx.exception))
        self.assertLess(elapsed, 3.0)
        self.assertFalse(os.path.exists(self.dest))

    def test_network_error_does_not_leak_query_string(self):
        secret = "token=super-secret"
        url = f"http://audio.example:18080/download/a.opus?{secret}"
        error = requests.ConnectionError(
            f"Max retries exceeded with url: /download/a.opus?{secret}"
        )

        with self.assertRaises(AudioUrlError) as ctx:
            self._fetch(error, url=url)

        self.assertNotIn("super-secret", str(ctx.exception))
        self.assertIn("?***", str(ctx.exception))
        self.assertFalse(os.path.exists(self.dest))


class DependencyInjectionBoundaryTests(unittest.TestCase):
    """重构后的三层内聚对象：可注入时钟、查询函数与下载会话。"""

    def test_url_security_policy_object_matches_module_functions(self):
        policy = audio_url.UrlSecurityPolicy(
            allowed_origins=("http://audio.example:18080",),
            timeout_seconds=5,
            max_bytes=100,
        )
        self.assertEqual(
            policy.validate_target_url("http://audio.example:18080/a.opus"),
            validate_target_url("http://audio.example:18080/a.opus", policy),
        )
        self.assertTrue(policy.is_public_ip("93.184.216.34"))
        self.assertFalse(policy.is_allowed_ip("10.0.0.1"))
        self.assertEqual(policy.redact_url_for_log("http://x/a?token=1"), "http://x/a?***")

    def test_single_flight_resolver_injected_clock_serves_cache_and_refreshes(self):
        tick = {"now": 100.0}
        calls = []

        def query(host, port):
            calls.append((host, port))
            return ("93.184.216.34",)

        resolver = audio_url.SingleFlightDnsResolver(
            query_fn=query,
            clock=lambda: tick["now"],
            sleep_fn=lambda _delay: None,
            ttl_fn=lambda: 60.0,
        )
        self.assertEqual(resolver.resolve("audio.example", 18080), ("93.184.216.34",))
        tick["now"] = 159.9
        resolver.resolve("audio.example", 18080)
        self.assertEqual(len(calls), 1)
        tick["now"] = 160.1
        resolver.resolve("audio.example", 18080)
        self.assertEqual(len(calls), 2)
        resolver.clear_cache()
        resolver.resolve("audio.example", 18080)
        self.assertEqual(len(calls), 3)

    def test_single_flight_resolver_injected_sleep_backoff_sequence(self):
        sleeps = []
        clock = {"now": 200.0}

        def query(host, port):
            raise socket.gaierror(socket.EAI_AGAIN, "temporary")

        def fake_sleep(delay):
            sleeps.append(delay)
            clock["now"] += delay

        resolver = audio_url.SingleFlightDnsResolver(
            query_fn=query,
            clock=lambda: clock["now"],
            sleep_fn=fake_sleep,
            ttl_fn=lambda: 0.0,
        )
        with self.assertRaises(AudioUrlError):
            resolver.resolve("audio.example", 18080)
        self.assertEqual(sleeps, [0.15, 0.35])

        sleeps.clear()
        clock["now"] = 200.0
        # 新语义：leader/waiter 的 deadline 只约束等待，不截断共享解析预算。
        with self.assertRaises(AudioUrlError):
            resolver.resolve("audio.example", 18080, deadline=200.2)
        self.assertEqual(sleeps, [0.15, 0.35])
        self.assertGreater(clock["now"], 200.2)

    def test_pinned_http_downloader_accepts_injected_session_factory(self):
        dest = os.path.join(tempfile.gettempdir(), "alignserver-downloader-test.opus")
        if os.path.exists(dest):
            os.remove(dest)
        self.addCleanup(lambda: os.path.exists(dest) and os.remove(dest))

        class Response:
            status_code = 200
            headers = {}
            is_redirect = False

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def iter_content(self, chunk_size=64 * 1024):
                yield b"OggS"

        class Session:
            def get(self, target, **kwargs):
                self.kwargs = kwargs
                return Response()

            def close(self):
                self.closed = True

        session = Session()
        guards = []

        def session_factory(addresses, guard):
            guards.append(guard)
            return session

        downloader = audio_url.PinnedHttpDownloader(
            _policy(),
            session_factory=session_factory,
            clock=lambda: 100.0,
        )
        written = downloader.download(
            "http://audio.example:18080/a.opus",
            ("93.184.216.34",),
            dest,
            10_000.0,
        )
        self.assertEqual(written, 4)
        self.assertFalse(session.kwargs["allow_redirects"])
        self.assertTrue(session.closed)
        self.assertEqual(len(guards), 1)
        self.assertFalse(guards[0].expired)
        self.assertAlmostEqual(guards[0].remaining(), 9_900.0)
