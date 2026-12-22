"""`audio_url` 拉取策略：origin 白名单、公网 IP 校验、禁重定向、超时与字节上限。"""

import os
import socket
import tempfile
import unittest
from unittest.mock import patch

import requests

from audio_url import (
    AudioUrlError,
    AudioUrlPolicy,
    fetch_audio_url,
    is_public_ip,
    parse_allowed_origins,
    validate_target_url,
)


def _policy(origins=("http://audio.example:18080",), timeout=5, max_bytes=100) -> AudioUrlPolicy:
    return AudioUrlPolicy(allowed_origins=origins, timeout_seconds=timeout, max_bytes=max_bytes)


PUBLIC_INFO = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 18080))]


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
        FakeSession.instances.append(self)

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


class PublicIpTests(unittest.TestCase):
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


class FetchAudioUrlTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dest = os.path.join(self.tmp.name, "seg.opus")
        self.getaddrinfo = patch("audio_url.socket.getaddrinfo", return_value=PUBLIC_INFO)
        self.getaddrinfo.start()
        self.addCleanup(self.getaddrinfo.stop)

    def _fetch(self, response, policy=None):
        session_cls = _fake_session(response)
        with patch("audio_url.requests.Session", session_cls):
            result = fetch_audio_url(
                "http://audio.example:18080/download/a.opus",
                self.dest,
                policy or _policy(),
            )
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
