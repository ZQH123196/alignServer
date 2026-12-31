"""alignServer 只读可观测指标：任务摘要、进程面与 GPU 安全采样。

本模块只依赖标准库，负责把 ``TaskProgressRegistry`` 与 ``alignment_metrics`` 的
现成数据格式化成标准 Prometheus 文本。GPU 采样走 ``nvidia-ml-py`` 提供的
``pynvml``（见 pyproject.toml），缺依赖、无卡或采样异常一律降级为零值并记录
可诊断日志，不向端点与业务抛异常；初始化失败后会限频重试，避免一次瞬时失败
让指标永久为 0。
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from collections import deque
from typing import Callable

KNOWN_OPS = ("asr", "fa_only", "cloud_hotword")
KNOWN_TASK_STATUSES = ("done", "failed")
KNOWN_REQUEST_STATUSES = ("success", "failed")
DURATION_PHASES = ("queue", "compute")
SUMMARY_QUANTILES = (0.5, 0.9, 0.99)
SUMMARY_MAX_SAMPLES = 2048

MODE_TO_OP = {
    "ASR": "asr",
    "ForcedAligner": "fa_only",
    "CloudHotword": "cloud_hotword",
}

_PROCESS_START_MONOTONIC = time.monotonic()


def mode_to_op(mode: str) -> str:
    """把请求模式名归一成稳定的指标标签值。"""
    raw = (mode or "").strip()
    if raw in MODE_TO_OP:
        return MODE_TO_OP[raw]
    normalized = raw.lower().replace(" ", "_").replace("-", "_")
    return normalized or "unknown"


def _safe_seconds(value: object) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(number) or number < 0:
        return 0.0
    return number


def _quantile(samples: list[float], q: float) -> float:
    if not samples:
        return 0.0
    ordered = sorted(samples)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


class TaskMetricsTracker:
    """任务终态计数与排队/计算耗时摘要，供 ``TaskProgressRegistry`` 组合。

    耗时摘要保留最近 ``SUMMARY_MAX_SAMPLES`` 次观测计算分位，累计和与计数不截断。
    """

    def __init__(self, max_samples: int = SUMMARY_MAX_SAMPLES) -> None:
        self._lock = threading.Lock()
        self._max_samples = max(1, int(max_samples))
        self._terminal = {status: 0 for status in KNOWN_TASK_STATUSES}
        self._requests: dict[tuple[str, str], int] = {}
        self._samples = {phase: deque(maxlen=self._max_samples) for phase in DURATION_PHASES}
        self._sums = {phase: 0.0 for phase in DURATION_PHASES}
        self._counts = {phase: 0 for phase in DURATION_PHASES}

    def _observe_locked(self, phase: str, value: float) -> None:
        seconds = _safe_seconds(value)
        self._samples[phase].append(seconds)
        self._sums[phase] += seconds
        self._counts[phase] += 1

    def record_terminal(
        self,
        *,
        op: str,
        status: str,
        queue_seconds: float,
        compute_seconds: float | None = None,
    ) -> None:
        """登记一个对齐任务终态及其排队/计算耗时。"""
        normalized_status = "done" if status == "done" else "failed"
        request_status = "success" if normalized_status == "done" else "failed"
        normalized_op = str(op or "unknown")
        with self._lock:
            self._terminal[normalized_status] = self._terminal.get(normalized_status, 0) + 1
            key = (normalized_op, request_status)
            self._requests[key] = self._requests.get(key, 0) + 1
            self._observe_locked("queue", queue_seconds)
            if compute_seconds is not None:
                self._observe_locked("compute", compute_seconds)

    def snapshot(self) -> dict:
        with self._lock:
            samples = {phase: list(values) for phase, values in self._samples.items()}
            sums = dict(self._sums)
            counts = dict(self._counts)
            terminal = dict(self._terminal)
            requests = [
                {"op": op, "status": status, "value": value}
                for (op, status), value in sorted(self._requests.items())
            ]
        duration = {}
        for phase in DURATION_PHASES:
            duration[phase] = {
                "sum": sums.get(phase, 0.0),
                "count": counts.get(phase, 0),
                "quantiles": {
                    str(q): _quantile(samples.get(phase, []), q)
                    for q in SUMMARY_QUANTILES
                },
            }
        return {
            "terminal_total": terminal,
            "requests_total": requests,
            "duration": duration,
        }

    def reset(self) -> None:
        with self._lock:
            self._terminal = {status: 0 for status in KNOWN_TASK_STATUSES}
            self._requests.clear()
            for phase in DURATION_PHASES:
                self._samples[phase].clear()
                self._sums[phase] = 0.0
                self._counts[phase] = 0


def empty_task_snapshot() -> dict:
    return {
        "waiting": 0,
        "running": 0,
        "inflight_by_op": {},
        "terminal_total": {status: 0 for status in KNOWN_TASK_STATUSES},
        "requests_total": [],
        "duration": {
            phase: {"sum": 0.0, "count": 0, "quantiles": {str(q): 0.0 for q in SUMMARY_QUANTILES}}
            for phase in DURATION_PHASES
        },
    }


_LOGGER = logging.getLogger(__name__)
GPU_SAMPLE_INIT_RETRY_SECONDS = 30.0


def _import_pynvml():
    import pynvml

    return pynvml


def _emit_log(level: str, message: str) -> None:
    """优先写入服务统一异步日志；独立使用本模块时退回标准 logging。"""
    try:
        import runtime_observability

        if level == "WARN":
            runtime_observability.log_warn(message)
        else:
            runtime_observability.log_info(message)
        return
    except Exception:
        pass
    try:
        _LOGGER.log(logging.WARNING if level == "WARN" else logging.INFO, message)
    except Exception:
        pass


class GpuSampler:
    """轻量 NVML 采样，惰性初始化并在任何异常下降级为零值。

    初始化失败后会按 ``retry_seconds`` 限频重试，成功时记录设备名（如
    ``NVIDIA GeForce RTX 4080 SUPER``）；同一失败原因只记一次告警，避免抓取
    周期刷屏。
    """

    def __init__(
        self,
        loader: Callable[[], object] | None = None,
        *,
        clock: Callable[[], float] | None = None,
        retry_seconds: float = GPU_SAMPLE_INIT_RETRY_SECONDS,
        warn: Callable[[str], None] | None = None,
        info: Callable[[str], None] | None = None,
    ) -> None:
        self._loader = loader or _import_pynvml
        self._clock = clock or time.monotonic
        self._retry_seconds = max(0.0, float(retry_seconds))
        self._warn = warn or (lambda message: _emit_log("WARN", message))
        self._info = info or (lambda message: _emit_log("INFO", message))
        self._lock = threading.Lock()
        self._attempted = False
        self._nvml = None
        self._handle = None
        self._available = False
        self._next_retry_at = 0.0
        self._last_issue: str | None = None

    def _log_issue(self, issue: str) -> None:
        if issue == self._last_issue:
            return
        self._last_issue = issue
        try:
            self._warn(f"[GPU 指标] {issue}")
        except Exception:
            pass

    def _shutdown_quietly(self, module) -> None:
        shutdown = getattr(module, "nvmlShutdown", None)
        if callable(shutdown):
            try:
                shutdown()
            except Exception:
                pass

    def _device_name_locked(self) -> str:
        getter = getattr(self._nvml, "nvmlDeviceGetName", None)
        if not callable(getter):
            return "unknown"
        try:
            name = getter(self._handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8", errors="replace")
            text = str(name).strip()
            return text or "unknown"
        except Exception:
            return "unknown"

    def _mark_unavailable(self, now: float) -> None:
        self._nvml = None
        self._handle = None
        self._available = False
        self._next_retry_at = now + self._retry_seconds

    def _initialize_locked(self) -> None:
        now = self._clock()
        module = None
        initialized = False
        try:
            module = self._loader()
            if module is None:
                raise RuntimeError("pynvml loader 返回空模块")
            module.nvmlInit()
            initialized = True
            count = int(module.nvmlDeviceGetCount())
            if count <= 0:
                raise RuntimeError("NVML 未发现 GPU 设备（count=0）")
            handle = module.nvmlDeviceGetHandleByIndex(0)
            self._nvml = module
            self._handle = handle
            self._available = True
            self._next_retry_at = 0.0
            recovery = self._last_issue is not None
            self._last_issue = None
            name = self._device_name_locked()
            prefix = "GPU 采样已恢复" if recovery else "GPU 采样已启用"
            try:
                self._info(f"[GPU 指标] {prefix} | 设备={name}")
            except Exception:
                pass
        except ImportError as exc:
            if initialized and module is not None:
                self._shutdown_quietly(module)
            self._mark_unavailable(now)
            missing = getattr(exc, "name", None) or "pynvml"
            self._log_issue(
                f"缺少 NVML 绑定依赖 {missing}（nvidia-ml-py）；"
                "请执行 ./autoInstall.sh 或 uv sync --frozen 安装后重启"
            )
        except Exception as exc:
            if initialized and module is not None:
                self._shutdown_quietly(module)
            self._mark_unavailable(now)
            self._log_issue(
                f"NVML 初始化失败（{type(exc).__name__}: {exc}）；"
                "将限频重试，若无 GPU/驱动未加载则保持降级"
            )

    def sample(self) -> tuple[float, float, float]:
        """返回 ``(utilization_ratio, memory_used_bytes, available)``，失败为零值。"""
        with self._lock:
            now = self._clock()
            if not self._attempted:
                self._attempted = True
                self._initialize_locked()
            elif not self._available and now >= self._next_retry_at:
                self._initialize_locked()
            if not self._available or self._nvml is None or self._handle is None:
                return 0.0, 0.0, 0.0
            try:
                utilization = self._nvml.nvmlDeviceGetUtilizationRates(self._handle)
                memory = self._nvml.nvmlDeviceGetMemoryInfo(self._handle)
                raw_util = float(getattr(utilization, "gpu", 0.0) or 0.0)
                used = float(getattr(memory, "used", 0.0) or 0.0)
                if not math.isfinite(raw_util) or not math.isfinite(used):
                    raise ValueError(f"NVML 指标非有限值（util={raw_util}, used={used}）")
                ratio = min(1.0, max(0.0, raw_util / 100.0))
                self._last_issue = None
                return ratio, max(0.0, used), 1.0
            except Exception as exc:
                self._log_issue(
                    f"NVML 采样失败（{type(exc).__name__}: {exc}）；本次降级为 0"
                )
                return 0.0, 0.0, 0.0


GPU_SAMPLER = GpuSampler()


def read_process_rss_bytes() -> float:
    """读取当前进程 RSS 字节数；非 Linux 或读取失败时安全返回 0。"""
    try:
        with open("/proc/self/statm", "r", encoding="ascii") as handle:
            fields = handle.read().split()
        if len(fields) >= 2:
            pages = int(fields[1])
            page_size = int(os.sysconf("SC_PAGE_SIZE"))
            if pages > 0 and page_size > 0:
                return float(pages * page_size)
    except Exception:
        pass
    try:
        import resource

        raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if raw and raw > 0:
            sysname = os.uname().sysname if hasattr(os, "uname") else ""
            return float(raw) if sysname == "Darwin" else float(raw * 1024)
    except Exception:
        pass
    return 0.0


def read_process_uptime_seconds() -> float:
    return max(0.0, time.monotonic() - _PROCESS_START_MONOTONIC)


def _escape_label_value(value: object) -> str:
    return str(value).replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _format_number(value: object) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "0"
    if not math.isfinite(number) or number == 0:
        return "0"
    text = f"{number:.6f}".rstrip("0").rstrip(".")
    return text or "0"


def _format_quantile(value: float) -> str:
    text = f"{value:.6f}".rstrip("0").rstrip(".")
    return text or "0"


class _MetricWriter:
    def __init__(self, common_labels: dict[str, str] | None) -> None:
        self._common = dict(common_labels or {})
        self._lines: list[str] = []

    def header(self, name: str, help_text: str, metric_type: str) -> None:
        self._lines.append(f"# HELP {name} {help_text}")
        self._lines.append(f"# TYPE {name} {metric_type}")

    def sample(
        self,
        name: str,
        value: object,
        labels: dict[str, str] | None = None,
        *,
        numeric_text: bool = False,
    ) -> None:
        specific = dict(labels or {})
        items = list(specific.items())
        for key, val in self._common.items():
            if key not in specific:
                items.append((key, val))
        if items:
            label_text = "{" + ",".join(
                f'{key}="{_escape_label_value(val)}"' for key, val in items
            ) + "}"
        else:
            label_text = ""
        number_text = str(value) if numeric_text else _format_number(value)
        self._lines.append(f"{name}{label_text} {number_text}")

    def text(self) -> str:
        return "\n".join(self._lines) + "\n"


def render_prometheus(
    *,
    task_snapshot: dict,
    fallback_counts: dict[str, int],
    labels: dict[str, str] | None = None,
    rss_bytes: float = 0.0,
    uptime_seconds: float = 0.0,
    gpu_sample: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> str:
    """把采集快照格式化成 Prometheus 文本（version 0.0.4）。"""
    writer = _MetricWriter(labels)
    snapshot = task_snapshot or {}

    writer.header("process_resident_memory_bytes", "进程常驻内存字节数", "gauge")
    writer.sample("process_resident_memory_bytes", rss_bytes)

    writer.header("process_uptime_seconds", "进程已运行秒数", "gauge")
    writer.sample("process_uptime_seconds", uptime_seconds)

    request_samples: dict[tuple[str, str], int] = {
        (op, status): 0 for op in KNOWN_OPS for status in KNOWN_REQUEST_STATUSES
    }
    for item in snapshot.get("requests_total") or []:
        if not isinstance(item, dict):
            continue
        op = str(item.get("op") or "unknown")
        status = str(item.get("status") or "failed")
        try:
            value = int(item.get("value") or 0)
        except (TypeError, ValueError):
            value = 0
        request_samples[(op, status)] = request_samples.get((op, status), 0) + max(0, value)
    writer.header("service_requests_total", "服务请求/任务累计数（按操作与结果）", "counter")
    for (op, status), value in sorted(request_samples.items()):
        writer.sample("service_requests_total", value, {"op": op, "status": status})

    inflight: dict[str, int] = {op: 0 for op in KNOWN_OPS}
    for op, value in (snapshot.get("inflight_by_op") or {}).items():
        try:
            inflight[str(op)] = max(0, int(value))
        except (TypeError, ValueError):
            continue
    writer.header("service_inflight_requests", "当前执行中的请求/任务数（按操作）", "gauge")
    for op, value in sorted(inflight.items()):
        writer.sample("service_inflight_requests", value, {"op": op})

    waiting = max(0, int(snapshot.get("waiting") or 0))
    running = max(0, int(snapshot.get("running") or 0))
    writer.header("service_queue_depth", "当前排队等待数", "gauge")
    writer.sample("service_queue_depth", waiting, {"queue": "gpu"})

    writer.header("align_tasks_waiting", "当前等待中的对齐任务数", "gauge")
    writer.sample("align_tasks_waiting", waiting)

    writer.header("align_tasks_running", "当前运行中的对齐任务数", "gauge")
    writer.sample("align_tasks_running", running)

    terminal = snapshot.get("terminal_total") or {}
    writer.header("align_tasks_total", "已结束对齐任务累计数（按终态）", "counter")
    for status in KNOWN_TASK_STATUSES:
        try:
            value = int(terminal.get(status) or 0)
        except (TypeError, ValueError):
            value = 0
        writer.sample("align_tasks_total", max(0, value), {"status": status})

    duration = snapshot.get("duration") or {}
    writer.header(
        "align_task_duration_seconds",
        "对齐任务排队与计算耗时秒数（分位基于最近样本摘要）",
        "summary",
    )
    for phase in DURATION_PHASES:
        phase_data = duration.get(phase) or {}
        quantiles = phase_data.get("quantiles") or {}
        for q in SUMMARY_QUANTILES:
            value = quantiles.get(str(q), quantiles.get(q, 0.0))
            writer.sample(
                "align_task_duration_seconds",
                value,
                {"phase": phase, "quantile": _format_quantile(q)},
            )
        writer.sample(
            "align_task_duration_seconds_sum",
            phase_data.get("sum", 0.0),
            {"phase": phase},
        )
        try:
            count = max(0, int(phase_data.get("count") or 0))
        except (TypeError, ValueError):
            count = 0
        writer.sample(
            "align_task_duration_seconds_count",
            count,
            {"phase": phase},
            numeric_text=True,
        )

    writer.header("align_fallback_total", "对齐流程词级/分块回退累计数（按原因）", "counter")
    normalized_fallbacks: dict[str, int] = {}
    for reason, value in (fallback_counts or {}).items():
        try:
            normalized_fallbacks[str(reason)] = max(0, int(value))
        except (TypeError, ValueError):
            continue
    if not normalized_fallbacks:
        normalized_fallbacks["word_fa_exhausted"] = 0
    for reason, value in sorted(normalized_fallbacks.items()):
        writer.sample("align_fallback_total", value, {"reason": reason})

    gpu_ratio, gpu_memory, gpu_available = gpu_sample or (0.0, 0.0, 0.0)
    writer.header("align_gpu_utilization_ratio", "GPU 利用率比例（0-1；无 GPU 或缺采样依赖时为 0）", "gauge")
    writer.sample("align_gpu_utilization_ratio", gpu_ratio)
    writer.header("align_gpu_memory_used_bytes", "GPU 已用显存字节数（无 GPU 或缺采样依赖时为 0）", "gauge")
    writer.sample("align_gpu_memory_used_bytes", gpu_memory)
    writer.header("align_gpu_available", "GPU 采样是否可用（1=可用，0=缺依赖或无 GPU）", "gauge")
    writer.sample("align_gpu_available", gpu_available)

    return writer.text()


def render_degraded_metrics() -> str:
    """采集链路本身异常时的最小合法文本，保证端点仍返回 200。"""
    uptime = read_process_uptime_seconds()
    lines = [
        "# alignServer /metrics 采集异常，已降级为最小存活指标",
        "# HELP process_uptime_seconds 进程已运行秒数",
        "# TYPE process_uptime_seconds gauge",
        f"process_uptime_seconds {_format_number(uptime)}",
        "# HELP align_metrics_collection_ok 指标采集是否正常（0=降级）",
        "# TYPE align_metrics_collection_ok gauge",
        "align_metrics_collection_ok 0",
    ]
    return "\n".join(lines) + "\n"


def collect_prometheus(
    *,
    registry,
    fallback_provider: Callable[[], dict[str, int]] | None = None,
    labels: dict[str, str] | None = None,
    gpu_sampler: GpuSampler | None = None,
) -> str:
    """各采集项独立容错后生成文本；单项异常只降级该项，不影响其他指标。"""
    try:
        task_snapshot = registry.metrics_snapshot()
    except Exception:
        task_snapshot = empty_task_snapshot()
    try:
        fallback_counts = fallback_provider() if fallback_provider is not None else {}
    except Exception:
        fallback_counts = {}
    try:
        rss_bytes = read_process_rss_bytes()
    except Exception:
        rss_bytes = 0.0
    try:
        uptime_seconds = read_process_uptime_seconds()
    except Exception:
        uptime_seconds = 0.0
    try:
        gpu_sample = (gpu_sampler or GPU_SAMPLER).sample()
    except Exception:
        gpu_sample = (0.0, 0.0, 0.0)
    return render_prometheus(
        task_snapshot=task_snapshot,
        fallback_counts=fallback_counts,
        labels=labels,
        rss_bytes=rss_bytes,
        uptime_seconds=uptime_seconds,
        gpu_sample=gpu_sample,
    )
