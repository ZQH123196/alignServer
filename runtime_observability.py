"""运行期观测：启动进度、结构化日志与任务进度台账。

本模块只依赖标准库与 ``async_logging``，不加载 torch / fastapi / 模型。
``pipeline.py``、``cloud_hotword.py`` 与装配层都只单向依赖这里，
不再通过 ``sys.modules`` 兼容补丁反向读取入口脚本。
"""

from __future__ import annotations

import sys
import threading
import time as _time
from typing import Callable

import async_logging
import observability_metrics

_BOOT_AT = _time.monotonic()
_BOOT_TOTAL = 7
_boot_step = 0


def start_boot_clock() -> None:
    """重置启动阶段计时与计数。仅在进程启动入口调用。"""
    global _BOOT_AT, _boot_step
    _BOOT_AT = _time.monotonic()
    _boot_step = 0


def boot(msg: str) -> None:
    """启动期阶段进度。定义在结构化日志与业务模块之前，专门填补导入期的静默窗口。

    带 [k/N] 计数：停在 [k/6] 且不再前进，即卡在标出的那个阶段；6 步跑完后由
    uvicorn 的 `Uvicorn running on ...` 行确认端口已监听、可接收请求。
    install_async_logging() 之前的这几步只能走 stdout，因为日志文件路径还没校验过。
    """
    global _boot_step
    _boot_step += 1
    print(f"[+{_time.monotonic() - _BOOT_AT:5.1f}s] [{_boot_step}/{_BOOT_TOTAL}] {msg}", flush=True)


_STATUS_WAITING = "waiting"
_STATUS_RUNNING = "running"
_STATUS_DONE = "done"
_STATUS_FAILED = "failed"

# 单次日志调用保留的任务明细上限。超过的部分只进计数不进明细，避免一次批量提交
# 把几十行拼进同一行日志里。
_QUEUE_DETAIL_LIMIT = 12


def _ts() -> str:
    """毫秒精度本地时间戳，形如 `2026-07-22 14:23:45.123`。"""
    t = _time.time()
    lt = _time.localtime(t)
    return _time.strftime("%Y-%m-%d %H:%M:%S", lt) + f".{int((t - int(t)) * 1000):03d}"


def _fmt_dur(secs) -> str:
    if secs is None:
        return "-"
    if secs < 0.01:
        return "0s"
    if secs < 60:
        return f"{secs:.1f}s"
    m, s = divmod(secs, 60)
    if m < 60:
        return f"{int(m)}m{s:.0f}s"
    h, m = divmod(int(m), 60)
    return f"{h}h{int(m):02d}m"


def _short(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def failure_elapsed_at(now: float, enqueued_at: float, started_at: float | None = None) -> str:
    """失败落点统一的耗时前缀，用给定时刻计算，便于纯函数复用。"""
    if started_at is None:
        return f"请求总计 {_fmt_dur(now - enqueued_at)}"
    return (
        f"排队 {_fmt_dur(started_at - enqueued_at)}"
        f" | 计算 {_fmt_dur(now - started_at)}"
        f" | 总计 {_fmt_dur(now - enqueued_at)}"
    )


def _failure_elapsed(enqueued_at: float, started_at: float | None = None) -> str:
    """失败落点统一的耗时前缀。答出「等了多久、跑了多久、总共多久」。

    排队阶段就失败的请求没有 started_at，此时只报总计。
    """
    return failure_elapsed_at(_time.time(), enqueued_at, started_at)


class TaskProgressRegistry:
    """进程内任务进度台账。

    队列视图需要的运行状态（是否冻结、并行上限）由构造时或 ``bind_runtime_state``
    注入的只读 provider 提供，不再通过 ``globals()`` 反射查找全局变量。
    """

    def __init__(
        self,
        *,
        is_frozen_provider: Callable[[], bool] | None = None,
        capacity_provider: Callable[[], int] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._tasks: dict[str, dict] = {}
        self._metrics = observability_metrics.TaskMetricsTracker()
        self._is_frozen_provider = is_frozen_provider or (lambda: False)
        self._capacity_provider = capacity_provider or (lambda: 0)

    def bind_runtime_state(
        self,
        *,
        is_frozen: Callable[[], bool] | None = None,
        capacity: Callable[[], int] | None = None,
    ) -> None:
        if is_frozen is not None:
            self._is_frozen_provider = is_frozen
        if capacity is not None:
            self._capacity_provider = capacity

    def register(self, req_id: str, file_name: str, mode: str) -> float:
        """入队登记，返回入队时刻。

        入队时刻是「排队时长」的唯一基准。前面的请求数由 snapshot() 在
        同一次调用里给出，两处不必各算一遍。
        """
        with self._lock:
            now = _time.time()
            self._tasks[req_id] = {
                "file": file_name or "(未命名)",
                "mode": mode,
                "status": _STATUS_WAITING,
                "enqueue_at": now,
                "start_at": None,
            }
            return now

    def _set_status(self, req_id: str, new_status: str) -> float | None:
        """改状态，返回本次状态切换的时刻（没有该任务时返回 None）。"""
        with self._lock:
            info = self._tasks.get(req_id)
            if not info:
                return None
            now = _time.time()
            info["status"] = new_status
            if new_status == _STATUS_RUNNING and info["start_at"] is None:
                info["start_at"] = now
            return now

    def mark_running(self, req_id: str) -> float | None:
        return self._set_status(req_id, _STATUS_RUNNING)

    def mark_done(self, req_id: str) -> float | None:
        return self._set_status(req_id, _STATUS_DONE)

    def mark_failed(self, req_id: str) -> float | None:
        return self._set_status(req_id, _STATUS_FAILED)

    def reset_for_retry(self, req_id: str) -> None:
        """OOM 等场景下，把任务状态拉回 WAITING 用于下一轮重试，保留原 req_id 与文件信息。"""
        with self._lock:
            info = self._tasks.get(req_id)
            if not info:
                return
            info["status"] = _STATUS_WAITING
            info["enqueue_at"] = _time.time()
            info["start_at"] = None

    def unregister(self, req_id: str) -> None:
        with self._lock:
            info = self._tasks.pop(req_id, None)
        if info is None:
            return
        status = info.get("status")
        if status not in (_STATUS_DONE, _STATUS_FAILED):
            return
        now = _time.time()
        enqueued_at = info.get("enqueue_at") or now
        started_at = info.get("start_at")
        if started_at is None:
            queue_seconds = max(0.0, now - enqueued_at)
            compute_seconds = None
        else:
            queue_seconds = max(0.0, started_at - enqueued_at)
            compute_seconds = max(0.0, now - started_at)
        self._metrics.record_terminal(
            op=observability_metrics.mode_to_op(info.get("mode") or ""),
            status=status,
            queue_seconds=queue_seconds,
            compute_seconds=compute_seconds,
        )

    def metrics_snapshot(self) -> dict:
        """只读指标快照：当前等待/运行计数与累计终态、耗时、请求计数。"""
        with self._lock:
            items = [dict(info) for info in self._tasks.values()]
        waiting = 0
        running = 0
        inflight_by_op: dict[str, int] = {}
        for info in items:
            status = info.get("status")
            if status not in (_STATUS_WAITING, _STATUS_RUNNING):
                continue
            op = observability_metrics.mode_to_op(info.get("mode") or "")
            if status == _STATUS_WAITING:
                waiting += 1
            else:
                running += 1
                inflight_by_op[op] = inflight_by_op.get(op, 0) + 1
        snapshot = self._metrics.snapshot()
        snapshot["waiting"] = waiting
        snapshot["running"] = running
        snapshot["inflight_by_op"] = inflight_by_op
        return snapshot

    def count_earlier_requests(self, req_id: str) -> int:
        """比本请求更早入队、且仍在运行或等待的请求数。

        口径与「排队」时长一致：都从 enqueue_at 起算。OOM 重试会把 enqueue_at 刷新，
        重试中的请求按重新排队计，与它在调度里的实际位置一致。
        """
        with self._lock:
            info = self._tasks.get(req_id)
            if not info:
                return 0
            mine = info["enqueue_at"]
            return sum(
                1
                for other in self._tasks.values()
                if other["enqueue_at"] < mine
                and other["status"] in (_STATUS_RUNNING, _STATUS_WAITING)
            )

    def note_audio_file(self, req_id: str, file_name: str) -> None:
        """计算区里发现真实音频文件名时回填到注册表。

        请求入口拿到的 `UploadFile.filename` 是调用方传的名字，可能为空或与实际落盘不符；
        流水线打开音频后知道真名，回填一次让后续的队列视图显示真名。
        """
        with self._lock:
            info = self._tasks.get(req_id)
            if info is not None and file_name:
                info["file"] = file_name

    def snapshot(self) -> str:
        """当前任务视图，一行。

        形如 `任务 5 | 运行2/8 等待3 | 运行: a A 1.2s ; b B 0.4s | 等待: c C 3.0s`。
        只列当前在跑与在等的请求；已完成、失败的请求由各自的完成/失败日志给出，
        不留在快照里冒充积压。
        """
        with self._lock:
            items = [(_req_id, dict(info)) for _req_id, info in self._tasks.items()]

        now = _time.time()
        running = [item for item in items if item[1]["status"] == _STATUS_RUNNING]
        waiting = [item for item in items if item[1]["status"] == _STATUS_WAITING]
        # done/failed 的请求还挂在注册表里等出队，但它们已封口，不参与「还要等多久」
        # 的判断。列出来只会让「收尾 N」被误读成「N 个卡住了」。
        # Frozen World 期间所有等待都是显存清理期间的挂起，不是算力排队，必须标出来。
        frozen = self._is_frozen_provider()
        capacity_value = self._capacity_provider()

        if not items:
            return "任务 0"

        def render(entries: list, is_running: bool) -> list[str]:
            entries.sort(key=lambda item: (item[1]["start_at"] or item[1]["enqueue_at"])
                         if is_running else item[1]["enqueue_at"])
            lines = []
            for req_id, info in entries[:_QUEUE_DETAIL_LIMIT]:
                since = (info["start_at"] or info["enqueue_at"]) if is_running else info["enqueue_at"]
                lines.append(
                    f"{req_id} {_short(info['mode'], 24)} {_fmt_dur(now - since)} {_short(info['file'], 28)}"
                )
            if len(entries) > _QUEUE_DETAIL_LIMIT:
                lines.append(f"…其余 {len(entries) - _QUEUE_DETAIL_LIMIT} 个")
            return lines

        capacity = f"/{capacity_value}" if capacity_value else ""
        summary = f"运行{len(running)}{capacity} 等待{len(waiting)}"
        if frozen:
            summary += " 冻结中"

        blocks = [summary]
        if running:
            blocks.append("| 运行: " + " ; ".join(render(running, True)))
        if waiting:
            blocks.append("| 等待: " + " ; ".join(render(waiting, False)))
        return "任务 " + str(len(items)) + " | " + " ".join(blocks)

    def log_if_still_waiting(self, req_id: str, file_name: str | None) -> None:
        """出队前兜底：状态还是 WAITING 说明请求在进入计算区之前就结束了。

        正常路径到这里状态已经是 done / failed / 校验阶段已置 failed，函数什么也不做。
        """
        with self._lock:
            info = self._tasks.get(req_id)
            still_waiting = info is not None and info["status"] == _STATUS_WAITING
            enqueued_at = info["enqueue_at"] if info else None
        if not still_waiting:
            return
        self.mark_failed(req_id)
        log_error(
            f"❌ 请求在进入计算区之前结束 | {file_name or '(未命名)'} | "
            f"{_failure_elapsed(enqueued_at)}",
            req_id=req_id,
        )

    def reset(self) -> None:
        """清空台账与指标累计；供测试隔离使用。"""
        with self._lock:
            self._tasks.clear()
        self._metrics.reset()


TASK_REGISTRY = TaskProgressRegistry()
"""进程内默认台账。业务模块通过下方模块级函数读写同一实例。"""


def register(req_id: str, file_name: str, mode: str) -> float:
    return TASK_REGISTRY.register(req_id, file_name, mode)


def mark_running(req_id: str) -> float | None:
    return TASK_REGISTRY.mark_running(req_id)


def mark_done(req_id: str) -> float | None:
    return TASK_REGISTRY.mark_done(req_id)


def mark_failed(req_id: str) -> float | None:
    return TASK_REGISTRY.mark_failed(req_id)


def reset_for_retry(req_id: str) -> None:
    return TASK_REGISTRY.reset_for_retry(req_id)


def unregister(req_id: str) -> None:
    return TASK_REGISTRY.unregister(req_id)


def note_audio_file(req_id: str, file_name: str) -> None:
    return TASK_REGISTRY.note_audio_file(req_id, file_name)


def task_queue_snapshot() -> str:
    return TASK_REGISTRY.snapshot()


# 队列满时可以丢的只有这些级别。WARN 及以上一律不得无声消失。
_DROPPABLE_LEVELS = frozenset({"INFO", "DEBUG"})


def _emit_or_report(text: str, level: str) -> None:
    """入队；队列满且级别不可丢时同步写 stderr，绕开已经堵住的管道。"""
    if async_logging.emit(text):
        return
    if level in _DROPPABLE_LEVELS:
        return
    sys.stderr.write(text)
    sys.stderr.flush()


def log(*args, req_id: str = "", level: str = "INFO", sep: str = " ", end: str = "\n") -> None:
    """结构化日志。调用线程只拼字符串，落盘交给 async_logging 的后台线程。"""
    text = async_logging.truncate_if_needed(
        f"{_ts()} [{level:<5}] {f'[{req_id}]' if req_id else ''} {sep.join(str(a) for a in args)}{end}"
    )
    _emit_or_report(text, level)


def log_block(lines: list, req_id: str = "", level: str = "INFO") -> None:
    """多行原子输出：首行作头部（带 ts/level/req_id），其余缩进为 body。

    整块拼成一个字符串一次入队，并发时不与其他任务的行交错。
    截断按行做，不按整块：堆栈块里的正文在尾部，按整块截断会把最该看的部分砍掉。
    """
    if not lines:
        return
    head = f"{_ts()} [{level:<5}] {f'[{req_id}]' if req_id else ''} {lines[0]}"
    body = "".join(
        "\n  " + async_logging.truncate_if_needed(line + "\n").rstrip("\n")
        for line in lines[1:]
    )
    _emit_or_report(async_logging.truncate_if_needed(head + "\n").rstrip("\n") + body + "\n", level)


def log_info(*args, req_id: str = "", **kw) -> None:
    log(*args, req_id=req_id, level="INFO", **kw)


def log_warn(*args, req_id: str = "", **kw) -> None:
    log(*args, req_id=req_id, level="WARN", **kw)


def log_error(*args, req_id: str = "", **kw) -> None:
    log(*args, req_id=req_id, level="ERROR", **kw)


def log_fatal(*args, **kw) -> None:
    log(*args, level="FATAL", **kw)


def install_async_logging(log_path: str) -> None:
    """接管日志输出。WARN 及以上立即 flush，INFO 攒批，见 async_logging.py。"""
    async_logging.install(log_path)
