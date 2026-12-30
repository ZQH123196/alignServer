"""应用层任务表：任务状态与结果只存在进程内存里。

本模块属应用层：不认识 HTTP，也不认识 WS。网络层与它之间唯一的契约是
「提交拿任务号、查询拿状态与结果」。

进程重启即丢，不落盘、不恢复。本项目只缓存可复用产物，
不承担「可恢复的产物生产」。

长跑服务里终态记录会无限堆积，故对 `SUCCESS` / `FAILED` 记录按 TTL 与
容量上限淘汰；`PENDING` / `RUNNING` 活跃任务永不淘汰。每次提交分配单调
递增的内部 `generation`，终态写入严格按 `generation` CAS：旧执行的迟到
写入自动忽略，不能覆盖新提交。
"""

import threading
import time
from dataclasses import dataclass, replace
from typing import Callable

PENDING = "pending"
RUNNING = "running"
SUCCESS = "success"
FAILED = "failed"

TERMINAL_STATUSES = (SUCCESS, FAILED)

TASK_NOT_FOUND_RESULT = "Task not found"
"""查询不到任务时的 result。进程重启后字典为空，任何任务号都落到这一项。"""

DEFAULT_TERMINAL_TTL_SECONDS = 3600.0
"""终态记录默认保留时长（秒）。过期后查询按未知任务回报。"""

DEFAULT_MAX_TERMINAL_RECORDS = 10000
"""终态记录默认容量上限。超过时优先淘汰最早进入终态的记录。"""

Clock = Callable[[], float]


@dataclass(frozen=True)
class TaskRecord:
    """一个任务的状态与结果。

    `error_code` 与 `error` 是两个字段，不靠字符串拼：前者是可判定的失败类型
    （对齐侧的 `fa_timestamp_error` 之类），后者是人读的原因。早先只有 `error`
    一列，类型被写在首行、原因写在次行，两端各自按行切 —— 那是靠字符串约定
    重建结构化信息，改了文案就断。

    `generation` 是内部执行身份，不进 `as_mapping()` 的对外字段。
    """

    task_id: str
    status: str
    result: str | None = None
    error: str | None = None
    error_code: str | None = None
    generation: int = 0

    def as_mapping(self) -> dict:
        """对外形状：网络层直接编进响应，不另拼字段。"""
        return {
            "task_id": self.task_id,
            "status": self.status,
            "result": self.result,
            "error": self.error,
            "error_code": self.error_code,
        }


def not_found(task_id: str) -> TaskRecord:
    """未知任务的查询结果。

    沿用历史语义：未知任务按失败回报，result 写明原因，error 留空。
    调用方据此区分「服务没接过这个任务号」与「任务执行失败」。
    """
    return TaskRecord(task_id=task_id, status=FAILED, result=TASK_NOT_FOUND_RESULT)


class TaskStore:
    """任务表。线程池里多个执行体同时读写，故所有读写都在同一把锁内完成。"""

    def __init__(
        self,
        *,
        terminal_ttl_seconds: float = DEFAULT_TERMINAL_TTL_SECONDS,
        max_terminal_records: int = DEFAULT_MAX_TERMINAL_RECORDS,
        clock: Clock | None = None,
    ) -> None:
        if terminal_ttl_seconds <= 0:
            raise ValueError("terminal_ttl_seconds must be positive")
        if max_terminal_records < 1:
            raise ValueError("max_terminal_records must be at least 1")
        self._lock = threading.Lock()
        self._records: dict[str, TaskRecord] = {}
        self._payloads: dict[str, tuple[int, object]] = {}
        """任务号 -> (generation, 载荷)。提交时写入，被执行体认领后移出。"""
        self._terminal_marks: dict[str, tuple[float, int]] = {}
        """终态任务号 -> (进入终态时刻, 单调序号)，供 TTL 与容量淘汰排序。"""
        self._terminal_ttl_seconds = float(terminal_ttl_seconds)
        self._max_terminal_records = int(max_terminal_records)
        self._clock: Clock = clock or time.monotonic
        self._generation_counter = 0
        self._terminal_sequence = 0

    def submit(self, task_id: str, payload: object) -> int:
        """同任务号重复提交重置为待执行，旧结果一并清掉并分配新 generation。"""
        with self._lock:
            self._evict_terminal_locked()
            self._generation_counter += 1
            generation = self._generation_counter
            self._records[task_id] = TaskRecord(
                task_id=task_id,
                status=PENDING,
                generation=generation,
            )
            self._payloads[task_id] = (generation, payload)
            self._terminal_marks.pop(task_id, None)
            return generation

    def payload(self, task_id: str, generation: int | None = None) -> object:
        """取任务载荷并移出任务表：载荷只服务一轮执行。

        给出 `generation` 时只接受该代载荷；不匹配返回 None，不误取新提交。
        """
        with self._lock:
            entry = self._payloads.get(task_id)
            if entry is None:
                return None
            entry_generation, payload = entry
            if generation is not None and entry_generation != generation:
                return None
            self._payloads.pop(task_id, None)
            return payload

    def claim_pending(self, task_id: str) -> tuple[int, object] | None:
        """原子认领最新待执行载荷并置为执行中，返回 `(generation, payload)`。

        载荷不存在、代次不是当前记录、或记录已不在待执行时返回 None。
        """
        with self._lock:
            entry = self._payloads.get(task_id)
            if entry is None:
                return None
            generation, payload = entry
            record = self._records.get(task_id)
            if record is None or record.generation != generation or record.status != PENDING:
                return None
            self._payloads.pop(task_id, None)
            self._records[task_id] = replace(record, status=RUNNING)
            return generation, payload

    def has_pending_payload(self, task_id: str) -> bool:
        """是否存在当前代次的待执行载荷。执行体收尾前据此决定是否接力。"""
        with self._lock:
            entry = self._payloads.get(task_id)
            record = self._records.get(task_id)
            return (
                entry is not None
                and record is not None
                and entry[0] == record.generation
                and record.status == PENDING
            )

    def mark_running(self, task_id: str, generation: int | None = None) -> TaskRecord | None:
        """进入执行中，严格按 `generation` CAS。

        任务不存在、代次不匹配或已到终态时不动记录并返回 None：迟到的执行体
        不能把新提交或终态改回执行中，也不凭空造记录。
        """
        with self._lock:
            record = self._records.get(task_id)
            if record is None:
                return None
            if generation is not None and record.generation != generation:
                return None
            if record.status in TERMINAL_STATUSES:
                return None
            if record.status == RUNNING:
                return record
            updated = replace(record, status=RUNNING)
            self._records[task_id] = updated
            return updated

    def release_running(self, task_id: str, generation: int | None = None) -> bool:
        """按 `generation` CAS 撤回本次执行中的临时状态，不写终态。

        仅当当前记录仍是同一代且处于 RUNNING 时回到 PENDING；新提交或终态
        不匹配时不动，避免覆盖更新的任务状态。
        """
        with self._lock:
            record = self._records.get(task_id)
            if record is None or record.status != RUNNING:
                return False
            if generation is not None and record.generation != generation:
                return False
            self._records[task_id] = replace(record, status=PENDING)
            return True

    def finish(self, task_id: str, result: str, generation: int | None = None) -> bool:
        """按 `generation` CAS 写成功终态；旧代次或已终态自动忽略。"""
        return self._update(
            task_id,
            generation=generation,
            status=SUCCESS,
            result=result,
        )

    def fail(
        self,
        task_id: str,
        error: str,
        error_code: str | None = None,
        generation: int | None = None,
    ) -> bool:
        """按 `generation` CAS 写失败终态；旧代次或已终态自动忽略。

        原因必须落在 error 上，只打日志等于调用方拿不到。
        `error_code` 是可判定的失败类型，调用方按它决定重试还是人工处理；
        留空表示「没有更细的分类」，不拿原因文本去猜。
        """
        return self._update(
            task_id,
            generation=generation,
            status=FAILED,
            error=error,
            error_code=error_code,
        )

    def query(self, task_id: str) -> TaskRecord:
        with self._lock:
            self._evict_terminal_locked()
            return self._records.get(task_id) or not_found(task_id)

    def query_many(self, task_ids: list[str]) -> list[TaskRecord]:
        """批量查询，按请求顺序返回，未知任务逐条标 not found。"""
        with self._lock:
            self._evict_terminal_locked()
            return [self._records.get(task_id) or not_found(task_id) for task_id in task_ids]

    def active_task_ids(self) -> set[str]:
        """待执行与执行中的任务号。产物清理据此避开可能仍在写入的文件。"""
        with self._lock:
            self._evict_terminal_locked()
            return {
                task_id
                for task_id, record in self._records.items()
                if record.status in (PENDING, RUNNING)
            }

    def failed_task_ids(self) -> set[str]:
        with self._lock:
            self._evict_terminal_locked()
            return {
                task_id for task_id, record in self._records.items() if record.status == FAILED
            }

    def task_ids(self) -> list[str]:
        with self._lock:
            self._evict_terminal_locked()
            return list(self._records)

    def clear(self) -> None:
        with self._lock:
            self._records.clear()
            self._payloads.clear()
            self._terminal_marks.clear()

    def _update(
        self,
        task_id: str,
        *,
        generation: int | None,
        status: str,
        **changes,
    ) -> bool:
        with self._lock:
            record = self._records.get(task_id)
            if record is None:
                return False
            if generation is not None and record.generation != generation:
                return False
            if record.status in TERMINAL_STATUSES:
                return False
            updated = replace(record, status=status, **changes)
            self._records[task_id] = updated
            self._payloads.pop(task_id, None)
            self._terminal_sequence += 1
            self._terminal_marks[task_id] = (self._clock(), self._terminal_sequence)
            self._evict_terminal_locked()
            return True

    def _evict_terminal_locked(self) -> None:
        """淘汰过期与超出容量的终态记录；活跃任务永不进入候选。"""
        now = self._clock()
        ttl_cutoff = now - self._terminal_ttl_seconds
        expired = [
            task_id
            for task_id, (terminal_at, _sequence) in self._terminal_marks.items()
            if terminal_at <= ttl_cutoff
        ]
        for task_id in expired:
            self._drop_locked(task_id)

        terminals = list(self._terminal_marks.items())
        overflow = len(terminals) - self._max_terminal_records
        if overflow <= 0:
            return
        terminals.sort(key=lambda item: item[1])
        for task_id, _mark in terminals[:overflow]:
            self._drop_locked(task_id)

    def _drop_locked(self, task_id: str) -> None:
        self._records.pop(task_id, None)
        self._terminal_marks.pop(task_id, None)
        self._payloads.pop(task_id, None)
