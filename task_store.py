"""应用层任务表：任务状态与结果只存在进程内存里。

本模块属应用层：不认识 HTTP，也不认识 WS。网络层与它之间唯一的契约是
「提交拿任务号、查询拿状态与结果」。

进程重启即丢，不落盘、不恢复。本项目只缓存可复用产物，
不承担「可恢复的产物生产」。
"""

import threading
from dataclasses import dataclass, replace

PENDING = "pending"
RUNNING = "running"
SUCCESS = "success"
FAILED = "failed"

TASK_NOT_FOUND_RESULT = "Task not found"
"""查询不到任务时的 result。进程重启后字典为空，任何任务号都落到这一项。"""


@dataclass(frozen=True)
class TaskRecord:
    """一个任务的状态与结果。

    `error_code` 与 `error` 是两个字段，不靠字符串拼：前者是可判定的失败类型
    （对齐侧的 `fa_timestamp_error` 之类），后者是人读的原因。早先只有 `error`
    一列，类型被写在首行、原因写在次行，两端各自按行切 —— 那是靠字符串约定
    重建结构化信息，改了文案就断。
    """

    task_id: str
    status: str
    result: str | None = None
    error: str | None = None
    error_code: str | None = None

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

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._records: dict[str, TaskRecord] = {}
        self._payloads: dict[str, object] = {}
        """任务号 -> 载荷。提交时写入，执行体按任务号取用；任务结束即删。"""

    def submit(self, task_id: str, payload: object) -> None:
        """同任务号重复提交重置为待执行，旧结果一并清掉。"""
        with self._lock:
            self._records[task_id] = TaskRecord(task_id=task_id, status=PENDING)
            self._payloads[task_id] = payload

    def payload(self, task_id: str) -> object:
        """取任务载荷并移出任务表：载荷只服务一轮执行。"""
        with self._lock:
            return self._payloads.pop(task_id, None)

    def mark_running(self, task_id: str) -> TaskRecord | None:
        """进入执行中，返回进入前的记录供未取得所有权时回退。

        任务不存在或已到终态时不动记录并返回 None：迟到的执行体不能把终态
        重新拉回执行中，也不凭空造记录。
        """
        with self._lock:
            record = self._records.get(task_id)
            if record is None or record.status in (SUCCESS, FAILED):
                return None
            if record.status == RUNNING:
                return record
            previous = record
            self._records[task_id] = replace(record, status=RUNNING)
            return previous

    def rollback_running(self, task_id: str, previous: TaskRecord | None) -> None:
        """撤回 `mark_running` 的临时状态，仅当记录仍是本次写出的 RUNNING。

        并发期间先到者可能已写入真实终态：不匹配就不动，避免覆盖终态。
        """
        if previous is None:
            return
        expected = replace(previous, status=RUNNING)
        with self._lock:
            if self._records.get(task_id) == expected:
                self._records[task_id] = previous

    def finish(self, task_id: str, result: str) -> None:
        """写成功终态。"""
        self._update(task_id, status=SUCCESS, result=result)

    def fail(self, task_id: str, error: str, error_code: str | None = None) -> None:
        """写失败终态。原因必须落在 error 上，只打日志等于调用方拿不到。

        `error_code` 是可判定的失败类型，调用方按它决定重试还是人工处理；
        留空表示「没有更细的分类」，不拿原因文本去猜。
        """
        self._update(task_id, status=FAILED, error=error, error_code=error_code)

    def query(self, task_id: str) -> TaskRecord:
        with self._lock:
            return self._records.get(task_id) or not_found(task_id)

    def query_many(self, task_ids: list[str]) -> list[TaskRecord]:
        """批量查询，按请求顺序返回，未知任务逐条标 not found。"""
        with self._lock:
            return [self._records.get(task_id) or not_found(task_id) for task_id in task_ids]

    def active_task_ids(self) -> set[str]:
        """待执行与执行中的任务号。产物清理据此避开可能仍在写入的文件。"""
        with self._lock:
            return {task_id for task_id, record in self._records.items() if record.status in (PENDING, RUNNING)}

    def failed_task_ids(self) -> set[str]:
        with self._lock:
            return {task_id for task_id, record in self._records.items() if record.status == FAILED}

    def task_ids(self) -> list[str]:
        with self._lock:
            return list(self._records)

    def clear(self) -> None:
        with self._lock:
            self._records.clear()
            self._payloads.clear()

    def _update(self, task_id: str, **changes) -> None:
        with self._lock:
            record = self._records.get(task_id)
            if record is None:
                return
            self._records[task_id] = replace(record, **changes)
