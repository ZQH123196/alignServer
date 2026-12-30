"""应用层执行器：把一次提交转成后台执行。

本模块属应用层：不认识 HTTP，也不认识 WS。两个服务的差异只在构造时注入的
任务体 `run(task_id, payload)` 一处。

提供三种操作：
- 提交 `submit`：写入待执行并派发，立刻返回记录。
- 查询 `query` / `query_many`：按任务号取状态与结果。
- 等待 `wait`：给暂时仍走同步形态的入口用，等某任务到达终态再返回。
  新入口不得依赖它。

同一 task_id 同时只跑一个执行体：运行期间再次提交只更新任务表里的最新载荷
与 generation，由当前执行体在一轮结束后接力读取并执行最新载荷。失败轮次若
已有更新 generation 排队，同样继续接力，不吞掉新提交；旧 generation 的迟到
终态写入由 `TaskStore` 的 CAS 自动忽略。
"""

import asyncio
import traceback
from typing import Awaitable, Callable

import task_store
from task_store import TaskRecord, TaskStore

TERMINAL_STATUSES = (task_store.SUCCESS, task_store.FAILED)

TaskRunner = Callable[[str, object], Awaitable[str | None]]
"""任务体：给定任务号与载荷，执行到结束并返回结果。

返回字符串即本轮结果，执行器按本轮 generation 写入 success 终态；返回 None
表示本轮未产出结果（例如未取得任务所有权），执行器撤回本轮 running 标记，
不写终态。抛异常即失败，执行器按本轮 generation 写 failed，再交给
`on_failure` 记录日志；若此时已有更新 generation 的排队载荷，则继续接力执行
最新载荷。
"""


class Executor:
    """任务表之上的提交与查询。"""

    def __init__(
        self,
        store: TaskStore,
        run: TaskRunner,
        on_failure: Callable[[str, BaseException], None] | None = None,
    ) -> None:
        self._store = store
        self._run = run
        self._on_failure = on_failure or (lambda task_id, error: None)
        self._background: set[asyncio.Task] = set()
        """执行中的后台任务。持有引用，防止被垃圾回收提前取消。"""
        self._active_runners: dict[str, asyncio.Task] = {}
        """task_id → 当前活跃执行体。同任务号新提交只排队不另起执行体。

        按执行体身份记账，旧执行体的收尾回调不能清掉新执行体的标记。
        """

    async def submit(self, task_id: str, payload: object) -> TaskRecord:
        """写入待执行并派发，立刻返回。同任务号重复提交即重置并重新派发。"""
        self._store.submit(task_id, payload)
        self._ensure_runner(task_id)
        return self._store.query(task_id)

    def query(self, task_id: str) -> TaskRecord:
        return self._store.query(task_id)

    def query_many(self, task_ids: list[str]) -> list[TaskRecord]:
        return self._store.query_many(task_ids)

    async def wait(self, task_id: str, poll_interval_seconds: float = 0.05) -> TaskRecord:
        """等到任务到达终态再返回。"""
        record = self._store.query(task_id)
        while record.status not in TERMINAL_STATUSES:
            await asyncio.sleep(poll_interval_seconds)
            record = self._store.query(task_id)
        return record

    async def drain(self) -> None:
        """等已派发的后台任务全部收尾。供测试与关停使用。"""
        while self._background:
            await asyncio.gather(*list(self._background), return_exceptions=True)

    def _ensure_runner(self, task_id: str) -> None:
        if task_id in self._active_runners:
            return
        self._dispatch(task_id)

    def _dispatch(self, task_id: str) -> None:
        background = asyncio.ensure_future(self._execute(task_id))
        self._active_runners[task_id] = background
        self._background.add(background)
        background.add_done_callback(lambda task: self._on_runner_done(task_id, task))

    def _on_runner_done(self, task_id: str, task: asyncio.Task) -> None:
        self._background.discard(task)
        if self._active_runners.get(task_id) is not task:
            return
        del self._active_runners[task_id]
        if not task.cancelled() and self._store.has_pending_payload(task_id):
            self._ensure_runner(task_id)

    async def _execute(self, task_id: str) -> None:
        while True:
            claimed = self._store.claim_pending(task_id)
            if claimed is None:
                return
            generation, payload = claimed
            try:
                result = await self._run(task_id, payload)
            except BaseException as error:
                applied = self._store.fail(
                    task_id,
                    failure_message_of(error),
                    failure_code_of(error),
                    generation=generation,
                )
                if applied:
                    self._on_failure(task_id, error)
                if isinstance(error, asyncio.CancelledError):
                    raise
                continue
            if result is None:
                self._store.release_running(task_id, generation)
                continue
            self._store.finish(task_id, result, generation=generation)


def failure_code_of(error: BaseException) -> str:
    """失败类型：可判定的那一半，单独成字段。

    `error_code` 属性优先（服务自己声明的领域类型，如 `fa_timestamp_error`），
    否则退回异常类名。**不写进人读原因里** —— 早先把它拼在 error 首行，
    调用方再按行切回来，等于用字符串约定重建结构化信息。
    """
    declared = getattr(error, "error_code", None)
    if isinstance(declared, str) and declared:
        return declared
    return type(error).__name__


def failure_message_of(error: BaseException) -> str:
    """失败原因：人读的那一半。没有消息时退回类型名，不让 error 变成空串。"""
    message = str(error)
    return message if message else type(error).__name__


def describe_error(error: BaseException) -> str:
    """把异常与堆栈拼成多行文本，供日志使用。"""
    lines = traceback.format_exception(type(error), error, error.__traceback__)
    return "".join(lines).rstrip()
