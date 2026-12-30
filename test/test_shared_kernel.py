"""共享内核行为：终态淘汰、generation CAS 与执行器接力。

怕的是：长跑服务终态记录无限堆积；旧执行体迟到写入覆盖新提交；
前轮失败时把已排队的新载荷一起吞掉。
"""

import asyncio

import executor
import task_store


def _record(task_id, status, result=None, error=None, error_code=None):
    return {
        "task_id": task_id,
        "status": status,
        "result": result,
        "error": error,
        "error_code": error_code,
    }


def test_terminal_records_evict_after_ttl_but_active_tasks_stay():
    now = [100.0]
    store = task_store.TaskStore(terminal_ttl_seconds=10.0, clock=lambda: now[0])
    store.submit("old-success", "payload")
    store.finish("old-success", result="done")
    store.submit("old-failed", "payload")
    store.fail("old-failed", "boom")
    store.submit("active-pending", "payload")
    store.submit("active-running", "payload")
    store.mark_running("active-running")

    now[0] += 11.0

    assert store.query("old-success").result == task_store.TASK_NOT_FOUND_RESULT
    assert store.query("old-failed").result == task_store.TASK_NOT_FOUND_RESULT
    assert store.query("active-pending").status == task_store.PENDING
    assert store.query("active-running").status == task_store.RUNNING
    assert store.active_task_ids() == {"active-pending", "active-running"}


def test_terminal_capacity_evicts_oldest_terminal_records_only():
    now = [0.0]
    store = task_store.TaskStore(
        terminal_ttl_seconds=1000.0,
        max_terminal_records=2,
        clock=lambda: now[0],
    )
    for index in range(4):
        store.submit(f"done-{index}", "payload")
        store.finish(f"done-{index}", result=f"r{index}")
        now[0] += 1.0
    store.submit("still-pending", "payload")
    store.submit("still-running", "payload")
    store.mark_running("still-running")

    assert store.query("done-0").result == task_store.TASK_NOT_FOUND_RESULT
    assert store.query("done-1").result == task_store.TASK_NOT_FOUND_RESULT
    assert store.query("done-2").result == "r2"
    assert store.query("done-3").result == "r3"
    assert store.query("still-pending").status == task_store.PENDING
    assert store.query("still-running").status == task_store.RUNNING


def test_stale_generation_writes_are_ignored_by_cas():
    store = task_store.TaskStore()
    first_generation = store.submit("t1", "old")
    second_generation = store.submit("t1", "new")

    assert second_generation > first_generation
    assert store.mark_running("t1", generation=first_generation) is None
    assert store.finish("t1", result="old-result", generation=first_generation) is False
    assert store.fail("t1", "old-error", generation=first_generation) is False
    assert store.query("t1").as_mapping() == _record("t1", "pending")

    assert store.mark_running("t1", generation=second_generation) is not None
    assert store.finish("t1", result="new-result", generation=second_generation) is True
    assert store.fail("t1", "late-error", generation=first_generation) is False
    assert store.query("t1").as_mapping() == _record("t1", "success", "new-result")


def test_failed_previous_generation_relays_to_newer_queued_payload():
    store = task_store.TaskStore()
    started = asyncio.Event()
    release = asyncio.Event()
    seen = []
    statuses = []

    async def run(task_id, payload):
        seen.append(payload)
        statuses.append(store.query(task_id).status)
        if payload == b"first":
            started.set()
            await release.wait()
            raise RuntimeError("first attempt failed")
        return "ok:" + payload.decode()

    runner = executor.Executor(store, run)

    async def scenario():
        await runner.submit("t1", b"first")
        await started.wait()
        await runner.submit("t1", b"second")
        assert store.query("t1").status == task_store.PENDING
        release.set()
        await asyncio.wait_for(runner.drain(), timeout=3)
        return store.query("t1")

    record = asyncio.run(scenario())

    assert seen == [b"first", b"second"]
    assert statuses == [task_store.RUNNING, task_store.RUNNING]
    assert record.status == task_store.SUCCESS
    assert record.result == "ok:second"
    assert record.error is None


def test_newer_submission_supersedes_older_result_without_overwriting_it():
    store = task_store.TaskStore()
    started = asyncio.Event()
    release = asyncio.Event()
    seen = []

    async def run(task_id, payload):
        seen.append(payload)
        if payload == b"first":
            started.set()
            await release.wait()
        return "ok:" + payload.decode()

    runner = executor.Executor(store, run)

    async def scenario():
        await runner.submit("t1", b"first")
        await started.wait()
        await runner.submit("t1", b"second")
        release.set()
        await asyncio.wait_for(runner.drain(), timeout=3)
        return store.query("t1")

    record = asyncio.run(scenario())

    assert seen == [b"first", b"second"]
    assert record.status == task_store.SUCCESS
    assert record.result == "ok:second"


def test_old_runner_completion_callback_does_not_clear_new_runner_marker():
    """旧执行体收尾回调与新 submit 交错：不得出现幽灵 runner 或双 _run 并发。

    安排 v2 提交落在 v1 任务已结束、但 v1 done callback 尚未执行的窗口内，
    再等一个调度轮回后提交 v3。旧实现会因无条件清理活跃标记而派发幽灵 runner，
    导致 v2 与 v3 的 _run 并发；修复后按 runner 身份清理，始终只有单执行体。
    """
    store = task_store.TaskStore()
    release_v1 = asyncio.Event()
    gate_v2 = asyncio.Event()
    v1_started = asyncio.Event()
    v2_started = asyncio.Event()
    seen = []
    active = 0
    max_active = 0

    async def run(task_id, payload):
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        seen.append(payload)
        try:
            if payload == b"v1":
                v1_started.set()
                await release_v1.wait()
            elif payload == b"v2":
                v2_started.set()
                await gate_v2.wait()
            return "ok:" + payload.decode()
        finally:
            active -= 1

    runner = executor.Executor(store, run)

    async def scenario():
        await runner.submit("t1", b"v1")
        await v1_started.wait()

        async def submit_v2_in_gap():
            await release_v1.wait()
            await runner.submit("t1", b"v2")

        submit_task = asyncio.create_task(submit_v2_in_gap())
        await asyncio.sleep(0)
        release_v1.set()
        await asyncio.wait_for(v2_started.wait(), timeout=3)
        await asyncio.sleep(0)
        await runner.submit("t1", b"v3")
        gate_v2.set()
        await asyncio.wait_for(runner.drain(), timeout=3)
        await submit_task
        return store.query("t1")

    record = asyncio.run(scenario())

    assert max_active == 1
    assert seen == [b"v1", b"v2", b"v3"]
    assert record.status == task_store.SUCCESS
    assert record.result == "ok:v3"


def test_declining_runner_releases_running_without_writing_terminal():
    store = task_store.TaskStore()

    async def decline(task_id, payload):
        return None

    runner = executor.Executor(store, decline)

    async def scenario():
        await runner.submit("t1", "payload")
        await runner.drain()
        return store.query("t1")

    record = asyncio.run(scenario())

    assert record.status == task_store.PENDING
    assert record.result is None
