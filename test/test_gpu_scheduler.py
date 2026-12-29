"""GpuExecutionGuard 与异常映射纯函数（无 GPU 可用假模型与假时钟单测）。"""

import asyncio

import pytest

import gpu_scheduler
import runtime_observability
from align_errors import AlignmentThresholdError, AudioDefectError
from fa_timestamp_validation import FaTimestampError
from request_codec import InvalidRequest


def test_oom_retry_backoff_sequence_is_exponential_and_capped():
    assert gpu_scheduler.oom_retry_backoff_seconds(0, jitter_ratio=0.0) == 2.0
    assert gpu_scheduler.oom_retry_backoff_seconds(1, jitter_ratio=0.0) == 4.0
    assert gpu_scheduler.oom_retry_backoff_seconds(2, jitter_ratio=0.0) == 8.0
    assert gpu_scheduler.oom_retry_backoff_seconds(10, jitter_ratio=0.0) == 30.0


def test_map_pipeline_error_maps_domain_errors_to_invalid_request():
    threshold = gpu_scheduler.map_pipeline_error(AlignmentThresholdError("失败"), "ch.wav")
    assert (threshold.error_type, threshold.status_code) == ("alignment_threshold_error", 400)
    assert "章节文件：ch.wav" in str(threshold)

    timestamp = gpu_scheduler.map_pipeline_error(FaTimestampError("时间戳"), "ch.wav")
    assert (timestamp.error_type, timestamp.status_code) == ("fa_timestamp_error", 400)

    defect = gpu_scheduler.map_pipeline_error(AudioDefectError("音频缺陷", reason="coverage-gap"), "ch.wav")
    assert (defect.error_type, defect.reason) == ("audio_defect", "coverage-gap")

    value = gpu_scheduler.map_pipeline_error(ValueError("参数错"), "ch.wav")
    assert value.error_type == "invalid_request_error"

    runtime = gpu_scheduler.map_pipeline_error(RuntimeError("崩了"), "ch.wav")
    assert (runtime.error_type, runtime.status_code) == ("server_error", 500)


def test_guard_public_observation_properties_and_frozen_world_lifecycle():
    async def scenario():
        registry = runtime_observability.TaskProgressRegistry()
        registry.register("req-1", "a.wav", "ASR")
        guard = gpu_scheduler.GpuExecutionGuard(registry=registry)
        guard.initialize_capacity(2)
        assert guard.capacity == 2
        assert guard.available_slots == 2
        assert guard.active_requests == 0
        assert guard.is_frozen is False

        await guard.trigger_frozen_world()
        assert guard.is_frozen is False

        entered = asyncio.Event()
        release = asyncio.Event()

        async def work():
            entered.set()
            await release.wait()
            return "ok"

        task = asyncio.create_task(
            guard.execute(
                "req-1",
                work,
                lambda *args, **kwargs: None,
                enqueued_at=0.0,
                file_name="a.wav",
                mode="ASR",
            )
        )
        await entered.wait()
        assert guard.active_requests == 1
        assert guard.available_slots == 1
        release.set()
        assert await task == "ok"
        assert guard.active_requests == 0
        assert guard.available_slots == 2

    asyncio.run(scenario())


def test_guard_oom_retry_freezes_world_clears_cache_and_respects_injected_sleep():
    async def scenario():
        registry = runtime_observability.TaskProgressRegistry()
        registry.register("req-oom", "a.wav", "ASR")
        sleeps = []
        cleared = []
        guard = gpu_scheduler.GpuExecutionGuard(
            registry=registry,
            sleep_fn=lambda seconds: sleeps.append(seconds),
            empty_cache_fn=lambda: cleared.append(True),
        )
        guard.initialize_capacity(1)
        attempts = {"count": 0}

        async def flaky():
            attempts["count"] += 1
            if attempts["count"] < 3:
                raise RuntimeError("CUDA out of memory")
            return {"text": "ok"}

        result = await guard.execute(
            "req-oom",
            flaky,
            lambda *args, **kwargs: None,
            enqueued_at=0.0,
            file_name="a.wav",
            mode="ASR",
        )
        await asyncio.sleep(0)
        assert result == {"text": "ok"}
        assert attempts["count"] == 3
        assert sleeps == [pytest.approx(2.0, abs=0.5), pytest.approx(4.0, abs=1.0)]
        assert cleared, "OOM 重试后应触发显存清理"

    asyncio.run(scenario())


def test_guard_maps_value_error_after_retries_and_does_not_leak_slot():
    async def scenario():
        registry = runtime_observability.TaskProgressRegistry()
        registry.register("req-bad", "a.wav", "ASR")
        guard = gpu_scheduler.GpuExecutionGuard(registry=registry)
        guard.initialize_capacity(1)

        async def bad():
            raise ValueError("前置校验失败")

        with pytest.raises(InvalidRequest) as error:
            await guard.execute(
                "req-bad",
                bad,
                lambda *args, **kwargs: None,
                enqueued_at=0.0,
                file_name="a.wav",
                mode="ASR",
            )
        assert error.value.error_type == "invalid_request_error"
        assert guard.available_slots == 1

    asyncio.run(scenario())
