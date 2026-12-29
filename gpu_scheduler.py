"""GPU 并发控制、Frozen World 与 OOM 恢复的独立深模块。

本模块把原先散落在 main.py 的并发信号量、冻结事件、活跃请求计数、
显存清理锁与 OOM 退避收敛为 ``GpuExecutionGuard``，并暴露只读观测属性，
不再依赖模块级裸全局变量或 ``globals()`` 反射。
"""

from __future__ import annotations

import asyncio
import gc
import random
import sys
import time as _time
import traceback

import runtime_observability
from align_errors import AlignmentThresholdError, AudioDefectError
from fa_timestamp_validation import FaTimestampError
from request_codec import InvalidRequest
from utils import with_chapter_identity

OOM_RETRY_BACKOFF_BASE_SECONDS = 2.0
"""OOM 重试的退避基数。"""

OOM_RETRY_BACKOFF_CAP_SECONDS = 30.0
"""单次退避上限。撞满重试次数也只有几次，上限防的是把等待叠成分钟级。"""


def oom_retry_backoff_seconds(attempt: int, jitter_ratio: float = 0.25) -> float:
    """第 `attempt` 次 OOM 重试前的等待秒数：指数增长 + 抖动 + 上限。

    纯函数，便于单测。`jitter_ratio` 是抖动的相对幅度：实际值落在
    `[基础值 × (1 - ratio), 基础值 × (1 + ratio)]`，两端都不小于零。
    """
    base = min(OOM_RETRY_BACKOFF_CAP_SECONDS, OOM_RETRY_BACKOFF_BASE_SECONDS * (2 ** max(0, attempt)))
    span = base * max(0.0, jitter_ratio)
    return max(0.0, base + random.uniform(-span, span))


def is_out_of_memory_error(error: BaseException) -> bool:
    """是否 GPU OOM 错误。不强制导入 torch，优先使用已加载模块判断。"""
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            if isinstance(error, torch.cuda.OutOfMemoryError):
                return True
        except AttributeError:
            pass
    return "out of memory" in str(error).lower()


def map_pipeline_error(error: BaseException, file_name: str | None) -> InvalidRequest:
    """把领域异常映射成对外请求级失败。纯函数，不写日志、不碰并发状态。"""
    if isinstance(error, AlignmentThresholdError):
        return InvalidRequest(
            with_chapter_identity(str(error), file_name), "alignment_threshold_error"
        )
    if isinstance(error, FaTimestampError):
        return InvalidRequest(
            with_chapter_identity(str(error), file_name), "fa_timestamp_error"
        )
    if isinstance(error, AudioDefectError):
        return InvalidRequest(str(error), "audio_defect", reason=error.reason)
    if isinstance(error, ValueError):
        return InvalidRequest(
            with_chapter_identity(str(error), file_name), "invalid_request_error"
        )
    return InvalidRequest(str(error), "server_error", 500)


class GpuExecutionGuard:
    """计算区并发与显存恢复守卫。

    所有可变状态都收在实例里；队列观测与测试只读取公开属性
    ``capacity`` / ``available_slots`` / ``active_requests`` / ``is_frozen``。
    """

    def __init__(
        self,
        *,
        registry: "runtime_observability.TaskProgressRegistry | None" = None,
        sleep_fn=None,
        backoff_fn=None,
        gc_collect_fn=None,
        empty_cache_fn=None,
    ) -> None:
        self._registry = registry or runtime_observability.TASK_REGISTRY
        self._sleep_fn = sleep_fn
        self._backoff_fn = backoff_fn or oom_retry_backoff_seconds
        self._gc_collect_fn = gc_collect_fn or gc.collect
        self._empty_cache_fn = empty_cache_fn
        self._capacity = 0
        self._semaphore: asyncio.Semaphore | None = None
        self._slots_in_use = 0
        self._active_requests = 0
        self._frozen_event = asyncio.Event()
        self._frozen_event.set()
        self._idle_event = asyncio.Event()
        self._idle_event.set()
        self._state_lock = asyncio.Lock()
        self._stw_lock = asyncio.Lock()

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def available_slots(self) -> int:
        if self._semaphore is None:
            return 0
        return max(0, self._capacity - self._slots_in_use)

    @property
    def active_requests(self) -> int:
        return self._active_requests

    @property
    def is_frozen(self) -> bool:
        return not self._frozen_event.is_set()

    def bind_registry(self, registry: "runtime_observability.TaskProgressRegistry") -> None:
        self._registry = registry

    def initialize_capacity(self, capacity: int) -> None:
        """设置计算槽位上限。原实现于 lifespan 探针完成后写入。"""
        normalized = max(1, int(capacity))
        self._capacity = normalized
        self._semaphore = asyncio.Semaphore(normalized)
        self._slots_in_use = 0

    async def _sleep(self, seconds: float) -> None:
        if self._sleep_fn is not None:
            result = self._sleep_fn(seconds)
            if hasattr(result, "__await__"):
                await result
        else:
            await asyncio.sleep(seconds)

    def _clear_gpu_cache(self) -> None:
        if self._empty_cache_fn is not None:
            self._empty_cache_fn()
            return
        torch = sys.modules.get("torch")
        if torch is None:
            return
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    async def trigger_frozen_world(self) -> None:
        """暂停新请求进入计算区，等活跃请求清零后清理显存，再解除冻结。"""
        if self._stw_lock.locked():
            return

        async with self._stw_lock:
            self._frozen_event.clear()
            runtime_observability.log_fatal(
                f"检测到碎片化 OOM | 触发 Frozen World，暂停进入计算区 | "
                f"{self._registry.snapshot()}"
            )
            if self._active_requests > 0:
                await self._idle_event.wait()

            runtime_observability.log_fatal("核心计算区已清零 | 开始执行物理级显存清理...")
            self._gc_collect_fn()
            self._clear_gpu_cache()

            runtime_observability.log_fatal("清理完毕 | 解除 Frozen World，恢复队列处理。")
            self._frozen_event.set()

    def initialize_from_hardware(self, pipeline, config) -> tuple[str, int, str]:
        """按硬件与模型预热探针推算槽位上限并初始化守卫。

        保持原 lifespan 的日志顺序、并发公式与回执文案不变。
        返回 ``(ready_device, ready_concurrency, concurrency_basis)``。
        """
        from utils import get_container_available_memory, get_container_cpu_count

        log_info = runtime_observability.log_info
        import torch

        device = getattr(pipeline, "device", "cpu")
        if device == "cpu" or not torch.cuda.is_available():
            cores = get_container_cpu_count()
            max_concurrency_by_cpu = max(1, cores * config["cpu_ratio"])
            available_ram_gb = get_container_available_memory() / (1024 ** 3)
            estimated_ram_per_req_gb = 1.5
            max_concurrency_by_ram = max(1, int(available_ram_gb // estimated_ram_per_req_gb))
            final_concurrency = min(max_concurrency_by_cpu, max_concurrency_by_ram)
            self.initialize_capacity(final_concurrency)

            ready_device = f"CPU 模式 | {cores}核 | {available_ram_gb:.1f}GB RAM"
            ready_concurrency = final_concurrency
            concurrency_basis = (
                f"CPU={max_concurrency_by_cpu} (核数×cpu_ratio)"
                f" RAM={max_concurrency_by_ram} ({available_ram_gb:.1f}GB ÷ {estimated_ram_per_req_gb}GB/请求)"
            )
            return ready_device, ready_concurrency, concurrency_basis

        import numpy as np

        log_info("GPU 显存探针 (Warm-up)...")
        torch.cuda.reset_peak_memory_stats()
        static_vram = torch.cuda.memory_allocated()
        log_info(f"静态显存: {static_vram / (1024**3):.2f} GB")

        dummy_audio = np.random.randn(16000 * 30).astype(np.float32) * 0.01
        dummy_tuple = (dummy_audio, 16000)

        log_info("ASR 预热推理...")
        try:
            pipeline.asr_model.transcribe(audio=dummy_tuple, language="zh")
        except Exception:
            pass

        log_info("FA 预热推理...")
        try:
            pipeline.fa_model.align(audio=dummy_tuple, text="假", language="zh")
        except Exception:
            pass

        peak_vram = torch.cuda.max_memory_allocated()
        dynamic_vram_per_req = peak_vram - static_vram
        estimated_dynamic_vram = max(dynamic_vram_per_req, 1.5 * 1024**3)
        log_info(f"单请求峰值: {estimated_dynamic_vram / (1024**3):.2f} GB")

        total_vram = torch.cuda.get_device_properties(0).total_memory
        safe_buffer = 1 * 1024**3
        available_vram = total_vram - static_vram - safe_buffer

        max_concurrency = max(1, int(available_vram // estimated_dynamic_vram))
        self.initialize_capacity(max_concurrency)

        ready_device = f"GPU 模式 | {torch.cuda.get_device_name(0)}"
        ready_concurrency = max_concurrency
        concurrency_basis = (
            f"显存={available_vram / (1024**3):.2f}GB ÷ 单请求峰值 "
            f"{estimated_dynamic_vram / (1024**3):.2f}GB"
        )
        return ready_device, ready_concurrency, concurrency_basis

    async def execute(
        self,
        req_id: str,
        work_fn,
        log_line,
        *,
        enqueued_at: float,
        file_name: str | None,
        mode: str,
        max_retries: int = 3,
        started_at_callback=None,
        done_at_callback=None,
        mark_failed_callback=None,
        reset_for_retry_callback=None,
    ):
        """在冻结门与并发槽位约束下执行计算，并保留原有 OOM 重试与日志。

        ``work_fn`` 是无参异步可调用对象，返回 pipeline 结果。
        """
        mark_running = started_at_callback or self._registry.mark_running
        mark_done = done_at_callback or self._registry.mark_done
        mark_failed = mark_failed_callback or self._registry.mark_failed
        reset_for_retry = reset_for_retry_callback or self._registry.reset_for_retry
        snapshot = self._registry.snapshot
        count_earlier = self._registry.count_earlier_requests

        for attempt in range(max_retries):
            await self._frozen_event.wait()
            started_at = None
            try:
                if self._semaphore is None:
                    raise RuntimeError("GpuExecutionGuard 尚未初始化容量")
                await self._semaphore.acquire()
                self._slots_in_use += 1
                try:
                    started_at = mark_running(req_id)
                    assert started_at is not None, "请求已登记，mark_running 必须返回时刻"
                    log_line(
                        f"▶️ 开始计算 | 模式: {mode} | 排队 {runtime_observability._fmt_dur(started_at - enqueued_at)} | "
                        f"排在 {count_earlier(req_id)} 个之后 | 尝试 {attempt + 1}/{max_retries} | "
                        f"{snapshot()}"
                    )

                    async with self._state_lock:
                        if self._active_requests == 0:
                            self._idle_event.clear()
                        self._active_requests += 1
                    try:
                        result = await work_fn()
                    finally:
                        async with self._state_lock:
                            self._active_requests -= 1
                            if self._active_requests == 0:
                                self._idle_event.set()

                    done_at = mark_done(req_id) or _time.time()
                    log_line(
                        f"✅ 计算完成 | 模式: {mode} | 排队 {runtime_observability._fmt_dur(started_at - enqueued_at)} | "
                        f"计算 {runtime_observability._fmt_dur(done_at - started_at)} | 总计 {runtime_observability._fmt_dur(done_at - enqueued_at)}"
                    )
                    return result
                finally:
                    self._slots_in_use -= 1
                    self._semaphore.release()

            except AlignmentThresholdError as error:
                mark_failed(req_id)
                log_line(
                    f"⚠️ 对齐匹配熔断（首尾 chunk 对齐失败） | "
                    f"{runtime_observability._failure_elapsed(enqueued_at, started_at)}",
                    "warn",
                )
                log_line(str(error), "warn")
                raise map_pipeline_error(error, file_name) from error

            except FaTimestampError as error:
                mark_failed(req_id)
                first_line = str(error).split("\n", 1)[0]
                log_line(
                    f"⚠️ FA 对齐失败（时间戳校验未通过） | "
                    f"{runtime_observability._failure_elapsed(enqueued_at, started_at)} | {first_line}",
                    "error",
                )
                raise map_pipeline_error(error, file_name) from error

            except Exception as error:
                is_oom = is_out_of_memory_error(error)

                if is_oom and attempt < max_retries - 1:
                    mark_failed(req_id)
                    reset_for_retry(req_id)
                    enqueued_at = _time.time()
                    log_line(
                        f"拦截 OOM 发生 | 当前请求转入挂起重试状态 ({attempt + 1}/{max_retries}) | "
                        f"{runtime_observability._failure_elapsed(enqueued_at, started_at)} | {snapshot()}",
                        "warn",
                    )
                    del error
                    asyncio.create_task(self.trigger_frozen_world())
                    await self._sleep(self._backoff_fn(attempt))
                    continue

                mark_failed(req_id)
                if is_oom:
                    log_line(
                        f"严重错误 | GPU OOM 彻底耗尽 | {runtime_observability._failure_elapsed(enqueued_at, started_at)}",
                        "error",
                    )
                    raise InvalidRequest("GPU 资源耗尽。", "server_error", 500) from error

                if isinstance(error, AudioDefectError):
                    first_line = str(error).split("\n", 1)[0]
                    log_line(
                        f"请求被前置校验拒绝（音频缺陷） | {file_name or '(未命名)'} | "
                        f"reason={error.reason} | {runtime_observability._failure_elapsed(enqueued_at, started_at)} | {first_line}",
                        "error",
                    )
                    raise map_pipeline_error(error, file_name) from error

                if isinstance(error, ValueError):
                    first_line = str(error).split("\n", 1)[0]
                    log_line(
                        f"请求被前置校验拒绝 | {file_name or '(未命名)'} | "
                        f"{type(error).__name__}: {first_line} | {runtime_observability._failure_elapsed(enqueued_at, started_at)}",
                        "error",
                    )
                    raise map_pipeline_error(error, file_name) from error

                log_line(
                    f"运行时发生未捕获异常 | {runtime_observability._failure_elapsed(enqueued_at, started_at)} | "
                    f"{type(error).__name__}: {error}",
                    "error",
                )
                runtime_observability.log_block(
                    ["堆栈"] + traceback.format_exc().rstrip().split("\n"),
                    req_id=req_id,
                    level="ERROR",
                )
                raise map_pipeline_error(error, file_name) from error

        raise AssertionError("重试循环必须以返回或抛错结束")
