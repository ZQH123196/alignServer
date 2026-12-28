import os
import sys
import time as _time

# stdout 一旦被重定向到管道/文件（nohup、tee），Python 默认块缓冲：日志攒到 8KB 才出现，
# 启动阶段整体不可见。强制行缓冲让每一行即时落终端。
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

_BOOT_AT = _time.monotonic()
_BOOT_TOTAL = 7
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


boot("进程已启动 | 正在导入 torch / numpy / fastapi / uvicorn（静默阶段）...")

# libgomp（torch 自带的 OpenMP 运行库）在 .so 被 dlopen 时读一次 OMP_NUM_THREADS，
# 要求正整数。系统镜像注入的 0 是无效值，libgomp 报错并回退到宿主机核数。
# 系统文件不能改，在 import torch 之前覆盖成容器配额。
# pipeline 内还会用 torch.set_num_threads 按 cpu_ratio 再收紧，这里只定上限。
from utils import get_container_cpu_count

os.environ["OMP_NUM_THREADS"] = str(get_container_cpu_count())
os.environ["MKL_NUM_THREADS"] = str(get_container_cpu_count())

import json
import asyncio
import gc
import random
import re
import jieba
import torch
import numpy as np
import uvicorn
import tempfile
import uuid  
import traceback  
import threading
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import unquote, urlsplit

import async_logging
import audio_url
import executor
import task_store
import ws_endpoint
import ws_operations
from fastapi import FastAPI, Form, UploadFile, File
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from python_multipart import MultipartParser
from python_multipart.multipart import parse_options_header
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

from audio_url import AudioUrlError
from env_config import (
    StartupConfigError,
    check_device_capability,
    check_lockfile,
    load_server_env,
)
from utils import get_container_available_memory, normalize_multipart_line_endings, with_chapter_identity
import transformers
transformers.logging.set_verbosity_error()
# set_verbosity_error() 连带关掉权重加载进度条，静默只能靠阶段日志兜住。
boot("依赖导入完成 | 校验启动配置...")


# =====================================================================
# 任务注册表 + 结构化日志
#   - 任务注册表：req_id -> 文件名、模式、状态、入队与开始时刻。日志的队列视图、
#     最终报告的文件名、OOM 重试的复位都读它。
#   - 日志：带时间戳 + 级别 + req_id。启用 LOGGING_FILE 后走异步线程落盘，
#     调用线程只拼字符串入队，不碰文件句柄（见 async_logging.py）。
#   - 定义在 from pipeline import 之前：pipeline.py 与 cloud_hotword.py 都要
#     `from main import log, ...`。
# =====================================================================
_TASK_REGISTRY: dict = {}      # req_id -> {file, mode, status, enqueue_at, start_at}
_REG_LOCK = threading.Lock()

# 单次日志调用保留的任务明细上限。超过的部分只进计数不进明细，避免一次批量提交
# 把几十行拼进同一行日志里。
_QUEUE_DETAIL_LIMIT = 12

_STATUS_WAITING = "waiting"
_STATUS_RUNNING = "running"
_STATUS_DONE = "done"
_STATUS_FAILED = "failed"

# 当时最多允许并行的请求数。日志里报「N/M」要知道 M，故在 lifespan 里写入。
_PARALLEL_CAPACITY = 0


def register(req_id: str, file_name: str, mode: str) -> float:
    """入队登记，返回入队时刻。

    入队时刻是「排队时长」的唯一基准。前面的请求数由 task_queue_snapshot() 在
    同一次调用里给出，两处不必各算一遍。
    """
    with _REG_LOCK:
        now = _time.time()
        _TASK_REGISTRY[req_id] = {
            "file": file_name or "(未命名)",
            "mode": mode,
            "status": _STATUS_WAITING,
            "enqueue_at": now,
            "start_at": None,
        }
        return now


def _set_status(req_id: str, new_status: str) -> float | None:
    """改状态，返回本次状态切换的时刻（没有该任务时返回 None）。"""
    with _REG_LOCK:
        info = _TASK_REGISTRY.get(req_id)
        if not info:
            return None
        now = _time.time()
        info["status"] = new_status
        if new_status == _STATUS_RUNNING and info["start_at"] is None:
            info["start_at"] = now
        return now


def mark_running(req_id: str) -> float | None:
    return _set_status(req_id, _STATUS_RUNNING)


def mark_done(req_id: str) -> float | None:
    return _set_status(req_id, _STATUS_DONE)


def mark_failed(req_id: str) -> float | None:
    return _set_status(req_id, _STATUS_FAILED)


def reset_for_retry(req_id: str) -> None:
    """OOM 等场景下，把任务状态拉回 WAITING 用于下一轮重试，保留原 req_id 与文件信息。"""
    with _REG_LOCK:
        info = _TASK_REGISTRY.get(req_id)
        if not info:
            return
        info["status"] = _STATUS_WAITING
        info["enqueue_at"] = _time.time()
        info["start_at"] = None


def unregister(req_id: str) -> None:
    with _REG_LOCK:
        _TASK_REGISTRY.pop(req_id, None)


def _count_earlier_requests(req_id: str) -> int:
    """比本请求更早入队、且仍在运行或等待的请求数。

    口径与「排队」时长一致：都从 enqueue_at 起算。OOM 重试会把 enqueue_at 刷新，
    重试中的请求按重新排队计，与它在调度里的实际位置一致。
    """
    with _REG_LOCK:
        info = _TASK_REGISTRY.get(req_id)
        if not info:
            return 0
        mine = info["enqueue_at"]
        return sum(
            1
            for other in _TASK_REGISTRY.values()
            if other["enqueue_at"] < mine
            and other["status"] in (_STATUS_RUNNING, _STATUS_WAITING)
        )


def note_audio_file(req_id: str, file_name: str) -> None:
    """计算区里发现真实音频文件名时回填到注册表。

    请求入口拿到的 `UploadFile.filename` 是调用方传的名字，可能为空或与实际落盘不符；
    流水线打开音频后知道真名，回填一次让后续的队列视图显示真名。
    """
    with _REG_LOCK:
        info = _TASK_REGISTRY.get(req_id)
        if info is not None and file_name:
            info["file"] = file_name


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


def _is_frozen() -> bool:
    """Frozen World 是否正在暂停入计算区。事件对象定义在 CONFIG 之后，这里按名取。"""
    event = globals().get("world_frozen_event")
    return event is not None and not event.is_set()


def task_queue_snapshot() -> str:
    """当前任务视图，一行。

    形如 `任务 5 | 运行2/8 等待3 | 运行: a A 1.2s ; b B 0.4s | 等待: c C 3.0s`。
    只列当前在跑与在等的请求；已完成、失败的请求由各自的完成/失败日志给出，
    不留在快照里冒充积压。
    """
    with _REG_LOCK:
        items = [(_req_id, dict(info)) for _req_id, info in _TASK_REGISTRY.items()]

    now = _time.time()
    running = [item for item in items if item[1]["status"] == _STATUS_RUNNING]
    waiting = [item for item in items if item[1]["status"] == _STATUS_WAITING]
    # done/failed 的请求还挂在注册表里等出队，但它们已封口，不参与「还要等多久」
    # 的判断。列出来只会让「收尾 N」被误读成「N 个卡住了」。
    # Frozen World 期间所有等待都是显存清理期间的挂起，不是算力排队，必须标出来。
    frozen = _is_frozen()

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

    capacity = f"/{_PARALLEL_CAPACITY}" if _PARALLEL_CAPACITY else ""
    summary = f"运行{len(running)}{capacity} 等待{len(waiting)}"
    if frozen:
        summary += " 冻结中"

    blocks = [summary]
    if running:
        blocks.append("| 运行: " + " ; ".join(render(running, True)))
    if waiting:
        blocks.append("| 等待: " + " ; ".join(render(waiting, False)))
    return "任务 " + str(len(items)) + " | " + " ".join(blocks)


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


def _failure_elapsed(enqueued_at: float, started_at: float | None = None) -> str:
    """失败落点统一的耗时前缀。答出「等了多久、跑了多久、总共多久」。

    排队阶段就失败的请求没有 started_at，此时只报总计。
    """
    now = _time.time()
    if started_at is None:
        return f"请求总计 {_fmt_dur(now - enqueued_at)}"
    return (
        f"排队 {_fmt_dur(started_at - enqueued_at)}"
        f" | 计算 {_fmt_dur(now - started_at)}"
        f" | 总计 {_fmt_dur(now - enqueued_at)}"
    )


def _log_if_still_waiting(req_id: str, file_name: str | None) -> None:
    """出队前兜底：状态还是 WAITING 说明请求在进入计算区之前就结束了。

    正常路径到这里状态已经是 done / failed / 校验阶段已置 failed，函数什么也不做。
    """
    with _REG_LOCK:
        info = _TASK_REGISTRY.get(req_id)
        still_waiting = info is not None and info["status"] == _STATUS_WAITING
        enqueued_at = info["enqueue_at"] if info else None
    if not still_waiting:
        return
    mark_failed(req_id)
    log_error(
        f"❌ 请求在进入计算区之前结束 | {file_name or '(未命名)'} | "
        f"{_failure_elapsed(enqueued_at)}",
        req_id=req_id,
    )


def _log_rejected(req_id: str, reason: str, file_name: str | None) -> None:
    """请求在进入计算区之前被参数校验拒绝。

    拒绝发生在登记之后，所以入口行与队列快照里能看到它；这里补一行说明原因，
    并用 mark_failed 立即封口，不让它继续占用等待位。
    """
    mark_failed(req_id)
    log_warn(
        f"⛔ 请求被拒绝（未进入计算区） | {file_name or '(未命名)'} | {reason}",
        req_id=req_id,
    )


# 启动即校验环境变量、依赖锁与硬件能力：任一项不通过都直接拒绝启动，
# 不留到请求中途炸。放在业务模块导入之前 —— 校验失败时无需先付 pipeline 的导入代价。
_HARDWARE_RECEIPT = ""
try:
    SERVER_ENV = load_server_env()
    _startup_problems: list[str] = []
    check_lockfile(_startup_problems)
    try:
        import websockets  # noqa: F401  只用于确认依赖在位
    except ModuleNotFoundError:
        # WS 入口是长期接口，缺依赖时宁可启动失败，也不留「服务起来了但 WS 不可用」。
        _startup_problems.append("缺少 websockets 依赖，WS 入口无法提供；请执行 `uv sync --frozen`")
    _HARDWARE_RECEIPT = check_device_capability(SERVER_ENV.device, _startup_problems)
    if _startup_problems:
        raise StartupConfigError(_startup_problems)
except StartupConfigError as config_error:
    log_block(["启动检查未通过，服务拒绝启动"] + config_error.problems, level="FATAL")
    sys.exit(1)

# 校验通过才知道日志文件路径，此时才接管输出。此后的每一行都会同时进文件。
install_async_logging(SERVER_ENV.logging_file)
boot(f"启动检查通过 | 目标监听 {SERVER_ENV.host}:{SERVER_ENV.port} | 导入对齐 pipeline（静默阶段）...")

# [修改点 1]：引入我们新定义的 AlignmentThresholdError
from pipeline import LongAudioAlignPipeline, AlignmentThresholdError, build_sampling_params
from cloud_hotword import CloudHotwordAlignPipeline, AudioDefectError, resolve_language as resolve_cloud_language
from fa_timestamp_validation import FaTimestampError
boot("业务模块导入完成 | 组装 FastAPI 应用")

CONFIG = {
    "cpu_ratio": 0.7,
    "chunk_max_sec": 60,
    "vad_padding_sec": 0.3,
    "min_tail_sec": 30,         # 首尾 chunk 最短时长，过短则向前/后合并，避免残片让 FA 验证失效
    "language": "zh",
}

pipeline_instance = None
cloud_pipeline_instance = None
gpu_semaphore = None
_AUDIO_URL_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="audio-url")
"""audio_url 拉取的独立线程池：与 GPU 槽位和默认线程池解耦，下载阻塞不占计算槽位。"""

VALID_ALIGNMENT_MODELS = [
    "Qwen/Qwen3-ASR-0.6B + Qwen/Qwen3-ForcedAligner-0.6B",
]
VALID_FA_ONLY_MODELS = [
    "Qwen/Qwen3-ForcedAligner-0.6B",
]
VALID_ASR_MODELS = [
    "Qwen/Qwen3-ASR-0.6B-hf", 
    "Qwen3-ASR-0.6B-hf", 
    "Qwen/Qwen3-ASR-0.6B", 
    "Qwen3-ASR-0.6B"
]
VALID_CLOUD_HOTWORD_MODELS = [
    "qwen-audio-3.1-asr-flash-filetrans + Qwen3-ForcedAligner-0.6B",
]
CLOUD_HOTWORD_SUPPORTED_LANGUAGES = {"zh", "en"}

MODE_ASR = "ASR"
MODE_ALIGN = "ASR+ForcedAligner"
MODE_FA_ONLY = "ForcedAligner"
MODE_CLOUD_HOTWORD = "CloudHotword"


@dataclass(frozen=True)
class TranscriptionForm:
    """请求表单的原文。经 load_request 裁决后才成为 AlignmentRequest。"""

    model: str
    prompt: str = ""
    response_format: str = "json"
    language: str | None = None
    temperature: float | None = None
    top_p: float | None = None
    n: int | None = None


@dataclass(frozen=True)
class AlignmentRequest:
    """裁决通过的请求，即应用层的载荷。"""

    mode: str
    file_name: str | None
    prompt: str
    response_format: str
    language: str | None
    temperature: float | None
    top_p: float | None
    n: int | None
    audio_path: str
    audio_url: str | None = None

    def result_payload(self, result: dict) -> dict:
        """把 pipeline 结果编成对外结果。纯 ASR 的 json 形态只保留 text。"""
        if self.mode == MODE_ASR and self.response_format == "json":
            return {"text": result.get("text", "")}
        return result

world_frozen_event = asyncio.Event()
world_frozen_event.set() 

active_gpu_requests = 0
gpu_state_lock = asyncio.Lock()
stw_lock = asyncio.Lock()

async def trigger_frozen_world():
    global active_gpu_requests
    if stw_lock.locked(): return
        
    async with stw_lock:
        world_frozen_event.clear()
        log_fatal(f"检测到碎片化 OOM | 触发 Frozen World，暂停进入计算区 | {task_queue_snapshot()}")
        while active_gpu_requests > 0: await asyncio.sleep(0.5)

        log_fatal("核心计算区已清零 | 开始执行物理级显存清理...")
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()

        log_fatal("清理完毕 | 解除 Frozen World，恢复队列处理。")
        world_frozen_event.set()

@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline_instance, cloud_pipeline_instance, gpu_semaphore
    
    log_info("服务初始化中...")
    log_block(["启动配置"] + SERVER_ENV.describe() + ([_HARDWARE_RECEIPT] if _HARDWARE_RECEIPT else []))
    boot("正在加载分词词典（jieba）...")
    jieba_at = _time.time()
    jieba.initialize()
    log_info(f"分词词典加载完成 | 耗时 {_time.time() - jieba_at:.1f}s")
    boot("正在加载本地模型权重（Silero VAD + Qwen3-ASR + ForcedAligner，静默阶段）...")
    load_at = _time.time()
    pipeline_instance = LongAudioAlignPipeline(CONFIG)
    log_info(f"本地模型加载完成 | 耗时 {_time.time() - load_at:.1f}s")
    cloud_pipeline_instance = CloudHotwordAlignPipeline(
        fa_model=pipeline_instance.fa_model,
        fa_lock=pipeline_instance.fa_lock,
        config=CONFIG,
    )
    
    if pipeline_instance.device == "cpu" or not torch.cuda.is_available():
        cores = get_container_cpu_count()
        max_concurrency_by_cpu = max(1, cores * CONFIG["cpu_ratio"])
        available_ram_gb = get_container_available_memory() / (1024 ** 3)
        estimated_ram_per_req_gb = 1.5 
        max_concurrency_by_ram = max(1, int(available_ram_gb // estimated_ram_per_req_gb))
        final_concurrency = min(max_concurrency_by_cpu, max_concurrency_by_ram)
        gpu_semaphore = asyncio.Semaphore(final_concurrency)
        
        ready_device = f"CPU 模式 | {cores}核 | {available_ram_gb:.1f}GB RAM"
        ready_concurrency = final_concurrency
        concurrency_basis = (
            f"CPU={max_concurrency_by_cpu} (核数×cpu_ratio)"
            f" RAM={max_concurrency_by_ram} ({available_ram_gb:.1f}GB ÷ {estimated_ram_per_req_gb}GB/请求)"
        )
    else:
        log_info("GPU 显存探针 (Warm-up)...")
        torch.cuda.reset_peak_memory_stats()
        static_vram = torch.cuda.memory_allocated()
        log_info(f"静态显存: {static_vram / (1024**3):.2f} GB")
        
        dummy_audio = np.random.randn(16000 * 30).astype(np.float32) * 0.01
        dummy_tuple = (dummy_audio, 16000)
        
        log_info("ASR 预热推理...")
        try: pipeline_instance.asr_model.transcribe(audio=dummy_tuple, language="zh")
        except Exception: pass
            
        log_info("FA 预热推理...")
        try: pipeline_instance.fa_model.align(audio=dummy_tuple, text="假", language="zh")
        except Exception: pass 
            
        peak_vram = torch.cuda.max_memory_allocated()
        dynamic_vram_per_req = peak_vram - static_vram
        estimated_dynamic_vram = max(dynamic_vram_per_req, 1.5 * 1024**3) 
        log_info(f"单请求峰值: {estimated_dynamic_vram / (1024**3):.2f} GB")
        
        total_vram = torch.cuda.get_device_properties(0).total_memory
        safe_buffer = 1 * 1024**3 
        available_vram = total_vram - static_vram - safe_buffer
        
        max_concurrency = max(1, int(available_vram // estimated_dynamic_vram))
        gpu_semaphore = asyncio.Semaphore(max_concurrency)

        ready_device = f"GPU 模式 | {torch.cuda.get_device_name(0)}"
        ready_concurrency = max_concurrency
        concurrency_basis = (
            f"显存={available_vram / (1024**3):.2f}GB ÷ 单请求峰值 "
            f"{estimated_dynamic_vram / (1024**3):.2f}GB"
        )

    global _PARALLEL_CAPACITY
    _PARALLEL_CAPACITY = ready_concurrency
    log_block([
        f"🚀 模型与并发初始化完成 | {ready_device}",
        f"并行上限 : {ready_concurrency}（取较小值：{concurrency_basis}）",
        f"日志文件 : {async_logging.file_path()}",
        f"监听地址 : http://{SERVER_ENV.host}:{SERVER_ENV.port}（本机访问用 127.0.0.1）",
    ])
    log_info("下方出现 uvicorn 的 `Uvicorn running on ...` 行即为真正启动完成，可接收请求")

    yield
    _AUDIO_URL_EXECUTOR.shutdown(wait=False, cancel_futures=True)
    log_info(f"服务正在关闭，清理资源 | {task_queue_snapshot()}")


app = FastAPI(lifespan=lifespan, title="Long Audio Aligner API")

# =====================================================================
# 应用层接线
#   任务表与执行器来自 task_store.py / executor.py，两个服务各一份、逐字相同。
#   本文件只负责把「执行什么」注入进去：任务体是 gpu_semaphore 下的 pipeline 调用，
#   请求裁决与执行细节留在 load_request / run_alignment_task 里。
# =====================================================================
_TASKS = task_store.TaskStore()
"""任务表。应用层唯一实例，进程内共享。任务状态只存在进程内存里，进程重启即丢。"""


class InvalidRequest(ValueError):
    """一次请求级确定性失败。携带对外错误类型与 HTTP 状态码。

    裁决失败与计算区里的失败都走它：两类都是同一份请求再跑一次也不会变的结果。

    `str()` 只给诊断正文，错误类型单独落在 `error_type` 上。任务体抛错前经
    `as_task_failure` 转一次，查询端点的 error 首行因此仍是请求级错误类型，
    与同步端点当年返回的 error.type 同名。
    """

    def __init__(
        self,
        message: str,
        error_type: str,
        status_code: int = 400,
        reason: str = "",
    ):
        super().__init__(message)
        self.error_type = error_type
        self.status_code = status_code
        self.reason = reason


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


def as_task_failure(error: "InvalidRequest", file_name: str | None = None) -> Exception:
    """把请求级失败转成执行器能落进任务表的异常。

    执行器读两个属性：`error_code`（可判定的失败类型）与消息（人读原因）。
    这里把 `error.error_type` 挂成 `error_code` 属性 —— 不再按类型名造一个
    同名类去骗 `type(error).__name__`，那条路改个文案就断。

    `audio_defect` 只在异步任务体里抛出，查询端只拿得到 `TaskRecord.error`
    与 `error_code`。诊断文本在这里补齐章节身份前缀，调用方才能定位到章。
    """
    message = str(error)
    if error.error_type == "audio_defect":
        message = with_chapter_identity(message, file_name)
    failure = ValueError(message)
    failure.error_code = error.error_type  # type: ignore[attr-defined]
    return failure


def _log_task_failure(task_id: str, error: BaseException) -> None:
    """执行体抛错时的日志。原因已由执行器写进任务表的 error，这里补定位信息。"""
    log_error(
        f"任务失败 | {type(error).__name__}: {error}",
        req_id=task_id,
    )


async def _fetch_audio_url_to_temp(audio_url_value: str, audio_path: str) -> int:
    """在独立线程池里把 `audio_url` 下载到预留临时文件，策略拒绝统一转 `audio_url_error`。"""
    loop = asyncio.get_running_loop()
    try:
        return await loop.run_in_executor(
            _AUDIO_URL_EXECUTOR,
            audio_url.fetch_audio_url,
            audio_url_value,
            audio_path,
            SERVER_ENV.audio_url_policy,
        )
    except AudioUrlError as error:
        raise InvalidRequest(str(error), "audio_url_error") from error


async def run_alignment_task(task_id: str, request: AlignmentRequest) -> str:
    """任务体：等待计算区放行、取得 gpu_semaphore、调用 pipeline，返回响应体。

    响应体按 request 编好（纯 ASR 的 json 形态只保留 text），执行器原样存进结果，
    查询端点与提交端点都直接用它。

    `audio_url` 的下载发生在进入 `world_frozen_event` / `gpu_semaphore` 之前，
    不占 GPU 槽位、不进入 OOM 重试循环；失败按任务失败落账（error_code=audio_url_error）。

    req_id 仍是队列位置标识，与对外任务号并行使用。任务号同时作为日志的定位标识，
    便于按任务号把一次提交的入口行、计算行与失败行串起来。
    """
    req_id = str(uuid.uuid4())[:8]
    registered_at = register(req_id, request.file_name, request.mode)

    def log_line(message: str, level: str = "info") -> None:
        writer = {"info": log_info, "warn": log_warn, "error": log_error}[level]
        writer(message, req_id=req_id)

    log_line(
        f"📥 接收请求 | 模式: {request.mode} | 文件: {request.file_name or '(未命名)'} | "
        f"任务号: {task_id} | 排在 {_count_earlier_requests(req_id)} 个之后 | {task_queue_snapshot()}"
    )

    try:
        if request.audio_url is not None:
            log_line(f"⬇️ 拉取 audio_url | {audio_url.redact_url_for_log(request.audio_url)}")
            try:
                await _fetch_audio_url_to_temp(request.audio_url, request.audio_path)
            except InvalidRequest as error:
                log_line(
                    f"⛔ audio_url 拉取失败 | {audio_url.redact_url_queries(str(error))}",
                    "error",
                )
                raise
            log_line(f"✅ audio_url 拉取完成 | 文件: {request.file_name or '(未命名)'}")
        result = await _align_with_retries(req_id, request, log_line, registered_at)
        return json.dumps(request.result_payload(result), ensure_ascii=False)
    except InvalidRequest as error:
        # 直接抛 InvalidRequest，执行器会把首行写成 "InvalidRequest"，
        # 盖掉请求级错误类型。转成类名即错误类型的异常再抛。
        raise as_task_failure(error, request.file_name) from error
    finally:
        _log_if_still_waiting(req_id, request.file_name)
        unregister(req_id)
        # 临时文件的生命周期跟着任务走：任务到终态（成功或失败）即删。
        # 放在任务体里而非端点里，因为提交端点已经返回，轮不到它收尾。
        if os.path.exists(request.audio_path):
            os.remove(request.audio_path)


async def _align_with_retries(
    req_id: str, request: AlignmentRequest, log_line, enqueued_at: float
) -> dict:
    global active_gpu_requests
    max_retries = 3
    for attempt in range(max_retries):
        await world_frozen_event.wait()
        started_at = None
        try:
            async with gpu_semaphore:
                started_at = mark_running(req_id)
                assert started_at is not None, "请求已登记，mark_running 必须返回时刻"
                log_line(
                    f"▶️ 开始计算 | 模式: {request.mode} | 排队 {_fmt_dur(started_at - enqueued_at)} | "
                    f"排在 {_count_earlier_requests(req_id)} 个之后 | 尝试 {attempt + 1}/{max_retries} | "
                    f"{task_queue_snapshot()}"
                )

                async with gpu_state_lock:
                    active_gpu_requests += 1
                try:
                    result = await _run_pipeline(request, req_id)
                finally:
                    async with gpu_state_lock:
                        active_gpu_requests -= 1

                done_at = mark_done(req_id) or _time.time()
                log_line(
                    f"✅ 计算完成 | 模式: {request.mode} | 排队 {_fmt_dur(started_at - enqueued_at)} | "
                    f"计算 {_fmt_dur(done_at - started_at)} | 总计 {_fmt_dur(done_at - enqueued_at)}"
                )
                return result

        except AlignmentThresholdError as e:
            mark_failed(req_id)
            log_line(
                f"⚠️ 对齐匹配熔断（首尾 chunk 对齐失败） | "
                f"{_failure_elapsed(enqueued_at, started_at)}",
                "warn",
            )
            log_line(str(e), "warn")
            raise InvalidRequest(
                with_chapter_identity(str(e), request.file_name), "alignment_threshold_error"
            ) from e

        except FaTimestampError as e:
            mark_failed(req_id)
            first_line = str(e).split("\n", 1)[0]
            log_line(
                f"⚠️ FA 对齐失败（时间戳校验未通过） | "
                f"{_failure_elapsed(enqueued_at, started_at)} | {first_line}",
                "error",
            )
            raise InvalidRequest(
                with_chapter_identity(str(e), request.file_name), "fa_timestamp_error"
            ) from e

        except Exception as e:
            is_oom = False
            try:
                if isinstance(e, torch.cuda.OutOfMemoryError):
                    is_oom = True
            except AttributeError:
                pass
            if "out of memory" in str(e).lower():
                is_oom = True

            if is_oom and attempt < max_retries - 1:
                mark_failed(req_id)
                reset_for_retry(req_id)
                enqueued_at = _time.time()
                log_line(
                    f"拦截 OOM 发生 | 当前请求转入挂起重试状态 ({attempt + 1}/{max_retries}) | "
                    f"{_failure_elapsed(enqueued_at, started_at)} | {task_queue_snapshot()}",
                    "warn",
                )
                del e
                asyncio.create_task(trigger_frozen_world())
                # 退避带抖动与上限：固定 2 秒会让所有撞 OOM 的请求在同一刻重新进入，
                # 冻结点一放开就一起再撞一次。抖动避免同步，上限避免退避越滚越长。
                await asyncio.sleep(oom_retry_backoff_seconds(attempt))
                continue

            mark_failed(req_id)
            if is_oom:
                log_line(
                    f"严重错误 | GPU OOM 彻底耗尽 | {_failure_elapsed(enqueued_at, started_at)}",
                    "error",
                )
                raise InvalidRequest("GPU 资源耗尽。", "server_error", 500) from e

            if isinstance(e, AudioDefectError):
                # 音频缺陷裁决的是这份音频，不是请求参数。调用方据此作废本章产物并重生成音频。
                first_line = str(e).split("\n", 1)[0]
                log_line(
                    f"请求被前置校验拒绝（音频缺陷） | {request.file_name or '(未命名)'} | "
                    f"reason={e.reason} | {_failure_elapsed(enqueued_at, started_at)} | {first_line}",
                    "error",
                )
                raise InvalidRequest(str(e), "audio_defect", reason=e.reason) from e

            if isinstance(e, ValueError):
                first_line = str(e).split("\n", 1)[0]
                log_line(
                    f"请求被前置校验拒绝 | {request.file_name or '(未命名)'} | "
                    f"{type(e).__name__}: {first_line} | {_failure_elapsed(enqueued_at, started_at)}",
                    "error",
                )
                raise InvalidRequest(
                    with_chapter_identity(str(e), request.file_name), "invalid_request_error"
                ) from e

            log_line(
                f"运行时发生未捕获异常 | {_failure_elapsed(enqueued_at, started_at)} | "
                f"{type(e).__name__}: {e}",
                "error",
            )
            log_block(["堆栈"] + traceback.format_exc().rstrip().split("\n"), req_id=req_id, level="ERROR")
            raise InvalidRequest(str(e), "server_error", 500) from e

    raise AssertionError("重试循环必须以返回或抛错结束")


async def _run_pipeline(request: AlignmentRequest, req_id: str) -> dict:
    """按模式调用 pipeline，返回结果。各模式的区别只在调用哪个方法。"""
    if request.mode == MODE_CLOUD_HOTWORD:
        return await run_in_threadpool(
            cloud_pipeline_instance.process_audio,
            audio_path=request.audio_path,
            reference_text=request.prompt,
            language_code=request.language,
            req_id=req_id,
        )
    if request.mode == MODE_ALIGN:
        return await run_in_threadpool(
            pipeline_instance.process_audio,
            audio_path=request.audio_path,
            reference_text=request.prompt,
            language_code=request.language,
            req_id=req_id,
        )
    if request.mode == MODE_FA_ONLY:
        return await run_in_threadpool(
            pipeline_instance.process_audio_fa_only,
            audio_path=request.audio_path,
            reference_text=request.prompt,
            language_code=request.language,
            req_id=req_id,
        )

    sampling_params = build_sampling_params(
        pipeline_instance.asr_model,
        temperature=request.temperature,
        top_p=request.top_p,
        n=request.n,
    )
    if sampling_params is not None:
        log_info(
            f"🎛️ 采样参数 | temperature={sampling_params.temperature}, "
            f"top_p={sampling_params.top_p}, n={sampling_params.n}",
            req_id=req_id,
        )
    return await run_in_threadpool(
        pipeline_instance.process_audio_asr_only,
        audio_path=request.audio_path,
        language_code=request.language,
        req_id=req_id,
        sampling_params=sampling_params,
    )


def _rejection_response(error: InvalidRequest, file_name: str | None):
    """把裁决失败编成响应。错误到响应的映射只在这里出现一次。"""
    if error.error_type == "server_error":
        return JSONResponse(
            status_code=error.status_code,
            content={"error": {"message": str(error), "type": "server_error"}},
        )
    return JSONResponse(
        status_code=error.status_code,
        content={
            "error": {
                "message": str(error),
                "type": error.error_type,
                "file": file_name or "(未命名)",
            }
        },
    )


def load_request(
    audio: bytes | None,
    file_name: str | None,
    form: "TranscriptionForm",
    audio_url: str | None = None,
) -> AlignmentRequest:
    """裁决请求并落临时文件，返回可交给执行器的载荷。

    非法请求在这里就抛 InvalidRequest，任务不会进入任务表；
    合法的请求返回时音频临时路径已预留，临时文件的生命周期跟着任务走。
    给 `audio_url` 时只预留同后缀临时文件，真正下载在任务体进入 GPU 区之前。
    `audio_url` 优先于上传文件；两者皆空即 400。
    """
    model = form.model
    is_alignment_mode = model in VALID_ALIGNMENT_MODELS
    is_fa_only_mode = model in VALID_FA_ONLY_MODELS
    is_cloud_hotword_mode = model in VALID_CLOUD_HOTWORD_MODELS

    if is_cloud_hotword_mode:
        mode = MODE_CLOUD_HOTWORD
    elif is_alignment_mode:
        mode = MODE_ALIGN
    elif is_fa_only_mode:
        mode = MODE_FA_ONLY
    else:
        mode = MODE_ASR

    valid_models = (
        VALID_ALIGNMENT_MODELS
        + VALID_FA_ONLY_MODELS
        + VALID_ASR_MODELS
        + VALID_CLOUD_HOTWORD_MODELS
    )
    if model not in valid_models:
        raise InvalidRequest(f"Bad Request: Unsupported model '{model}'.", "invalid_request_error")

    prompt = normalize_multipart_line_endings(form.prompt)
    if is_cloud_hotword_mode:
        try:
            resolve_cloud_language(form.language)
        except ValueError as error:
            raise InvalidRequest(str(error), "invalid_request_error") from error

    if mode != MODE_ASR:
        if not prompt or not prompt.strip():
            raise InvalidRequest("The 'prompt' parameter is required.", "invalid_request_error")
        if form.response_format != "verbose_json":
            raise InvalidRequest(
                "Only 'verbose_json' response_format is supported.", "invalid_request_error"
            )
        if form.temperature is not None or form.top_p is not None or form.n is not None:
            raise InvalidRequest(
                "Sampling params (temperature/top_p/n) are only valid in ASR mode.",
                "invalid_request_error",
            )

    if form.temperature is not None and not (0.0 <= form.temperature <= 2.0):
        raise InvalidRequest("temperature must be in [0, 2].", "invalid_request_error")
    if form.top_p is not None and not (0.0 < form.top_p <= 1.0):
        raise InvalidRequest("top_p must be in (0, 1].", "invalid_request_error")
    if form.n is not None and not (1 <= form.n <= 10):
        raise InvalidRequest("n must be in [1, 10].", "invalid_request_error")

    normalized_audio_url = (audio_url or "").strip() or None
    if normalized_audio_url is not None:
        url_path = urlsplit(normalized_audio_url).path
        derived_file_name = unquote(os.path.basename(url_path)) or None
        url_suffix = os.path.splitext(url_path)[1]
        suffix = url_suffix if re.fullmatch(r"\.[A-Za-z0-9]{1,8}", url_suffix) else ".opus"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            audio_path = tmp.name
        return AlignmentRequest(
            mode=mode,
            file_name=derived_file_name,
            prompt=prompt,
            response_format=form.response_format,
            language=form.language,
            temperature=form.temperature,
            top_p=form.top_p,
            n=form.n,
            audio_path=audio_path,
            audio_url=normalized_audio_url,
        )

    if audio is None:
        raise InvalidRequest(
            "The 'file' or 'audio_url' parameter is required.", "invalid_request_error"
        )

    suffix = os.path.splitext(file_name)[1] if file_name else ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(audio)
        audio_path = tmp.name

    return AlignmentRequest(
        mode=mode,
        file_name=file_name,
        prompt=prompt,
        response_format=form.response_format,
        language=form.language,
        temperature=form.temperature,
        top_p=form.top_p,
        n=form.n,
        audio_path=audio_path,
    )


def _optional_number(fields: dict[str, str], name: str, convert):
    """表单里的数字字段。缺省或空串视为未给；给了解析不了即按请求非法拒绝。"""
    raw = fields.get(name)
    if raw is None or raw == "":
        return None
    try:
        return convert(raw)
    except ValueError as error:
        raise InvalidRequest(f"'{name}' must be a number.", "invalid_request_error") from error


def _parse_multipart_form(content_type: str, body: bytes) -> tuple[dict[str, str], bytes | None, str | None]:
    """用 `python-multipart` 把 WS 提交体解成短字段与一个文件。

    只收名为 `file` 的文件部分；其余部分都按短字段收。返回
    `(fields, audio, file_name)`，没有文件时 `audio` 是 `None`。
    """
    media_type, parameters = parse_options_header(content_type)
    boundary = parameters.get(b"boundary")
    if media_type != b"multipart/form-data" or not boundary:
        raise InvalidRequest("WS 提交的 Content-Type 缺少 multipart boundary。", "invalid_request_error")

    fields: dict[str, str] = {}
    audio: bytes | None = None
    file_name: str | None = None

    header_name = bytearray()
    header_value = bytearray()
    part_headers: dict[bytes, bytes] = {}
    part_name = ""
    part_file_name: str | None = None
    part_data = bytearray()

    def on_part_begin() -> None:
        nonlocal part_headers, part_name, part_file_name, part_data
        part_headers = {}
        part_name = ""
        part_file_name = None
        part_data = bytearray()
        header_name.clear()
        header_value.clear()

    def on_header_field(data: bytes, start: int, end: int) -> None:
        header_name.extend(data[start:end])

    def on_header_value(data: bytes, start: int, end: int) -> None:
        header_value.extend(data[start:end])

    def on_header_end() -> None:
        part_headers[bytes(header_name).lower()] = bytes(header_value)
        header_name.clear()
        header_value.clear()

    def on_headers_finished() -> None:
        nonlocal part_name, part_file_name
        disposition, options = parse_options_header(part_headers.get(b"content-disposition"))
        if disposition != b"form-data":
            raise InvalidRequest("multipart 部分的 Content-Disposition 不是 form-data。", "invalid_request_error")
        name = options.get(b"name")
        if name is None:
            raise InvalidRequest("multipart 部分缺少 name。", "invalid_request_error")
        part_name = name.decode("utf-8")
        filename = options.get(b"filename")
        part_file_name = filename.decode("utf-8") if filename is not None else None

    def on_part_data(data: bytes, start: int, end: int) -> None:
        part_data.extend(data[start:end])

    def on_part_end() -> None:
        nonlocal audio, file_name
        if part_file_name is None:
            fields[part_name] = part_data.decode("utf-8")
            return
        if part_name != "file":
            return
        if audio is not None:
            raise InvalidRequest("multipart 里只能有一个 file 部分。", "invalid_request_error")
        audio = bytes(part_data)
        file_name = part_file_name

    parser = MultipartParser(boundary, callbacks={
        "on_part_begin": on_part_begin,
        "on_header_field": on_header_field,
        "on_header_value": on_header_value,
        "on_header_end": on_header_end,
        "on_headers_finished": on_headers_finished,
        "on_part_data": on_part_data,
        "on_part_end": on_part_end,
    })
    parser.write(body)
    parser.finalize()
    return fields, audio, file_name


def _multipart_submit(content_type: str, body: bytes) -> AlignmentRequest:
    """WS 提交的 multipart 体 → 与 HTTP 端点同一条请求裁决。

    字段还原成 `TranscriptionForm`，音频与文件名交给 `load_request`。故 WS 与 HTTP
    共用校验、临时文件与错误类型，不各写一套。
    """
    fields, audio, file_name = _parse_multipart_form(content_type, body)
    if "model" not in fields:
        raise InvalidRequest("The 'model' parameter is required.", "invalid_request_error")
    form = TranscriptionForm(
        model=fields["model"],
        prompt=fields.get("prompt", ""),
        response_format=fields.get("response_format", "json"),
        language=fields.get("language"),
        temperature=_optional_number(fields, "temperature", float),
        top_p=_optional_number(fields, "top_p", float),
        n=_optional_number(fields, "n", int),
    )
    submitted_url = (fields.get("audio_url") or "").strip()
    if submitted_url:
        return load_request(None, None, form, audio_url=submitted_url)
    if audio is None:
        raise InvalidRequest(
            "The 'file' or 'audio_url' parameter is required.", "invalid_request_error"
        )
    return load_request(audio, file_name, form)


_TASKS_EXECUTOR = executor.Executor(_TASKS, run_alignment_task, on_failure=_log_task_failure)
"""应用层执行器。两个服务只在注入的任务体上不同。"""


def _ws_download_chunks(path: Path):
    """WS 下载：本服务没有可下载的产物，一律拒绝。

    本服务的结果是文本，随 `query` 直接返回；上传的音频是 `NamedTemporaryFile`，
    任务结束即删，没有稳定的产物目录。

    早先这里按调用方给的路径直读文件，等于给公网入口开了一个任意文件读取 ——
    传 `/etc/passwd` 就跨出了服务边界。操作键保留（两个服务的操作集同形），
    实现一律抛错：没有合法路径可给的入口，就不该能读任何路径。
    """
    raise ValueError("本服务没有可下载的产物，结果随查询返回")


WS_OPERATIONS = ws_operations.build_operations(_TASKS_EXECUTOR, _ws_download_chunks, _multipart_submit)
"""WS 操作集。与 HTTP 端点共用同一个应用层执行器，不另写业务。"""

WS_ENDPOINT = ws_endpoint.WsEndpoint(WS_OPERATIONS)
"""WS 入口。挂在同一个应用上，跟随 HTTP 的 host 与 port。"""

app.router.add_websocket_route(ws_endpoint.PATH, WS_ENDPOINT.handle)


@app.post("/v1/audio/async/speech")
async def submit_alignment_task(
    task_id: str,
    file: UploadFile | None = File(default=None, description="要处理的音频文件（与 audio_url 二选一）"),
    audio_url: str = Form(default=None, description="音频下载链接（与 file 二选一；给出时优先从链接下载）"),
    model: str = Form(..., description="必须指定合法的 ASR、ASR+ForcedAligner 或 ForcedAligner 模型名称"),
    prompt: str = Form(default="", description="对齐模式(FA)必填，纯ASR模式选填/忽略"),
    response_format: str = Form(default="json", description="支持 json 或 verbose_json"),
    language: str = Form(default=None, description="语言"),
    temperature: float = Form(default=None, description="采样温度（0=贪心；>0 采样；仅纯ASR模式生效）"),
    top_p: float = Form(default=None, description="top-p 采样（可选；仅纯ASR模式生效）"),
    n: int = Form(default=None, description="一次返回 n 条候选（可选；仅纯ASR模式生效）"),
):
    """提交端点：落临时文件、建任务、立刻返回任务号，不等模型。

    端点只做三件事：解请求、调应用层、编响应。业务分支在 load_request 与任务体里。
    非法请求在进任务表之前就被拒，返回 400 与错误类型，调用方不必再轮询。
    `audio_url` 的下载在任务体里、进入 GPU 计算区之前完成。
    """
    final_task_id = (task_id or "").strip()
    if not final_task_id:
        return JSONResponse(
            status_code=400,
            content={"error": {"message": "task_id is required and must be non-empty", "type": "invalid_request_error"}},
        )

    form = TranscriptionForm(
        model=model,
        prompt=prompt,
        response_format=response_format,
        language=language,
        temperature=temperature,
        top_p=top_p,
        n=n,
    )
    submitted_url = (audio_url or "").strip()
    try:
        if submitted_url:
            request = load_request(None, None, form, audio_url=submitted_url)
        elif file is None:
            raise InvalidRequest(
                "The 'file' or 'audio_url' parameter is required.", "invalid_request_error"
            )
        else:
            audio = await file.read()
            request = load_request(audio, file.filename, form)
    except InvalidRequest as error:
        return _rejection_response(error, file.filename if file is not None else None)

    record = await _TASKS_EXECUTOR.submit(final_task_id, request)
    return {"task_id": record.task_id, "status": record.status}


@app.get("/v1/audio/async/status/{task_id}")
def check_alignment_status(task_id: str):
    """查询端点：按任务号返回状态与结果。

    success 时 result 是任务体编好的 JSON 文本；failed 时 error 首行是错误类型。
    未知任务号按 failed 回报，result 写明 Task not found。
    """
    return _TASKS.query(task_id).as_mapping()


if __name__ == "__main__":
    boot("进入 uvicorn.run | 模型加载完成后，`Uvicorn running on ...` 一行即真正启动")
    # log_level=info：保留 uvicorn 自己的 startup 行（Waiting for application startup /
    # Application startup complete / Uvicorn running on）——只有它能在端口 bind 成功后才打印，
    # 是"服务可接收请求"的唯一权威标记。warning 会把这几行连同启动期一起吞掉，表现为进程无反应。
    # 请求级日志仍由本文件的结构化日志承担，故关掉 uvicorn 的 access log。
    # ws_max_size=None：帧大小不设上限，与网络层「体是任意字节」的约定一致。
    # ws_ping_interval=None：服务端不主动心跳，心跳由客户端发起。
    uvicorn.run(
        app,
        host=SERVER_ENV.host,
        port=SERVER_ENV.port,
        log_level="info",
        access_log=False,
        ws_max_size=None,
        ws_ping_interval=None,
    )
