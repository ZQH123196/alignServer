"""FastAPI 应用装配：路由、任务表、执行器、WS 操作集与生命周期。

本模块不执行进程启动校验，也不在导入期加载模型或接管日志；所有重依赖通过
``pipeline_factory`` / ``cloud_pipeline_factory`` 在 lifespan 中装配，或由测试注入
轻量假实现。生产入口由 ``main.bootstrap()`` 完成校验后调用 ``create_app()``。
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
import time as _time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

import jieba
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, Response

import alignment_metrics
import audio_url
import async_logging
import executor
import observability_metrics
import runtime_observability
import task_store
import ws_endpoint
import ws_operations
from align_errors import AlignmentThresholdError, AudioDefectError
from fa_timestamp_validation import FaTimestampError
from gpu_scheduler import GpuExecutionGuard, map_pipeline_error
from request_codec import (
    AlignmentRequest,
    InvalidRequest,
    MODE_ASR,
    MODE_CLOUD_HOTWORD,
    MODE_FA_ONLY,
    TranscriptionForm,
    _multipart_submit,
    as_task_failure,
    load_request,
    normalize_audio_url,
)

DEFAULT_CONFIG = {
    "cpu_ratio": 0.7,
    "chunk_max_sec": 60,
    "vad_padding_sec": 0.3,
    "min_tail_sec": 30,         # 首尾 chunk 最短时长，过短则向前/后合并，避免残片让 FA 验证失效
    "language": "zh",
}


_COMMIT_ENV_NAMES = (
    "ALIGN_SERVER_COMMIT",
    "ALIGN_COMMIT",
    "BUILD_COMMIT",
    "GIT_COMMIT",
    "COMMIT_SHA",
    "SOURCE_COMMIT",
    "APP_COMMIT",
    "GIT_SHA",
    "GIT_COMMIT_SHA",
    "GITHUB_SHA",
    "CI_COMMIT_SHA",
    "BUILD_SHA",
    "APP_COMMIT_SHA",
    "ALIGNSERVER_COMMIT",
    "COMMIT",
)


def _resolve_build_commit() -> str:
    """运行时读取构建 commit；缺省稳定返回 ``unknown``。"""
    for name in _COMMIT_ENV_NAMES:
        value = (os.environ.get(name) or "").strip()
        if value:
            return value
    return "unknown"


def _metrics_common_labels(env) -> dict:
    """统一公共标签：项目、服务与实例。实例名缺省取主机名。"""
    instance = (os.environ.get("ALIGN_SERVER_INSTANCE") or "").strip()
    if not instance:
        try:
            instance = socket.gethostname() or "local"
        except Exception:
            instance = "local"
    return {"project": "alignServer", "service": "alignServer", "instance": instance}


def _default_pipeline_factory(config):
    from pipeline import LongAudioAlignPipeline

    return LongAudioAlignPipeline(config)


def _default_cloud_pipeline_factory(fa_model, fa_lock, config):
    from cloud_hotword import CloudHotwordAlignPipeline

    return CloudHotwordAlignPipeline(fa_model=fa_model, fa_lock=fa_lock, config=config)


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


class AppRuntime:
    """一个应用实例的全部可变状态，替代散落的模块级全局变量。"""

    def __init__(
        self,
        env,
        *,
        config: dict,
        registry: "runtime_observability.TaskProgressRegistry",
        pipeline_factory,
        cloud_pipeline_factory,
        hardware_receipt: str = "",
        audio_url_fetcher=None,
    ) -> None:
        self.env = env
        self.config = config
        self.registry = registry
        self.pipeline_factory = pipeline_factory
        self.cloud_pipeline_factory = cloud_pipeline_factory
        self.hardware_receipt = hardware_receipt
        self.audio_url_fetcher = audio_url_fetcher
        self.pipeline_instance = None
        self.cloud_pipeline_instance = None
        self.guard = GpuExecutionGuard(registry=registry)
        self.tasks = task_store.TaskStore()
        policy = getattr(env, "audio_url_policy", None)
        max_workers = getattr(
            policy,
            "max_workers",
            audio_url.DEFAULT_AUDIO_URL_MAX_WORKERS,
        )
        self.audio_url_executor = ThreadPoolExecutor(
            max_workers=max(1, int(max_workers)), thread_name_prefix="audio-url"
        )
        self.executor = executor.Executor(
            self.tasks, self.run_alignment_task, on_failure=self._log_task_failure
        )
        self.ws_operations = ws_operations.build_operations(
            self.executor,
            _ws_download_chunks,
            self._build_multipart_request,
        )
        self.ws_endpoint = ws_endpoint.WsEndpoint(self.ws_operations)
        self._log_boot_messages = None

    def bind_registry_providers(self) -> None:
        self.registry.bind_runtime_state(
            is_frozen=lambda: self.guard.is_frozen,
            capacity=lambda: self.guard.capacity,
        )

    def install_pipelines(self, pipeline_instance, cloud_pipeline_instance=None, *, capacity: int | None = None) -> None:
        """注入已加载（或测试用假）的 pipeline 实例，并按需初始化并发槽位。

        生产路径由 lifespan 在模型加载完成后调用；测试可直接注入轻量假实例。
        """
        self.pipeline_instance = pipeline_instance
        self.cloud_pipeline_instance = cloud_pipeline_instance or pipeline_instance
        if capacity is not None:
            self.guard.initialize_capacity(capacity)

    def ensure_request_supported(self, request: AlignmentRequest) -> None:
        """请求级依赖检查：cloud_hotword 需要运行时配置百炼 API Key。

        启动不再强制要求 Key；未配置时仅拒绝云端热词请求，本地纯 FA / 纯 ASR 仍可用。
        """
        if request.mode != MODE_CLOUD_HOTWORD:
            return
        key = (getattr(self.env, "dashscope_apikey", "") or "").strip()
        if not key:
            raise InvalidRequest(
                "缺少百炼 API Key：cloud_hotword 模式需要配置 dashscope_apikey 或 DASHSCOPE_API_KEY。",
                "invalid_request_error",
            )

    def _build_multipart_request(self, content_type: str, body: bytes) -> AlignmentRequest:
        """WS multipart 提交与 HTTP 共用同一套请求级策略检查。"""
        request = _multipart_submit(content_type, body)
        try:
            self.ensure_request_supported(request)
        except InvalidRequest:
            if os.path.exists(request.audio_path):
                os.remove(request.audio_path)
            raise
        return request

    def capabilities(self) -> dict:
        """只读能力清单：字段名是跨服务协议的一部分，不可随意增删。"""
        policy = getattr(self.env, "audio_url_policy", None)
        ttl = getattr(
            policy,
            "dns_cache_ttl_seconds",
            audio_url.DEFAULT_AUDIO_URL_DNS_CACHE_TTL_SECONDS,
        )
        max_workers = getattr(
            policy,
            "max_workers",
            audio_url.DEFAULT_AUDIO_URL_MAX_WORKERS,
        )
        allowed_origins = getattr(policy, "allowed_origins", ()) or ()
        allow_private_ips = bool(getattr(policy, "allow_private_ips", False))
        key = (getattr(self.env, "dashscope_apikey", "") or "").strip()
        return {
            "service": "alignServer",
            "commit": _resolve_build_commit(),
            "alignModes": ["url", "upload"],
            "dnsSingleFlightEnabled": True,
            "dnsCacheTtlSec": ttl,
            "audioUrlAllowedOriginsConfigured": bool(allowed_origins),
            "audioUrlAllowPrivateIps": allow_private_ips,
            "audioUrlMaxWorkers": int(max_workers),
            "cloudHotwordConfigured": bool(key),
        }

    def query_tasks(self, task_ids: list[str]) -> list[dict]:
        return [record.as_mapping() for record in self.tasks.query_many(task_ids)]

    def _log_task_failure(self, task_id: str, error: BaseException) -> None:
        runtime_observability.log_error(
            f"任务失败 | {type(error).__name__}: {error}",
            req_id=task_id,
        )

    def _resolve_audio_url_fetcher(self):
        return self.audio_url_fetcher or audio_url.fetch_audio_url

    async def _fetch_audio_url_to_temp(self, audio_url_value: str, audio_path: str) -> int:
        """在独立线程池里把 `audio_url` 下载到预留临时文件，策略拒绝统一转 `audio_url_error`。"""
        loop = asyncio.get_running_loop()
        fetcher = self._resolve_audio_url_fetcher()
        try:
            return await loop.run_in_executor(
                self.audio_url_executor,
                fetcher,
                audio_url_value,
                audio_path,
                self.env.audio_url_policy,
            )
        except audio_url.AudioUrlError as error:
            raise InvalidRequest(str(error), "audio_url_error") from error

    async def _run_pipeline(
        self, request: AlignmentRequest, req_id: str, prepared_cloud=None
    ) -> dict:
        """按模式调用 pipeline，返回结果。各模式的区别只在调用哪个方法。"""
        if request.mode == MODE_CLOUD_HOTWORD:
            if prepared_cloud is not None:
                return await run_in_threadpool(
                    self.cloud_pipeline_instance.process_prepared_audio,
                    prepared_cloud,
                    audio_path=request.audio_path,
                    req_id=req_id,
                )
            return await run_in_threadpool(
                self.cloud_pipeline_instance.process_audio,
                audio_path=request.audio_path,
                reference_text=request.prompt,
                language_code=request.language,
                req_id=req_id,
            )
        if request.mode == MODE_FA_ONLY:
            return await run_in_threadpool(
                self.pipeline_instance.process_audio_fa_only,
                audio_path=request.audio_path,
                reference_text=request.prompt,
                language_code=request.language,
                req_id=req_id,
            )

        from asr_batch_scheduler import build_sampling_params

        sampling_params = build_sampling_params(
            self.pipeline_instance.asr_model,
            temperature=request.temperature,
            top_p=request.top_p,
            n=request.n,
        )
        if sampling_params is not None:
            runtime_observability.log_info(
                f"🎛️ 采样参数 | temperature={sampling_params.temperature}, "
                f"top_p={sampling_params.top_p}, n={sampling_params.n}",
                req_id=req_id,
            )
        return await run_in_threadpool(
            self.pipeline_instance.process_audio_asr_only,
            audio_path=request.audio_path,
            language_code=request.language,
            req_id=req_id,
            sampling_params=sampling_params,
        )

    async def run_alignment_task(self, task_id: str, request: AlignmentRequest) -> str:
        """任务体：下载 audio_url（不占槽位）后在守卫下调用 pipeline，返回响应体。"""
        req_id = str(uuid.uuid4())[:8]
        registered_at = self.registry.register(req_id, request.file_name, request.mode)

        def log_line(message: str, level: str = "info") -> None:
            writer = {
                "info": runtime_observability.log_info,
                "warn": runtime_observability.log_warn,
                "error": runtime_observability.log_error,
            }[level]
            writer(message, req_id=req_id)

        log_line(
            f"📥 接收请求 | 模式: {request.mode} | 文件: {request.file_name or '(未命名)'} | "
            f"任务号: {task_id} | 排在 {self.registry.count_earlier_requests(req_id)} 个之后 | "
            f"{self.registry.snapshot()}"
        )

        try:
            self.ensure_request_supported(request)
            if request.audio_url is not None:
                log_line(f"⬇️ 拉取 audio_url | {audio_url.redact_url_for_log(request.audio_url)}")
                try:
                    await self._fetch_audio_url_to_temp(request.audio_url, request.audio_path)
                except InvalidRequest as error:
                    log_line(
                        f"⛔ audio_url 拉取失败 | {audio_url.redact_url_queries(str(error))}",
                        "error",
                    )
                    raise
                log_line(f"✅ audio_url 拉取完成 | 文件: {request.file_name or '(未命名)'}")

            prepared_cloud = None
            cloud_pipeline = self.cloud_pipeline_instance
            can_split_cloud = (
                request.mode == MODE_CLOUD_HOTWORD
                and callable(getattr(cloud_pipeline, "prepare_audio", None))
                and callable(getattr(cloud_pipeline, "process_prepared_audio", None))
            )
            if can_split_cloud:
                log_line("☁️ 云端热词准备阶段（OSS 上传 / 云端 ASR 轮询，不占 GPU 槽位）")
                try:
                    prepared_cloud = await run_in_threadpool(
                        cloud_pipeline.prepare_audio,
                        audio_path=request.audio_path,
                        reference_text=request.prompt,
                        language_code=request.language,
                        req_id=req_id,
                    )
                except InvalidRequest:
                    raise
                except Exception as error:
                    log_line(
                        f"⛔ 云端热词准备阶段失败 | {type(error).__name__}: {error}",
                        "error",
                    )
                    raise map_pipeline_error(error, request.file_name) from error
                log_line("✅ 云端热词准备阶段完成")

            async def _work():
                return await self._run_pipeline(request, req_id, prepared_cloud=prepared_cloud)

            result = await self.guard.execute(
                req_id,
                _work,
                log_line,
                enqueued_at=registered_at,
                file_name=request.file_name,
                mode=request.mode,
            )
            return json.dumps(request.result_payload(result), ensure_ascii=False)
        except InvalidRequest as error:
            raise as_task_failure(error, request.file_name) from error
        finally:
            self.registry.log_if_still_waiting(req_id, request.file_name)
            self.registry.unregister(req_id)
            if os.path.exists(request.audio_path):
                os.remove(request.audio_path)


def _ws_download_chunks(path: Path):
    """WS 下载：本服务没有可下载的产物，一律拒绝。"""
    raise ValueError("本服务没有可下载的产物，结果随查询返回")


def create_app(
    env,
    *,
    config: dict | None = None,
    pipeline_factory=None,
    cloud_pipeline_factory=None,
    hardware_receipt: str = "",
    registry: "runtime_observability.TaskProgressRegistry | None" = None,
    audio_url_fetcher=None,
    lifespan_enabled: bool = True,
) -> FastAPI:
    """装配并返回 FastAPI 应用。同进程测试可注入轻量假 pipeline 工厂。"""
    runtime = AppRuntime(
        env,
        config=dict(DEFAULT_CONFIG if config is None else config),
        registry=registry or runtime_observability.TASK_REGISTRY,
        pipeline_factory=pipeline_factory or _default_pipeline_factory,
        cloud_pipeline_factory=cloud_pipeline_factory or _default_cloud_pipeline_factory,
        hardware_receipt=hardware_receipt,
        audio_url_fetcher=audio_url_fetcher,
    )
    runtime.bind_registry_providers()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if not lifespan_enabled:
            yield
            return
        runtime_observability.log_info("服务初始化中...")
        runtime_observability.log_block(
            ["启动配置"]
            + runtime.env.describe()
            + ([hardware_receipt] if hardware_receipt else [])
        )
        runtime_observability.boot("正在加载分词词典（jieba）...")
        jieba_at = _time.time()
        jieba.initialize()
        runtime_observability.log_info(f"分词词典加载完成 | 耗时 {_time.time() - jieba_at:.1f}s")
        runtime_observability.boot(
            "正在加载本地模型权重（Silero VAD + Qwen3-ASR + ForcedAligner，静默阶段）..."
        )
        load_at = _time.time()
        runtime.pipeline_instance = runtime.pipeline_factory(runtime.config)
        runtime_observability.log_info(f"本地模型加载完成 | 耗时 {_time.time() - load_at:.1f}s")
        runtime.cloud_pipeline_instance = runtime.cloud_pipeline_factory(
            getattr(runtime.pipeline_instance, "fa_model", None),
            getattr(runtime.pipeline_instance, "fa_lock", None),
            runtime.config,
        )
        runtime.bind_registry_providers()

        ready_device, ready_concurrency, concurrency_basis = runtime.guard.initialize_from_hardware(
            runtime.pipeline_instance, runtime.config
        )
        runtime.bind_registry_providers()
        runtime_observability.log_block([
            f"🚀 模型与并发初始化完成 | {ready_device}",
            f"并行上限 : {ready_concurrency}（取较小值：{concurrency_basis}）",
            f"日志文件 : {async_logging.file_path()}",
            f"监听地址 : http://{runtime.env.host}:{runtime.env.port}（本机访问用 127.0.0.1）",
        ])
        runtime_observability.log_info(
            "下方出现 uvicorn 的 `Uvicorn running on ...` 行即为真正启动完成，可接收请求"
        )
        try:
            yield
        finally:
            runtime.audio_url_executor.shutdown(wait=False, cancel_futures=True)
            runtime_observability.log_info(
                f"服务正在关闭，清理资源 | {runtime.registry.snapshot()}"
            )

    app = FastAPI(lifespan=lifespan, title="Long Audio Aligner API")
    app.state.runtime = runtime
    app.router.add_websocket_route(ws_endpoint.PATH, runtime.ws_endpoint.handle)

    @app.post("/v1/audio/async/speech")
    async def submit_alignment_task(
        task_id: str,
        file: UploadFile | None = File(default=None, description="要处理的音频文件（与 audio_url 二选一）"),
        audio_url: str = Form(default=None, description="音频下载链接（与 file 二选一；给出时优先从链接下载）"),
        model: str = Form(..., description="必须指定合法的 ASR、ForcedAligner 或云端热词模型名称"),
        align_mode: str = Form(
            default=None,
            description="显式对齐模式：fa_only 或 cloud_hotword；缺省按 model 推断",
        ),
        prompt: str = Form(default="", description="对齐模式(FA)必填，纯ASR模式选填/忽略"),
        response_format: str = Form(default="json", description="支持 json 或 verbose_json"),
        language: str = Form(default=None, description="语言"),
        temperature: float = Form(default=None, description="采样温度（0=贪心；>0 采样；仅纯ASR模式生效）"),
        top_p: float = Form(default=None, description="top_p 采样（可选；仅纯ASR模式生效）"),
        n: int = Form(default=None, description="一次返回 n 条候选（可选；仅纯ASR模式生效）"),
    ):
        """提交端点：落临时文件、建任务、立刻返回任务号，不等模型。"""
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
            align_mode=align_mode,
        )
        submitted_url = normalize_audio_url(audio_url)
        audio = None
        file_name = file.filename if file is not None else None
        try:
            if submitted_url is None and file is not None:
                audio = await file.read()
            request = load_request(audio, file_name, form, audio_url=submitted_url)
            try:
                runtime.ensure_request_supported(request)
            except InvalidRequest:
                if os.path.exists(request.audio_path):
                    os.remove(request.audio_path)
                raise
        except InvalidRequest as error:
            return _rejection_response(error, file_name)

        record = await runtime.executor.submit(final_task_id, request)
        return {"task_id": record.task_id, "status": record.status}

    @app.get("/v1/capabilities")
    def capabilities():
        """只读能力清单，供协调层/客户端按当前服务能力分派请求。"""
        return runtime.capabilities()

    @app.post("/v1/audio/async/status/batch")
    def batch_check_alignment_status(body: dict):
        """批量查询：任务号在请求体里，返回顺序与请求一致。"""
        task_ids = (body or {}).get("task_ids", [])
        if not isinstance(task_ids, list):
            raise HTTPException(status_code=400, detail="task_ids must be a list")
        if len(task_ids) == 0:
            return {"results": []}
        return {"results": runtime.query_tasks(task_ids)}

    @app.get("/v1/audio/async/status/{task_id}")
    def check_alignment_status(task_id: str):
        """查询端点：按任务号返回状态与结果。"""
        return runtime.tasks.query(task_id).as_mapping()

    @app.get("/metrics")
    def metrics():
        """只读 Prometheus 文本指标；采集异常时降级为 200，不拖累业务。"""
        try:
            text = observability_metrics.collect_prometheus(
                registry=runtime.registry,
                fallback_provider=alignment_metrics.fallback_counts,
                labels=_metrics_common_labels(runtime.env),
            )
        except Exception:
            text = observability_metrics.render_degraded_metrics()
        return Response(
            content=text,
            media_type="text/plain; version=0.0.4; charset=utf-8",
            headers={"Cache-Control": "no-store"},
        )

    return app


def build_app(
    env,
    *,
    config: dict | None = None,
    pipeline_factory=None,
    cloud_pipeline_factory=None,
    hardware_receipt: str = "",
    registry: "runtime_observability.TaskProgressRegistry | None" = None,
    audio_url_fetcher=None,
    lifespan_enabled: bool = True,
) -> FastAPI:
    """``create_app`` 的可读别名，供测试与装配层统一调用。"""
    return create_app(
        env,
        config=config,
        pipeline_factory=pipeline_factory,
        cloud_pipeline_factory=cloud_pipeline_factory,
        hardware_receipt=hardware_receipt,
        registry=registry,
        audio_url_fetcher=audio_url_fetcher,
        lifespan_enabled=lifespan_enabled,
    )
