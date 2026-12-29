"""alignServer 生产启动入口。

导入本模块不再产生进程级副作用；三层启动校验、日志接管与模型装配只在
``bootstrap()``（生产由 ``start_alignServer.sh`` 执行 ``pm2 start main.py`` 触发）中进行。
"""

from __future__ import annotations

import os
import sys

_BOOT_MESSAGES_DONE = False


def _configure_stdout() -> None:
    # stdout 一旦被重定向到管道/文件（nohup、tee），Python 默认块缓冲：日志攒到 8KB 才出现，
    # 启动阶段整体不可见。强制行缓冲让每一行即时落终端。
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
        sys.stderr.reconfigure(line_buffering=True)


def run_startup_checks(
    *,
    env_loader=None,
    lockfile_checker=None,
    device_checker=None,
    websockets_check=None,
):
    """三层启动校验（配置 / 依赖锁 / 硬件），返回 (server_env, hardware_receipt)。

    校验失败抛 ``env_config.StartupConfigError``，不自行退出；退出决策留在 bootstrap。
    """
    from env_config import (
        check_device_capability,
        check_lockfile,
        load_server_env,
    )

    env_loader = env_loader or load_server_env
    lockfile_checker = lockfile_checker or check_lockfile
    device_checker = device_checker or check_device_capability

    server_env = env_loader()
    startup_problems: list[str] = []
    lockfile_checker(startup_problems)
    try:
        if websockets_check is not None:
            websockets_check()
        else:
            import websockets  # noqa: F401  只用于确认依赖在位
    except ModuleNotFoundError:
        # WS 入口是长期接口，缺依赖时宁可启动失败，也不留「服务起来了但 WS 不可用」。
        startup_problems.append(
            "缺少 websockets 依赖，WS 入口无法提供；请执行 `uv sync --frozen`"
        )
    hardware_receipt = device_checker(server_env.device, startup_problems)
    if startup_problems:
        from env_config import StartupConfigError

        raise StartupConfigError(startup_problems)
    return server_env, hardware_receipt


def bootstrap(
    *,
    env_loader=None,
    lockfile_checker=None,
    device_checker=None,
    websockets_check=None,
    log_path_installer=None,
    pipeline_import=None,
    cloud_hotword_import=None,
    create_app_factory=None,
):
    """执行生产启动链：环境校验 → 日志接管 → 业务模块导入 → 应用装配。

    校验任一层失败都打印 FATAL 块并以 exit code 1 退出，与改造前一致。
    参数仅用于测试注入轻量替身，生产启动全部使用默认实现。
    """
    global _BOOT_MESSAGES_DONE
    _configure_stdout()

    from env_config import StartupConfigError
    from runtime_observability import (
        boot,
        install_async_logging,
        log_block,
        start_boot_clock,
    )

    start_boot_clock()
    boot("进程已启动 | 正在导入 torch / numpy / fastapi / uvicorn（静默阶段）...")

    # libgomp（torch 自带的 OpenMP 运行库）在 .so 被 dlopen 时读一次 OMP_NUM_THREADS，
    # 要求正整数。系统镜像注入的 0 是无效值，libgomp 报错并回退到宿主机核数。
    # 在 import torch 之前覆盖成容器配额。
    from utils import get_container_cpu_count

    os.environ["OMP_NUM_THREADS"] = str(get_container_cpu_count())
    os.environ["MKL_NUM_THREADS"] = str(get_container_cpu_count())

    import transformers

    transformers.logging.set_verbosity_error()
    # set_verbosity_error() 连带关掉权重加载进度条，静默只能靠阶段日志兜住。
    boot("依赖导入完成 | 校验启动配置...")

    log_path_installer = log_path_installer or install_async_logging

    try:
        server_env, hardware_receipt = run_startup_checks(
            env_loader=env_loader,
            lockfile_checker=lockfile_checker,
            device_checker=device_checker,
            websockets_check=websockets_check,
        )
    except StartupConfigError as config_error:
        log_block(["启动检查未通过，服务拒绝启动"] + config_error.problems, level="FATAL")
        sys.exit(1)

    # 校验通过才知道日志文件路径，此时才接管输出。此后的每一行都会同时进文件。
    log_path_installer(server_env.logging_file)
    boot(
        f"启动检查通过 | 目标监听 {server_env.host}:{server_env.port} | "
        "导入对齐 pipeline（静默阶段）..."
    )

    if pipeline_import is None:
        from pipeline import (  # noqa: F401
            LongAudioAlignPipeline,
            AlignmentThresholdError,
            build_sampling_params,
        )
    if cloud_hotword_import is None:
        from cloud_hotword import (  # noqa: F401
            CloudHotwordAlignPipeline,
            AudioDefectError,
            resolve_language as resolve_cloud_language,
        )
    from fa_timestamp_validation import FaTimestampError  # noqa: F401

    boot("业务模块导入完成 | 组装 FastAPI 应用")

    if create_app_factory is None:
        from app_factory import create_app as create_app_factory

    app = create_app_factory(server_env, hardware_receipt=hardware_receipt)
    _BOOT_MESSAGES_DONE = True
    return server_env, app, hardware_receipt


def main() -> None:
    server_env, app, _ = bootstrap()
    from runtime_observability import boot
    import uvicorn

    boot("进入 uvicorn.run | 模型加载完成后，`Uvicorn running on ...` 一行即真正启动")
    # log_level=info：保留 uvicorn 自己的 startup 行，它是"服务可接收请求"的唯一权威标记。
    # 请求级日志由结构化日志承担，故关掉 access log。
    # ws_max_size=None：帧大小不设上限；ws_ping_interval=None：服务端不主动心跳。
    uvicorn.run(
        app,
        host=server_env.host,
        port=server_env.port,
        log_level="info",
        access_log=False,
        ws_max_size=None,
        ws_ping_interval=None,
    )


if __name__ == "__main__":
    main()


# 兼容导出：旧调用方与外部脚本可继续从 main 读取这些符号，但它们不再承担启动副作用。
def __getattr__(name: str):
    if name in {
        "load_request",
        "TranscriptionForm",
        "AlignmentRequest",
        "InvalidRequest",
        "VALID_ALIGNMENT_MODELS",
        "VALID_FA_ONLY_MODELS",
        "VALID_ASR_MODELS",
        "VALID_CLOUD_HOTWORD_MODELS",
        "MODE_ASR",
        "MODE_ALIGN",
        "MODE_FA_ONLY",
        "MODE_CLOUD_HOTWORD",
        "normalize_audio_url",
        "as_task_failure",
    }:
        import request_codec

        return getattr(request_codec, name)
    if name in {"_parse_multipart_form", "_multipart_submit", "_optional_number"}:
        import request_codec

        return getattr(request_codec, name)
    if name in {
        "create_app",
        "build_app",
        "AppRuntime",
        "DEFAULT_CONFIG",
        "_rejection_response",
        "_ws_download_chunks",
    }:
        import app_factory

        return getattr(app_factory, name)
    if name in {
        "GpuExecutionGuard",
        "map_pipeline_error",
        "oom_retry_backoff_seconds",
        "OOM_RETRY_BACKOFF_BASE_SECONDS",
        "OOM_RETRY_BACKOFF_CAP_SECONDS",
    }:
        import gpu_scheduler

        return getattr(gpu_scheduler, name)
    if name in {
        "log",
        "log_info",
        "log_warn",
        "log_error",
        "log_fatal",
        "log_block",
        "boot",
        "install_async_logging",
        "register",
        "mark_running",
        "mark_done",
        "mark_failed",
        "reset_for_retry",
        "unregister",
        "note_audio_file",
        "task_queue_snapshot",
        "TASK_REGISTRY",
    }:
        import runtime_observability

        return getattr(runtime_observability, name)
    raise AttributeError(name)
