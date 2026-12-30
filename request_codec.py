"""请求编解码与裁决：模型白名单、表单、对齐请求与 multipart 解析。

本模块不依赖 torch、FastAPI 或任何模型权重，可独立于应用装配与进程启动导入。
HTTP 端点与 WS multipart 提交共用同一套 ``load_request`` 裁决与临时文件落盘。
"""

from __future__ import annotations

import os
import re
import tempfile
from dataclasses import dataclass
from urllib.parse import unquote, urlsplit

from python_multipart import MultipartParser
from python_multipart.multipart import parse_options_header

from cloud_language import resolve_language as resolve_cloud_language
from utils import normalize_multipart_line_endings, with_chapter_identity

MODE_ASR = "ASR"
MODE_FA_ONLY = "ForcedAligner"
MODE_CLOUD_HOTWORD = "CloudHotword"

ALIGN_MODE_VALUES = {
    "fa_only": MODE_FA_ONLY,
    "cloud_hotword": MODE_CLOUD_HOTWORD,
}

VALID_FA_ONLY_MODELS = [
    "Qwen/Qwen3-ForcedAligner-0.6B",
]
VALID_ASR_MODELS = [
    "Qwen/Qwen3-ASR-0.6B-hf",
    "Qwen3-ASR-0.6B-hf",
    "Qwen/Qwen3-ASR-0.6B",
    "Qwen3-ASR-0.6B",
]
VALID_CLOUD_HOTWORD_MODELS = [
    "qwen-audio-3.1-asr-flash-filetrans + Qwen3-ForcedAligner-0.6B",
]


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
    align_mode: str | None = None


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


class InvalidRequest(ValueError):
    """一次请求级确定性失败。携带对外错误类型与 HTTP 状态码。

    裁决失败与计算区里的失败都走它：两类都是同一份请求再跑一次也不会变的结果。

    `str()` 只给诊断正文，错误类型单独落在 `error_type` 上。任务体抛错前经
    `as_task_failure` 转一次，查询端点的 error 首码因此仍是请求级错误类型，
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


def normalize_audio_url(audio_url: str | None) -> str | None:
    """音频来源 URL 的归一化判空，供入口决定是否需要读取上传文件字节。

    真正的来源优先级与皆空拒收仍在 ``load_request`` 内统一裁决。
    """
    return (audio_url or "").strip() or None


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
    valid_models = (
        VALID_FA_ONLY_MODELS
        + VALID_ASR_MODELS
        + VALID_CLOUD_HOTWORD_MODELS
    )
    if model not in valid_models:
        raise InvalidRequest(f"Bad Request: Unsupported model '{model}'.", "invalid_request_error")

    if model in VALID_CLOUD_HOTWORD_MODELS:
        mode = MODE_CLOUD_HOTWORD
    elif model in VALID_FA_ONLY_MODELS:
        mode = MODE_FA_ONLY
    else:
        mode = MODE_ASR

    # 显式 align_mode 优先于按模型推断；缺省/空串保持旧请求的向后兼容。
    explicit_align_mode = (form.align_mode or "").strip().lower()
    if explicit_align_mode:
        if explicit_align_mode not in ALIGN_MODE_VALUES:
            raise InvalidRequest(
                f"Bad Request: Unsupported align_mode '{form.align_mode}'. "
                "Supported values are 'fa_only' and 'cloud_hotword'.",
                "invalid_request_error",
            )
        mode = ALIGN_MODE_VALUES[explicit_align_mode]
    is_cloud_hotword_mode = mode == MODE_CLOUD_HOTWORD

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

    normalized_audio_url = normalize_audio_url(audio_url)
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

    字段还原成 `TranscriptionForm`，音频与文件名交给 `load_request`。来源判空与
    `audio_url` 优先级只在 `load_request` 内裁决一处，WS 与 HTTP 不各写一套。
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
        align_mode=fields.get("align_mode"),
    )
    return load_request(audio, file_name, form, audio_url=fields.get("audio_url"))
