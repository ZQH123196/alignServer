"""全仓唯一的音频解码与 16kHz 单声道重采样入口。

原先 pipeline.py 写了三遍、cloud_hotword.py 写了一遍完全相同的
``soundfile.read -> torch -> mean(dim=1) -> resample(16000)`` 流程；
统一收在这里，避免解码口径分叉。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from runtime_observability import log_error

TARGET_SAMPLE_RATE = 16000


@dataclass
class DecodedAudio:
    """解码后的单声道 16kHz 波形。"""

    wav: object
    sample_rate: int
    duration_sec: float


def load_mono_16k(
    audio_path: str,
    req_id: str = "Unknown",
    *,
    on_read_error: Callable[[BaseException], None] | None = None,
) -> DecodedAudio:
    """读取音频、混为单声道、重采样到 16kHz，返回波形与时长。

    读取失败时抛原始异常；日志文案由调用方通过 ``on_read_error`` 保留各自上下文。
    """
    import soundfile as sf
    import torch

    try:
        audio_data, sample_rate = sf.read(audio_path)
    except Exception as err:
        if on_read_error is not None:
            on_read_error(err)
        else:
            log_error(f"阶段: 音频读取失败 | 详情: {err}", req_id=req_id)
        raise

    wav = torch.from_numpy(audio_data).float()
    if wav.dim() > 1:
        wav = wav.mean(dim=1)
    if sample_rate != TARGET_SAMPLE_RATE:
        import torchaudio.functional as F

        wav = F.resample(wav, sample_rate, TARGET_SAMPLE_RATE)
        sample_rate = TARGET_SAMPLE_RATE

    duration_sec = len(wav) / sample_rate
    return DecodedAudio(wav=wav, sample_rate=sample_rate, duration_sec=duration_sec)
