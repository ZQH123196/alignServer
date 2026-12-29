"""ASR 动态批处理调度与采样参数构造。

独立成模块后可不加载 Silero VAD、Epitran 或完整 pipeline 栈，
用假模型在无 GPU 环境直接单测动态攒批、按采样签名分桶、背压分批与异常传播。
"""

from __future__ import annotations

import threading

from qwen_asr import Qwen3ASRModel


class AsrBatchScheduler:
    """
    ASR 单实例动态批处理调度器。

    背景：Qwen3ASRModel.generate() 非线程安全（HF generate 维护实例级 position_ids /
    KV cache / generation_config 状态），多线程并发调用同一实例必崩（见
    modeling_qwen3_asr.py:1227 `position_ids.add(delta)` 的 batch 维度串台）。
    Qwen3-ASR 的 transcribe() 本身就是 batch 接口（内部 padding=True + 自动切分 +
    按 orig_index 合并），单线程调用 + 大 batch 即可吃满 GPU，无需多实例。

    工作机制：
      - submit(): 多个并发请求把 audios 列表丢进 pending 池后阻塞等待结果
      - worker: 单线程，等 max_wait_ms 攒批 -> 拼成一次 transcribe 调用 ->
        按长度切回 -> 唤醒各请求
      - max_batch_size: 每次 flush 最多取多少个 audio（沿用模型 max_inference_batch_size=32）
      - max_pending_chunks: pending 池软上限，防内存爆（背压，Fail-Fast 抛错）

    独立性保证：transcribe 内部 padding 用静音零值 + attention_mask 屏蔽，batch 内
    各样本 attention/KV cache/generate 严格 per-sample 隔离，结果与单独调用数学等价。
    """

    def __init__(self, asr_model, max_batch_size=32, max_wait_ms=50, max_pending_chunks=256):
        self.asr_model = asr_model
        self.max_batch_size = int(max_batch_size)
        self.max_wait_ms = int(max_wait_ms)
        self.max_pending_chunks = int(max_pending_chunks)

        self._pending = []
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._worker = threading.Thread(target=self._flush_loop, name="AsrBatchScheduler", daemon=True)
        self._worker.start()

    def submit(self, audios, language, req_id="Unknown", sampling_params=None):
        """提交本请求的所有 audio chunks（带采样参数），阻塞直到结果返回。

        sampling_params：可选 vLLM SamplingParams（「生成定调文本（calibration）」温度采样用）；
        None = 贪心解码。flush 时按采样签名分组，贪心请求不与采样请求混批。
        超过 max_pending_chunks 时分批排队（等前一批消化完再提交下一批），不拒绝。
        """
        if not audios:
            return []

        results = [None] * len(audios)
        offset = 0
        while offset < len(audios):
            batch = audios[offset:offset + self.max_pending_chunks]
            batch_results = self._submit_batch(batch, language, req_id, sampling_params)
            results[offset:offset + len(batch)] = batch_results
            offset += len(batch)
        return results

    def _submit_batch(self, audios, language, req_id="Unknown", sampling_params=None):
        """提交一批 audios（不超过 max_pending_chunks），阻塞等待结果。"""
        if not audios:
            return []

        count = len(audios)
        event = threading.Event()
        holder = [None]

        with self._lock:
            self._pending.append((audios, language, sampling_params, holder, event, count))
            self._cv.notify()

        event.wait()

        result = holder[0]
        if isinstance(result, Exception):
            raise result
        return result

    @staticmethod
    def _sampling_signature(sampling_params):
        """采样参数签名：贪心请求与不同采样参数的请求不得混批。"""
        if sampling_params is None:
            return "greedy"
        return (sampling_params.temperature, sampling_params.top_p, sampling_params.n)

    def _flush_loop(self):
        """单线程 worker：攒批 -> 按采样参数分组 -> 调用 transcribe -> 切分结果 -> 唤醒等待者。"""
        while True:
            with self._cv:
                while not self._pending:
                    self._cv.wait()
                self._cv.wait(timeout=self.max_wait_ms / 1000.0)

                buckets = {}
                remaining = []
                for item in self._pending:
                    audios, lang, sampling, holder, event, count = item
                    key = self._sampling_signature(sampling)
                    bucket = buckets.get(key)
                    if bucket is None:
                        bucket = {"sampling": sampling, "items": [], "taken": 0}
                        buckets[key] = bucket
                    if bucket["taken"] == 0 or bucket["taken"] + count <= self.max_batch_size:
                        bucket["items"].append(item)
                        bucket["taken"] += count
                    else:
                        remaining.append(item)
                self._pending = remaining

            if not buckets:
                continue

            for bucket in buckets.values():
                batch = bucket["items"]
                all_audios = []
                all_langs = []
                for audios, lang, _, _, _, count in batch:
                    all_audios.extend(audios)
                    all_langs.extend([lang] * count)

                try:
                    results = self.asr_model.transcribe(
                        audio=all_audios,
                        language=all_langs,
                        sampling_params=bucket["sampling"],
                    )
                except Exception as err:
                    for _, _, _, holder, event, _ in batch:
                        holder[0] = err
                        event.set()
                    continue

                i = 0
                for _, _, _, holder, event, count in batch:
                    holder[0] = results[i:i + count]
                    event.set()
                    i += count


class Qwen3ASRSamplingModel(Qwen3ASRModel):
    """支持 per-call 解码参数的 Qwen3-ASR 包装。

    背景：qwen_asr v0.0.6 的 transcribe() 不暴露解码参数，vLLM SamplingParams
    在 from_pretrained() 时写死 temperature=0.0（贪心）。「生成定调文本（calibration）」
    需要温度采样产生多样候选做共识投票；对齐模式必须保持贪心。
    AsrBatchScheduler 保证单线程调用 generate()（见其类文档），因此临时替换
    sampling_params 是安全的。
    """

    def transcribe(
        self,
        audio,
        context="",
        language=None,
        return_time_stamps=False,
        sampling_params=None,
    ):
        if sampling_params is None:
            return super().transcribe(audio, context, language, return_time_stamps)
        prev = self.sampling_params
        self.sampling_params = sampling_params
        try:
            return super().transcribe(audio, context, language, return_time_stamps)
        finally:
            self.sampling_params = prev


def build_sampling_params(asr_model, temperature=None, top_p=None, n=None):
    """构造 vLLM SamplingParams；任一解码参数给定才构造，全 None 返回 None（贪心）。

    max_tokens 沿用模型初始化时的采样参数，避免新参数覆盖生成长度限制。
    """
    if temperature is None and top_p is None and n is None:
        return None
    from vllm import SamplingParams

    base = getattr(asr_model, "sampling_params", None)
    kwargs = {}
    if temperature is not None:
        kwargs["temperature"] = temperature
    if top_p is not None:
        kwargs["top_p"] = top_p
    if n is not None:
        kwargs["n"] = n
    max_tokens = getattr(base, "max_tokens", None)
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    return SamplingParams(**kwargs)
