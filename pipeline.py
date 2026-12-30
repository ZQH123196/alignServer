"""本地对齐 pipeline：加载 VAD / ASR / FA 并提供纯 FA 与纯 ASR 入口。

历史 ASR+FA 寻路分支已下线；纯 FA 由独立运行器 `fa_only_runner.FaOnlyRunner`
承担，本模块只保留模型装配、纯 ASR 的 VAD 分段入口和纯 FA 门面。
"""

import os
import time
import threading

import torch
from qwen_asr import Qwen3ForcedAligner
from env_config import server_env
from utils import get_container_cpu_count
from silero_vad import load_silero_vad, get_speech_timestamps
from align_errors import AlignmentThresholdError
from asr_batch_scheduler import (
    AsrBatchScheduler,
    Qwen3ASRSamplingModel,
    build_sampling_params,
)
from audio_loader import load_mono_16k
from fa_only_runner import FaOnlyRunner
from runtime_observability import log_error, log_block


class LongAudioAlignPipeline:
    def __init__(self, config, audio_loader=load_mono_16k):
        self.config = config
        self._audio_loader = audio_loader
        # DEVICE / 模型路径已在启动期校验完毕，这里只取校验后的结果，不再读环境变量
        self.device = server_env().device
        
        # 并发模型说明（Qwen3-ASR/FA 实测非线程安全，见 AsrBatchScheduler 文档）：
        #   - VAD: silero-vad 内部维护 LSTM 隐状态 -> vad_lock 串行
        #   - FA:  generate() 非线程安全 -> fa_lock 串行（FA 非吞吐主路径）
        #   - ASR: generate() 非线程安全 -> AsrBatchScheduler 单线程 worker 动态批处理
        #          （单实例 + 大 batch 吃满 GPU，跨请求合并，无并发污染）
        self.vad_lock = threading.Lock()
        self.fa_lock = threading.Lock()
        model_kwargs = {"device_map": self.device}
        
        is_gpu_mode = "cuda" in str(self.device).lower() or (self.device != "cpu" and torch.cuda.is_available())
        
        if is_gpu_mode:
            if torch.cuda.is_available() and torch.cuda.is_bf16_supported(): 
                self.dtype = torch.bfloat16
            else: 
                self.dtype = torch.float16
                
            try:
                import flash_attn
                model_kwargs["attn_implementation"] = "flash_attention_2"
                print(f"  GPU 模式 | dtype={self.dtype} | Flash Attention 2")
            except ImportError:
                model_kwargs["attn_implementation"] = "sdpa"
                print(f"  GPU 模式 | dtype={self.dtype} | SDPA")
        else:
            self.dtype = torch.float32
            # CPU 分支与 GPU 分支同口径：按 cpu_ratio 分配 intra-op 线程数。
            # 原先这里写死单线程，理由是把 GPU 侧「generate() 非线程安全，故调度器
            # 单线程 worker」的结论照搬了过来——那是调度器的约束，不是算子的约束。
            # FA 一次前向的 5000 类输出头与 28 层 FFN 是纯算力负载，单线程直接浪费核数。
            print(f"  CPU 模式 | dtype=float32")

        # 算子线程数只在这里算一次，两个分支共用，避免口径分叉。
        total_cores = get_container_cpu_count()
        cpu_ratio = config["cpu_ratio"]
        allocated_cores = max(1, int(total_cores * cpu_ratio))
        torch.set_num_threads(allocated_cores)
        print(f"  算子线程 | {allocated_cores}/{total_cores} (cpu_ratio={cpu_ratio})")

        model_kwargs["torch_dtype"] = self.dtype
        asr_path = server_env().asr_model_path
        fa_path = server_env().fa_model_path

        print(f"  设备: {self.device} | ASR: {asr_path} | FA: {fa_path}")

        self.vad_model = load_silero_vad() 
        self.get_speech_timestamps = get_speech_timestamps
        self.asr_model = Qwen3ASRSamplingModel.from_pretrained(asr_path, **model_kwargs)
        # Qwen3-ForcedAligner 边缘情况：FA 是强制对齐器，不做文本识别。
        # fa_res.text 永远是输入文本的回声；输入过量/不匹配音频的文本时，
        # FA 仍会给所有词分配时间戳（伪插值），结果毫无价值。
        # 实测：在原音频文本前后各加一段非音频文本，FA 仍输出全部文本并给时间戳。
        # 因此不能用 fa_res.text 做相似度判定，只能靠上游分割保证 ground_truth 长度合理。
        self.fa_model = Qwen3ForcedAligner.from_pretrained(fa_path, **model_kwargs)
        
        # ASR 动态批处理调度器：单线程串行调用 generate()（消除并发污染），
        # 跨请求合并 chunks 攒大 batch 提 GPU 利用率。max_batch_size 沿用模型默认 32。
        self.asr_scheduler = AsrBatchScheduler(
            asr_model=self.asr_model,
            max_batch_size=self.asr_model.max_inference_batch_size if self.asr_model.max_inference_batch_size > 0 else 32,
            max_wait_ms=config.get("asr_batch_wait_ms", 50),
            max_pending_chunks=config.get("asr_max_pending_chunks", 512),
        )
        
        self.fa_only_runner = FaOnlyRunner(
            fa_model=self.fa_model,
            fa_lock=self.fa_lock,
            config=config,
            audio_loader=audio_loader,
        )
        print("  模型加载完成")

    def _group_vad_timestamps(self, timestamps, total_audio_duration, max_sec=None):
        if not timestamps: return []
        if max_sec is None: max_sec = self.config["chunk_max_sec"]

        # FA (Qwen3-ForcedAligner-0.6B) 单次对齐上限 5 分钟，留 30s 保险余量
        FA_MAX_SEC = 270

        chunks = []
        current_chunk = []
        start_time = 0

        for ts in timestamps:
            if not current_chunk:
                current_chunk.append(ts)
                start_time = ts['start']
                continue

            potential_end_time = ts['end']
            duration = potential_end_time - start_time

            if duration > max_sec:
                chunks.append({'start': current_chunk[0]['start'], 'end': current_chunk[-1]['end']})
                current_chunk = [ts]
                start_time = ts['start']
            else:
                current_chunk.append(ts)

        if current_chunk:
            chunks.append({'start': current_chunk[0]['start'], 'end': current_chunk[-1]['end']})

        # 首尾优先足量：过短则合并，避免残片让 FA 验证失效
        # 整个 pipeline 假设每 chunk 能承载足够文本；首尾时间戳最关键，必须足量
        min_edge_sec = self.config.get("min_tail_sec", 30)

        def _try_split_at_boundary(c_left, c_right):
            """合并会超 FA_MAX_SEC 时，按 speech 边界把两 chunk 时长均分。"""
            split_point = (c_left['start'] + c_right['end']) / 2.0
            ts_starts = [t['start'] for t in timestamps
                         if c_left['start'] < t['start'] < c_right['end']]
            if not ts_starts:
                return None
            closest = min(ts_starts, key=lambda t: abs(t - split_point))
            if c_left['start'] < closest < c_right['end']:
                left_dur = closest - c_left['start']
                right_dur = c_right['end'] - closest
                # 均分后两侧都得满足 min_edge_sec 且不超 FA_MAX_SEC
                if left_dur >= min_edge_sec and right_dur >= min_edge_sec \
                   and left_dur <= FA_MAX_SEC and right_dur <= FA_MAX_SEC:
                    return {'start': c_left['start'], 'end': closest}
            return None

        # 尾 chunk：过短则与前一 chunk 合并或均分
        while len(chunks) >= 2 and (chunks[-1]['end'] - chunks[-1]['start']) < min_edge_sec:
            prev = chunks[-2]
            tail = chunks[-1]
            merged = {'start': prev['start'], 'end': tail['end']}
            merged_dur = tail['end'] - prev['start']
            if merged_dur <= FA_MAX_SEC:
                chunks[-2] = merged
                chunks.pop()
            else:
                split = _try_split_at_boundary(prev, tail)
                if split is None:
                    break  # 无法均分，保留原状（避免无限循环）
                chunks[-2] = split
                chunks[-1] = {'start': split['end'], 'end': tail['end']}

        # 首 chunk：过短则与后一 chunk 合并或均分
        while len(chunks) >= 2 and (chunks[0]['end'] - chunks[0]['start']) < min_edge_sec:
            head = chunks[0]
            nxt = chunks[1]
            merged = {'start': head['start'], 'end': nxt['end']}
            merged_dur = nxt['end'] - head['start']
            if merged_dur <= FA_MAX_SEC:
                chunks[0] = merged
                chunks.pop(1)
            else:
                split = _try_split_at_boundary(head, nxt)
                if split is None:
                    break
                chunks[0] = split
                chunks[1] = {'start': split['end'], 'end': nxt['end']}

        desired_pad = self.config.get("vad_padding_sec", 0.3)
        padded_chunks = []
        for i, chunk in enumerate(chunks):
            start = chunk['start']
            end = chunk['end']
            if i == 0: front_pad = min(start, desired_pad)
            else: gap = start - chunks[i-1]['end']; front_pad = min(desired_pad, gap / 2.0)

            if i == len(chunks) - 1: back_pad = min(total_audio_duration - end, desired_pad)
            else: gap = chunks[i+1]['start'] - end; back_pad = min(desired_pad, gap / 2.0)

            padded_chunks.append({'start': start - front_pad, 'end': end + back_pad})
        return padded_chunks

    def process_audio_fa_only(self, audio_path, reference_text, language_code=None, req_id="Unknown"):
        """纯透传：整段音频与整章文本各一份，原样交给 FA。

        实现位于独立纯 FA 运行器 `fa_only_runner.FaOnlyRunner`（零 VAD/ASR 依赖），
        本门面签名与返回结构保持不变。
        """
        return self.fa_only_runner.process_audio_fa_only(
            audio_path, reference_text, language_code=language_code, req_id=req_id
        )

    def process_audio_asr_only(self, audio_path, language_code=None, req_id="Unknown", sampling_params=None):
        pipeline_start_time = time.time()
        run_lang = language_code if language_code else self.config["language"]

        try:
            decoded = self._audio_loader(audio_path, req_id=req_id)
            wav = decoded.wav
            sample_rate = decoded.sample_rate
            total_audio_duration = decoded.duration_sec
            
            try:
                with self.vad_lock:
                    raw_speech_timestamps = self.get_speech_timestamps(
                        wav, self.vad_model, return_seconds=True,
                        min_silence_duration_ms=300,
                    )
                if not raw_speech_timestamps:
                    raise ValueError("VAD 未检测到任何有效人声。")
            except Exception as err:
                log_error(f"阶段: VAD 物理切片失败 | 详情: {err}", req_id=req_id)
                raise

            asr_max_sec = self.config.get("chunk_max_sec", 60)
            physical_chunks = self._group_vad_timestamps(raw_speech_timestamps, total_audio_duration, max_sec=asr_max_sec)

            verbose_json = {"task": "transcribe", "language": run_lang, "duration": round(total_audio_duration, 2), "text": "", "segments": []}

            batch_audios = []
            for chunk_info in physical_chunks:
                start_sample = max(0, int(chunk_info['start'] * sample_rate))
                end_sample = min(len(wav), int(chunk_info['end'] * sample_rate))
                chunk_wav = wav[start_sample:end_sample]
                batch_audios.append((chunk_wav.numpy(), sample_rate))

            asr_stage_start = time.time()

            try:
                asr_results = self.asr_scheduler.submit(
                    audios=batch_audios,
                    language=run_lang,
                    req_id=req_id,
                    sampling_params=sampling_params,
                )
            except Exception as err:
                log_error(f"阶段: 纯ASR模型批量推理崩溃 | 详情: {err}", req_id=req_id)
                raise

            asr_stage_duration = time.time() - asr_stage_start

            text_parts = []
            for idx, (chunk_info, res) in enumerate(zip(physical_chunks, asr_results)):
                asr_text = res.text
                if asr_text:
                    text_parts.append(asr_text)
                    verbose_json["segments"].append({
                        "id": idx, "start": round(chunk_info['start'], 3), "end": round(chunk_info['end'], 3), "text": asr_text
                    })

            verbose_json["text"] = "".join(text_parts)

            total_pipeline_time = time.time() - pipeline_start_time

            seg_count = len(verbose_json["segments"])
            char_count = len(verbose_json["text"])

            file_name = os.path.basename(audio_path) if audio_path else "(未知)"

            log_block([
                f"📊 最终报告 (纯ASR模式)",
                f"文件名       : {file_name}",
                f"执行状态     : ✅ 成功完成",
                f"切片与分段   : VAD {len(physical_chunks)} 段 -> {seg_count} 个识别段落",
                f"识别字符     : {char_count} 字",
                f"音频时长     : {total_audio_duration:.2f}s",
                f"ASR 推理     : {asr_stage_duration:.2f}s",
                f"流水线耗时   : {total_pipeline_time:.2f}s",
                f"RTF          : {total_pipeline_time / total_audio_duration:.3f}",
            ], req_id=req_id)

            return verbose_json
            
        except Exception as outer_err:
            raise outer_err
