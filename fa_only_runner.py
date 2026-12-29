"""纯 ForcedAligner 运行器：零 VAD / ASR / Epitran 依赖。

ADR-0071 主投产路径：整段音频与整章文本各一份，原样交给 FA 对齐与词流重建。
只校验输入非纯空与音频时长上限，不做任何文本清洗或边界推断。
"""

from __future__ import annotations

import time

from alignment_metrics import (
    assert_fa_timestamps_in_chunk,
    evaluate_fa_health,
    generate_diff_report,
    validate_subtitle_timestamps,
)
from audio_loader import load_mono_16k
from fa_timestamp_validation import assert_within_fa_audio_limit, normalize_fa_interval_overlaps
from fa_word_rebuild import rebuild_words_from_ground_truth
from runtime_observability import log_block, log_warn

DEFAULT_LANGUAGE = "zh"


class FaOnlyRunner:
    """独立纯 FA 运行器，构造只需 FA 模型、其锁、配置与音频加载器。"""

    def __init__(self, fa_model, fa_lock, config, audio_loader=load_mono_16k):
        self.fa_model = fa_model
        self.fa_lock = fa_lock
        self.config = config
        self.audio_loader = audio_loader

    def process_audio_fa_only(self, audio_path, reference_text, language_code=None, req_id="Unknown"):
        """纯透传：整段音频与整章文本各一份，原样交给 FA。

        本路径不跑 VAD、不推文本边界、不做候选搜索，也不做任何文本清洗：
        `reference_text` 保留换行与全部原始空白，原样送入 FA 对齐与词流重建。
        只校验输入非纯空。音频超过 FA_MAX_AUDIO_SEC 时直接拒绝，不做切块降级。
        """
        pipeline_start_time = time.time()
        run_lang = language_code if language_code else self.config["language"]
        if not reference_text or not reference_text.strip():
            raise ValueError("纯 ForcedAligner 模式要求 prompt 不能为空。")

        decoded = self.audio_loader(audio_path, req_id=req_id)
        wav = decoded.wav
        sample_rate = decoded.sample_rate

        total_audio_duration = decoded.duration_sec
        if total_audio_duration <= 0:
            raise ValueError("音频为空，无法进行 ForcedAligner 对齐。")
        assert_within_fa_audio_limit(total_audio_duration)

        with self.fa_lock:
            fa_res = self.fa_model.align(
                audio=[(wav.numpy(), sample_rate)],
                text=[reference_text],
                language=run_lang,
            )[0]
        assert_fa_timestamps_in_chunk(
            fa_res,
            0.0,
            total_audio_duration,
            req_id,
        )

        verbose_json = {
            "task": "transcribe",
            "language": run_lang,
            "duration": round(total_audio_duration, 2),
            "report": {},
            "text": reference_text,
            "words": [],
        }
        # rebuild 用压平后的一份；健康度评分仍用 FA 原始输出，评的是模型本身。
        disjoint_fa_res, fa_clamped, fa_max_overlap = normalize_fa_interval_overlaps(
            fa_res, 0.0, total_audio_duration
        )
        if fa_clamped:
            log_warn(
                f"FA 区间重叠压平 | 压平 {fa_clamped} 个词条 | 最大压平 {fa_max_overlap * 1000:.0f}ms | "
                f"逐词估边共享时间是正常现象，压平后标点补位才落在后词起点之前",
                req_id=req_id,
            )
        rebuilt_words = rebuild_words_from_ground_truth(
            reference_text,
            disjoint_fa_res,
            run_lang,
        )
        for word in rebuilt_words:
            # 纯透传只有一个 chunk，起点恒为 0，故不加偏移。
            verbose_json["words"].append({
                "word": word["text"],
                "start": round(word["start"], 3),
                "end": round(word["end"], 3),
            })
        all_word_alignments = list(fa_res)

        validate_subtitle_timestamps(verbose_json["words"], req_id=req_id)
        verbose_json["report"] = generate_diff_report(
            reference_text,
            verbose_json["text"],
            run_lang,
        )

        total_pipeline_time = time.time() - pipeline_start_time
        global_fa_diag = []
        global_fa_score = evaluate_fa_health(
            all_word_alignments,
            total_audio_duration,
            diag_out=global_fa_diag,
            run_lang=run_lang,
        )
        import os

        file_name = os.path.basename(audio_path) if audio_path else "(未知)"
        log_block([
            "📊 最终报告 (纯 ForcedAligner 模式)",
            f"文件名       : {file_name}",
            # 本路径没有任何健康度阈值比对，FA-health 只作参考，不代表「通过了某个门槛」。
            f"执行状态     : ✅ 已完成 (FA-health 参考值: {global_fa_score:.3f})",
            "透传模式     : 整段音频 1 份 -> 整章文本 1 份（不切块）",
            f"字符匹配     : 原文={len(reference_text)}字 | 对齐={len(verbose_json['words'])}词条",
            f"音频时长     : {total_audio_duration:.2f}s",
            f"流水线耗时   : {total_pipeline_time:.2f}s",
            f"RTF          : {total_pipeline_time / total_audio_duration:.3f}",
        ] + global_fa_diag, req_id=req_id)
        return verbose_json
