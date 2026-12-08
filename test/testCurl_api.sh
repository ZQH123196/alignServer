#!/bin/bash
# 遇到错误立即退出
set -e

# ==========================================
# 1. 变量配置
# ==========================================
AUDIO_URL="https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen3-ASR-Repo/asr_zh.wav"
AUDIO_FILE="test_asr_zh.wav"

# 注意：这里默认你的服务运行在本地 6008 端口。如果有变，请修改这里。
SUBMIT_URL="http://127.0.0.1:6008/v1/audio/async/speech"
STATUS_URL="http://127.0.0.1:6008/v1/audio/async/status"

# ASR+对齐模式：先用 ASR 定位文本边界，再用 ForcedAligner 输出时间戳
MODEL="Qwen/Qwen3-ASR-0.6B + Qwen/Qwen3-ForcedAligner-0.6B"
PROMPT_TEXT="甚至出现，交易几乎停滞的情况。"

# ==========================================
# 2. 下载测试音频
# ==========================================
echo "⬇️ 正在从阿里云 OSS 下载测试音频..."
curl -# -o "$AUDIO_FILE" "$AUDIO_URL"
echo "✅ 下载完成: $AUDIO_FILE"
echo ""

# ==========================================
# 提交 + 轮询：提交端点立刻返回任务号，结果靠查询端点取。
# ==========================================
TASK_ID="$(date +%s)-$$"

submit_and_wait() {
  local task_id="$1" out_file="$2"
  curl -sS -X POST "$SUBMIT_URL?task_id=$task_id" \
    -H "Content-Type: multipart/form-data" \
    -F "file=@$AUDIO_FILE" \
    -F "model=$MODEL" \
    -F "prompt=$PROMPT_TEXT" \
    -F "response_format=verbose_json" \
    -F "language=Chinese" \
    -o "$out_file.submit.json"
  echo "  提交返回: $(cat "$out_file.submit.json")"

  while true; do
    curl -sS "$STATUS_URL/$task_id" -o "$out_file"
    local status
    status=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['status'])" "$out_file")
    case "$status" in
      success|failed) echo "  任务终态: $status"; return 0 ;;
    esac
    sleep 2
  done
}

# ==========================================
# 3. 发送 API 请求 (使用 curl)
# ==========================================
echo "🚀 正在向本地 Server 发起【对齐模式】请求..."
echo "  -> 提交地址: $SUBMIT_URL"
echo "  -> 选定模型: $MODEL"
echo "  -> 参考原文: $PROMPT_TEXT"
echo "  -> 响应格式: verbose_json"
echo ""

submit_and_wait "$TASK_ID" "result_$TASK_ID.json"

echo ""
echo ""
echo "✅ 请求执行完毕！"
