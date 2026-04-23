#!/usr/bin/env bash
set -euo pipefail

# ========================================================================
# 测试集评估脚本（带错例分析和置信度计算）
# ========================================================================

# 激活qw3环境
source ~/miniconda3/etc/profile.d/conda.sh
conda activate qw3

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

export PYTHONPATH="${REPO_DIR}/src:${PYTHONPATH:-}"

MODEL_PATH="${MODEL_PATH:-${REPO_DIR}/output/output_with_eye_info/uveitis_lora_with_accuracy}"
MODEL_BASE="${MODEL_BASE:-/root/autodl-tmp/Qwen/Qwen3-VL-8B-Instruct}"
DATA_PATH="${DATA_PATH:-/root/autodl-tmp/dataset/final_new/test_patient_split.json}"
IMAGE_FOLDER="${IMAGE_FOLDER:-/root/autodl-tmp/dataset}"

DEVICE="${DEVICE:-cuda}"
BATCH_SIZE="${BATCH_SIZE:-1}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-10}"
MAX_SAMPLES="${MAX_SAMPLES:-0}"
SAVE_PREDICTIONS="${SAVE_PREDICTIONS:-}"
ERROR_ANALYSIS="${ERROR_ANALYSIS:-true}"
COMPUTE_CONFIDENCE="${COMPUTE_CONFIDENCE:-true}"

# 自动设置日志文件路径到模型目录的父目录
LOG_DIR="$(dirname "${MODEL_PATH}")"
LOG_FILE="${LOG_DIR}/eval_$(basename "${MODEL_PATH}")_$(date +%Y%m%d_%H%M%S).log"
mkdir -p "${LOG_DIR}"

# 重定向输出到日志文件
exec > >(tee -a "${LOG_FILE}")
exec 2>&1

echo "========================================"
echo "测试集评估（带错例分析和置信度）"
echo "========================================"
echo "模型路径: ${MODEL_PATH}"
echo "测试集: ${DATA_PATH}"
echo "图像文件夹: ${IMAGE_FOLDER}"
echo "批次大小: ${BATCH_SIZE}"
echo "错例分析: ${ERROR_ANALYSIS}"
echo "置信度计算: ${COMPUTE_CONFIDENCE}"
echo "日志文件: ${LOG_FILE}"
echo "========================================"

ARGS=(
  --model-path "${MODEL_PATH}"
  --model-base "${MODEL_BASE}"
  --data-path "${DATA_PATH}"
  --image-folder "${IMAGE_FOLDER}"
  --device "${DEVICE}"
  --batch-size "${BATCH_SIZE}"
  --max-new-tokens "${MAX_NEW_TOKENS}"
)

if [[ "${MAX_SAMPLES}" != "0" ]]; then
  ARGS+=(--max-samples "${MAX_SAMPLES}")
fi

if [[ -n "${SAVE_PREDICTIONS}" ]]; then
  ARGS+=(--save-predictions "${SAVE_PREDICTIONS}")
fi

if [[ "${ERROR_ANALYSIS}" == "true" ]]; then
  ARGS+=(--error-analysis)
fi

if [[ "${COMPUTE_CONFIDENCE}" == "true" ]]; then
  ARGS+=(--compute-confidence)
fi

python "${REPO_DIR}/scripts/eval_test_split_metrics_with_error_analysis.py" "${ARGS[@]}" "$@"
