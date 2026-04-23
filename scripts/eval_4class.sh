#!/usr/bin/env bash
set -euo pipefail

# ========================================================================
# 四分类评估脚本（ABCD选项，带错例分析、置信度、AUC/ROC）
# ========================================================================

# 激活qw3环境
source ~/miniconda3/etc/profile.d/conda.sh
conda activate qw3

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

export PYTHONPATH="${REPO_DIR}/src:${PYTHONPATH:-}"

MODEL_PATH="${MODEL_PATH:-${REPO_DIR}/output/output_with_eye_info/uveitis_lora_with_accuracy}"
MODEL_BASE="${MODEL_BASE:-/root/autodl-tmp/Qwen/Qwen3-VL-8B-Instruct}"
DATA_PATH="${DATA_PATH:-/root/autodl-tmp/dataset/亚型分类/test_patient_split_4class.json}"
IMAGE_FOLDER="${IMAGE_FOLDER:-/root/autodl-tmp/dataset}"

DEVICE="${DEVICE:-cuda}"
BATCH_SIZE="${BATCH_SIZE:-1}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-5}"
MAX_SAMPLES="${MAX_SAMPLES:-0}"
ERROR_ANALYSIS="${ERROR_ANALYSIS:-true}"
COMPUTE_CONFIDENCE="${COMPUTE_CONFIDENCE:-true}"

OUTPUT_DIR="${OUTPUT_DIR:-$(dirname "${DATA_PATH}")}"
MODEL_NAME="$(basename "${MODEL_PATH}")"
DATA_NAME="$(basename "${DATA_PATH}" .json)"
LOG_FILE="${OUTPUT_DIR}/eval_4class_${MODEL_NAME}_${DATA_NAME}_$(date +%Y%m%d_%H%M%S).log"
SAVE_PREDICTIONS="${SAVE_PREDICTIONS:-${OUTPUT_DIR}/predictions_4class_${MODEL_NAME}_${DATA_NAME}.json}"
mkdir -p "${OUTPUT_DIR}"

exec > >(tee -a "${LOG_FILE}")
exec 2>&1

echo "========================================"
echo "四分类评估（ABCD选项，带错例分析、置信度、AUC/ROC）"
echo "========================================"
echo "模型路径: ${MODEL_PATH}"
echo "基础模型: ${MODEL_BASE}"
echo "测试集:   ${DATA_PATH}"
echo "图像目录: ${IMAGE_FOLDER}"
echo "批次大小: ${BATCH_SIZE}"
echo "最大新token数: ${MAX_NEW_TOKENS}"
echo "错例分析: ${ERROR_ANALYSIS}"
echo "置信度计算: ${COMPUTE_CONFIDENCE}"
echo "日志文件: ${LOG_FILE}"
echo "预测保存: ${SAVE_PREDICTIONS}"
echo "========================================"

ARGS=(
  --model-path "${MODEL_PATH}"
  --model-base "${MODEL_BASE}"
  --data-path  "${DATA_PATH}"
  --image-folder "${IMAGE_FOLDER}"
  --device "${DEVICE}"
  --batch-size "${BATCH_SIZE}"
  --max-new-tokens "${MAX_NEW_TOKENS}"
  --save-predictions "${SAVE_PREDICTIONS}"
)

if [[ "${MAX_SAMPLES}" != "0" ]]; then
  ARGS+=(--max-samples "${MAX_SAMPLES}")
fi

if [[ "${ERROR_ANALYSIS}" == "true" ]]; then
  ARGS+=(--error-analysis)
fi

if [[ "${COMPUTE_CONFIDENCE}" == "true" ]]; then
  ARGS+=(--compute-confidence)
fi

python "${REPO_DIR}/scripts/eval_4class_metrics.py" "${ARGS[@]}" "$@"
