#!/usr/bin/env bash
set -euo pipefail

# ========================================================================
# 训练集大小消融重新评估脚本
# 统一使用 final_new 完整测试集，6个实验，3个一组分2组并行
# ========================================================================

source ~/miniconda3/etc/profile.d/conda.sh
conda activate qw3

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PYTHONPATH="${REPO_DIR}/src:${PYTHONPATH:-}"

MODEL_BASE="${MODEL_BASE:-/root/autodl-tmp/Qwen/Qwen3-VL-8B-Instruct}"
IMAGE_FOLDER="${IMAGE_FOLDER:-/root/autodl-tmp/dataset}"
DEVICE="${DEVICE:-cuda}"
BATCH_SIZE="${BATCH_SIZE:-1}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-10}"

DATA_PATH="/root/autodl-tmp/dataset/final_new/test_patient_split.json"
ABLATION_BASE="${REPO_DIR}/output/output_size_ablation"

run_eval() {
  local MODEL_PATH=$1
  local LOG_DIR=$2
  local LOG_FILE="${LOG_DIR}/eval_uveitis_lora_$(date +%Y%m%d_%H%M%S).log"
  mkdir -p "${LOG_DIR}"

  {
    echo "========================================"
    echo "测试集评估（带错例分析和置信度）"
    echo "========================================"
    echo "模型路径: ${MODEL_PATH}"
    echo "测试集: ${DATA_PATH}"
    echo "图像文件夹: ${IMAGE_FOLDER}"
    echo "批次大小: ${BATCH_SIZE}"
    echo "错例分析: true"
    echo "置信度计算: true"
    echo "日志文件: ${LOG_FILE}"
    echo "========================================"
  } > "${LOG_FILE}" 2>&1

  echo "[$(date +%H:%M:%S)] 开始: $(basename ${LOG_DIR})"
  python "${REPO_DIR}/scripts/eval_test_split_metrics_with_error_analysis.py" \
    --model-path "${MODEL_PATH}" \
    --model-base "${MODEL_BASE}" \
    --data-path "${DATA_PATH}" \
    --image-folder "${IMAGE_FOLDER}" \
    --device "${DEVICE}" \
    --batch-size "${BATCH_SIZE}" \
    --max-new-tokens "${MAX_NEW_TOKENS}" \
    --save-predictions "${LOG_DIR}/predictions.json" \
    --error-analysis --compute-confidence \
    >> "${LOG_FILE}" 2>&1
  echo "[$(date +%H:%M:%S)] 完成: $(basename ${LOG_DIR})"
}

# 6个实验列表
declare -a EXPS=(
  "${ABLATION_BASE}/output_05percent/uveitis_lora_with_accuracy  ${ABLATION_BASE}/output_05percent"
  "${ABLATION_BASE}/output_10percent/uveitis_lora_with_accuracy  ${ABLATION_BASE}/output_10percent"
  "${ABLATION_BASE}/output_20percent/uveitis_lora_with_accuracy  ${ABLATION_BASE}/output_20percent"
  "${ABLATION_BASE}/output_30percent/uveitis_lora_with_accuracy  ${ABLATION_BASE}/output_30percent"
  "${ABLATION_BASE}/output_50percent/uveitis_lora_with_accuracy  ${ABLATION_BASE}/output_50percent"
  "${ABLATION_BASE}/output_70percent/uveitis_lora_with_accuracy  ${ABLATION_BASE}/output_70percent"
)

echo "共 ${#EXPS[@]} 个实验，3个一组分2组并行"

GROUP=1
for (( i=0; i<${#EXPS[@]}; i+=3 )); do
  echo "========================================"
  echo "第 ${GROUP} 组"
  echo "========================================"
  PIDS=()
  for (( j=i; j<i+3 && j<${#EXPS[@]}; j++ )); do
    read -r MODEL_PATH LOG_DIR <<< "${EXPS[$j]}"
    run_eval "${MODEL_PATH}" "${LOG_DIR}" &
    PIDS+=($!)
  done
  wait "${PIDS[@]}"
  echo "第 ${GROUP} 组完成"
  GROUP=$((GROUP + 1))
done

echo "========================================"
echo "所有训练集大小消融实验评估完成"
echo "========================================"
