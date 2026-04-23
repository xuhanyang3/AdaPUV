#!/usr/bin/env bash
set -euo pipefail

# ========================================================================
# 模态消融重新评估脚本（CSC_0178_OD标签修正后重跑）
# 每个实验使用与其模态配置对应的测试集，完整模态使用 final_new 测试集
# 15个实验，3个一组分5组并行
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

FULL_DATA_PATH="/root/autodl-tmp/dataset/final_new/test_patient_split.json"
MODALITY_DATA_BASE="/root/autodl-tmp/dataset/final_模态消融"
ABLATION_BASE="${REPO_DIR}/output/output_modality_ablation"

run_eval() {
  local MODEL_PATH=$1
  local LOG_DIR=$2
  local DATA_PATH=$3
  local LOG_FILE="${LOG_DIR}/eval_uveitis_lora_$(date +%Y%m%d_%H%M%S).log"
  mkdir -p "${LOG_DIR}"

  # 输出头部信息（与旧日志格式一致）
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

  echo "[$(date +%H:%M:%S)] 开始: $(basename "${LOG_DIR}")"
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
  echo "[$(date +%H:%M:%S)] 完成: $(basename "${LOG_DIR}")"
}

# 15个实验列表: "模型路径 日志目录 测试集路径"
declare -a EXPS=(
  "${ABLATION_BASE}/FFA_OCT/uveitis_lora ${ABLATION_BASE}/FFA_OCT ${MODALITY_DATA_BASE}/FFA_OCT/test_patient_split.json"
  "${ABLATION_BASE}/FFA_Optos/uveitis_lora ${ABLATION_BASE}/FFA_Optos ${MODALITY_DATA_BASE}/FFA_Optos/test_patient_split.json"
  "${ABLATION_BASE}/FFA_only/uveitis_lora ${ABLATION_BASE}/FFA_only ${MODALITY_DATA_BASE}/FFA_only/test_patient_split.json"
  "${ABLATION_BASE}/OCT_Optos/uveitis_lora ${ABLATION_BASE}/OCT_Optos ${MODALITY_DATA_BASE}/OCT_Optos/test_patient_split.json"
  "${ABLATION_BASE}/OCT_only/uveitis_lora ${ABLATION_BASE}/OCT_only ${MODALITY_DATA_BASE}/OCT_only/test_patient_split.json"
  "${ABLATION_BASE}/Optos_only/uveitis_lora ${ABLATION_BASE}/Optos_only ${MODALITY_DATA_BASE}/Optos_only/test_patient_split.json"
  "${ABLATION_BASE}/text_only/uveitis_lora ${ABLATION_BASE}/text_only ${MODALITY_DATA_BASE}/text_only/test_patient_split.json"
  "${ABLATION_BASE}/FFA_OCT_no_text/uveitis_lora ${ABLATION_BASE}/FFA_OCT_no_text ${MODALITY_DATA_BASE}/FFA_OCT_no_text/test_patient_split.json"
  "${ABLATION_BASE}/FFA_Optos_no_text/uveitis_lora ${ABLATION_BASE}/FFA_Optos_no_text ${MODALITY_DATA_BASE}/FFA_Optos_no_text/test_patient_split.json"
  "${ABLATION_BASE}/FFA_only_no_text/uveitis_lora ${ABLATION_BASE}/FFA_only_no_text ${MODALITY_DATA_BASE}/FFA_only_no_text/test_patient_split.json"
  "${ABLATION_BASE}/OCT_Optos_no_text/uveitis_lora ${ABLATION_BASE}/OCT_Optos_no_text ${MODALITY_DATA_BASE}/OCT_Optos_no_text/test_patient_split.json"
  "${ABLATION_BASE}/OCT_only_no_text/uveitis_lora ${ABLATION_BASE}/OCT_only_no_text ${MODALITY_DATA_BASE}/OCT_only_no_text/test_patient_split.json"
  "${ABLATION_BASE}/Optos_only_no_text/uveitis_lora ${ABLATION_BASE}/Optos_only_no_text ${MODALITY_DATA_BASE}/Optos_only_no_text/test_patient_split.json"
  "${ABLATION_BASE}/FFA_OCT_Optos_no_text/uveitis_lora ${ABLATION_BASE}/FFA_OCT_Optos_no_text ${MODALITY_DATA_BASE}/FFA_OCT_Optos/test_patient_split.json"
  "${REPO_DIR}/output/output_with_eye_info/uveitis_lora_with_accuracy ${REPO_DIR}/output/output_with_eye_info ${FULL_DATA_PATH}"
)

echo "共 ${#EXPS[@]} 个实验，3个一组分5组并行"

GROUP=1
for (( i=0; i<${#EXPS[@]}; i+=3 )); do
  echo "========================================"
  echo "第 ${GROUP} 组"
  echo "========================================"
  PIDS=()
  for (( j=i; j<i+3 && j<${#EXPS[@]}; j++ )); do
    read -r MODEL_PATH LOG_DIR DATA_PATH <<< "${EXPS[$j]}"
    if [[ ! -f "${DATA_PATH}" ]]; then
      echo "[ERROR] 测试集不存在: ${DATA_PATH}" >&2
      exit 1
    fi
    run_eval "${MODEL_PATH}" "${LOG_DIR}" "${DATA_PATH}" &
    PIDS+=($!)
  done
  wait "${PIDS[@]}"
  echo "第 ${GROUP} 组完成"
  GROUP=$((GROUP + 1))
done

echo "========================================"
echo "所有模态消融实验评估完成"
echo "========================================"
