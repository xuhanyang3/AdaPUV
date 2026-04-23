#!/usr/bin/env bash
set -euo pipefail

# ========================================================================
# 模态迁移评估脚本
# A_to_B: 用A模态训练的模型，在B模态测试集上评估
# 每组3个实验并行跑，共2组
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

ABLATION_BASE="${REPO_DIR}/output/output_modality_ablation"
DATA_BASE="/root/autodl-tmp/dataset/final_模态消融"
OUT_BASE="${REPO_DIR}/output/output_modality_transfer"

run_eval() {
  local NAME=$1
  local MODEL_PATH=$2
  local DATA_PATH=$3
  mkdir -p "${OUT_BASE}/${NAME}"
  echo "[$(date +%H:%M:%S)] 开始: ${NAME}"
  python "${REPO_DIR}/scripts/eval_test_split_metrics_with_error_analysis.py" \
    --model-path "${MODEL_PATH}" \
    --model-base "${MODEL_BASE}" \
    --data-path "${DATA_PATH}" \
    --image-folder "${IMAGE_FOLDER}" \
    --device "${DEVICE}" \
    --batch-size "${BATCH_SIZE}" \
    --max-new-tokens "${MAX_NEW_TOKENS}" \
    --save-predictions "${OUT_BASE}/${NAME}/predictions.json" \
    --error-analysis --compute-confidence \
    > "${OUT_BASE}/${NAME}/run.log" 2>&1
  echo "[$(date +%H:%M:%S)] 完成: ${NAME}"
}

# ========== 第一组（3个并行）==========
echo "========================================"
echo "第一组并行: FFA_to_OCT / FFA_to_Optos / OCT_to_FFA"
echo "========================================"

run_eval "FFA_to_OCT" \
  "${ABLATION_BASE}/FFA_only/uveitis_lora" \
  "${DATA_BASE}/OCT_only/test_patient_split.json" &
PID1=$!

run_eval "FFA_to_Optos" \
  "${ABLATION_BASE}/FFA_only/uveitis_lora" \
  "${DATA_BASE}/Optos_only/test_patient_split.json" &
PID2=$!

run_eval "OCT_to_FFA" \
  "${ABLATION_BASE}/OCT_only/uveitis_lora" \
  "${DATA_BASE}/FFA_only/test_patient_split.json" &
PID3=$!

wait $PID1 $PID2 $PID3
echo "第一组完成"

# ========== 第二组（3个并行）==========
echo "========================================"
echo "第二组并行: OCT_to_Optos / Optos_to_FFA / Optos_to_OCT"
echo "========================================"

run_eval "OCT_to_Optos" \
  "${ABLATION_BASE}/OCT_only/uveitis_lora" \
  "${DATA_BASE}/Optos_only/test_patient_split.json" &
PID4=$!

run_eval "Optos_to_FFA" \
  "${ABLATION_BASE}/Optos_only/uveitis_lora" \
  "${DATA_BASE}/FFA_only/test_patient_split.json" &
PID5=$!

run_eval "Optos_to_OCT" \
  "${ABLATION_BASE}/Optos_only/uveitis_lora" \
  "${DATA_BASE}/OCT_only/test_patient_split.json" &
PID6=$!

wait $PID4 $PID5 $PID6
echo "第二组完成"

echo "========================================"
echo "所有模态迁移实验评估完成"
echo "========================================"
