#!/bin/bash

# ========================================================================
# LoRA 训练脚本 - 扩充正常样本实验
# 
# 功能：
# 1. 使用扩充正常样本后的训练集/验证集
# 2. 生成式评估：模型真正生成答案
# 3. 计算准确率、精确率、召回率、F1
# 4. 自动选择最佳模型
# 5. 使用 SwanLab 进行实验跟踪
# ========================================================================

# 激活qw3环境
source ~/miniconda3/etc/profile.d/conda.sh
conda activate qw3

# 模型路径
MODEL_NAME="/root/autodl-tmp/Qwen/Qwen3-VL-8B-Instruct"

export PYTHONPATH=src:$PYTHONPATH

# ========================================================================
# 日志输出配置
# ========================================================================
LOG_FILE="logs/lora_扩充正常样本_$(date +%Y%m%d_%H%M%S).log"
mkdir -p logs
exec > >(tee -a "$LOG_FILE")
exec 2>&1

echo "========================================"
echo "训练开始时间: $(date)"
echo "日志文件: $LOG_FILE"
echo "========================================"

# ========================================================================
# SwanLab 配置
# ========================================================================
export SWANLAB_PROJECT="uveitis-classification-aug-normal"

# ========================================================================
# 批次大小配置
# ========================================================================
GLOBAL_BATCH_SIZE=32
BATCH_PER_DEVICE=1 
NUM_DEVICES=1
GRAD_ACCUM_STEPS=$((GLOBAL_BATCH_SIZE / (BATCH_PER_DEVICE * NUM_DEVICES)))

# ========================================================================
# 数据路径配置（使用扩充正常样本后的患者级别划分）
# ========================================================================
DATA_PATH="/root/autodl-tmp/dataset/正常样本扩充/OCT_Optos/train_patient_split.json"
IMAGE_FOLDER="/root/autodl-tmp/dataset"
EVAL_PATH="/root/autodl-tmp/dataset/正常样本扩充/OCT_Optos/val_patient_split.json"
TEST_PATH="/root/autodl-tmp/dataset/正常样本扩充/OCT_Optos/test_patient_split.json"

# ========================================================================
# 训练配置
# ========================================================================
NUM_EPOCHS=10
EVAL_STRATEGY="epoch"
EVAL_STEPS=5

# ========================================================================
# 开始训练（使用带 compute_metrics 的训练脚本）
# 注意：禁用 Liger Kernel 以避免 Triton 张量大小限制错误
# ========================================================================
deepspeed --include localhost:0 src/train/train_sft_with_metrics.py \
    --use_liger_kernel False \
    --lora_enable True \
    --vision_lora True \
    --use_dora False \
    --lora_namespan_exclude "['lm_head', 'embed_tokens']" \
    --lora_rank 32 \
    --lora_alpha 64 \
    --lora_dropout 0.05 \
    --num_lora_modules -1 \
    --deepspeed scripts/zero2.json \
    --model_id $MODEL_NAME \
    --data_path $DATA_PATH \
    --image_folder $IMAGE_FOLDER \
    --eval_path $EVAL_PATH \
    --remove_unused_columns False \
    --freeze_vision_tower True \
    --freeze_llm True \
    --freeze_merger True \
    --bf16 True \
    --fp16 False \
    --disable_flash_attn2 False \
    --output_dir output/亚型分类（扩充正常样本）/uveitis_lora_with_accuracy \
    --num_train_epochs $NUM_EPOCHS \
    --per_device_train_batch_size $BATCH_PER_DEVICE \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps $GRAD_ACCUM_STEPS \
    --image_min_pixels $((256 * 32 * 32)) \
    --image_max_pixels $((1280 * 32 * 32)) \
    --learning_rate 2e-4 \
    --weight_decay 0.1 \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --tf32 True \
    --gradient_checkpointing True \
    --report_to swanlab \
    --run_name "qwen3vl8b_lora_扩充正常样本" \
    --lazy_preprocess True \
    --eval_strategy $EVAL_STRATEGY \
    --save_strategy $EVAL_STRATEGY \
    --save_steps $EVAL_STEPS \
    --eval_steps $EVAL_STEPS \
    --save_total_limit 3 \
    --load_best_model_at_end True \
    --metric_for_best_model "eval_accuracy" \
    --greater_is_better True \
    --prediction_loss_only False \
    --generation_max_new_tokens 10 \
    --dataloader_num_workers 4

# ========================================================================
# 只在训练成功时自动关机（AutoDL 平台专用）
# ========================================================================
TRAIN_EXIT_CODE=$?

if [ $TRAIN_EXIT_CODE -eq 0 ]; then
    echo "========================================"
    echo "✅ 训练成功完成！即将自动关机..."
    echo "========================================"
    /usr/bin/shutdown
else
    echo "========================================"
    echo "❌ 训练失败（退出码: $TRAIN_EXIT_CODE），不关机，请检查错误日志"
    echo "========================================"
fi
