#!/bin/bash

# ========================================
# DocVQA Probability Distribution Analysis
# DTAP vs Baselines
# ========================================

set -e  # 遇到错误立即退出

ROOT_DIR="./probability_analysis"
mkdir -p "$ROOT_DIR"/{results,figures,logs}

# ========================================
# 实验配置
# ========================================

# GPU 配置
CUDA_VISIBLE_DEVICES=0
NUM_PROCESSES=1

# Budget 配置（只跑 0.2 和 0.1）
BUDGETS=(0.2 0.1)

# 任务配置
TASKS=("docvqa_val")

# 方法配置 (method, model_path, additional_args)
declare -A METHODS
# DTAP
METHODS[selector_model]="../output_ckpt/DTAP-Qwen2.5-VL-7B"
# Baselines
METHODS[fastv]="Qwen/Qwen2.5-VL-7B-Instruct"
METHODS[divprune]="Qwen/Qwen2.5-VL-7B-Instruct"
METHODS[visionzip]="Qwen/Qwen2.5-VL-7B-Instruct"
METHODS[prunerplus]="Qwen/Qwen2.5-VL-7B-Instruct"
METHODS[dart]="Qwen/Qwen2.5-VL-7B-Instruct"
METHODS[v2drop]="Qwen/Qwen2.5-VL-7B-Instruct"
# Full-Vision (baseline, 只跑一次)
METHODS[orig]="Qwen/Qwen2.5-VL-7B-Instruct"

# ========================================
# 运行分析
# ========================================

echo "========================================"
echo "DOCVQA PROBABILITY DISTRIBUTION ANALYSIS"
echo "========================================"
echo "Budgets: ${BUDGETS[@]}"
echo "Methods: ${!METHODS[@]}"
echo "========================================"
echo ""

for TASK in "${TASKS[@]}"; do
    for METHOD_KEY in "${!METHODS[@]}"; do
        MODEL_PATH="${METHODS[$METHOD_KEY]}"

        # Full-Vision 只跑一次（不区分 budget）
        if [ "$METHOD_KEY" = "orig" ]; then
            echo "========================================"
            echo "Running: ${METHOD_KEY} (Full-Vision)"
            echo "Model: ${MODEL_PATH}"
            echo "========================================"

            OUTPUT_PATH="${ROOT_DIR}/results/${TASK}/full_vision/${METHOD_KEY}"
            LOG_FILE="${ROOT_DIR}/logs/${METHOD_KEY}_full_vision.log"

            mkdir -p "$OUTPUT_PATH"

            # 调用 Python 分析脚本
            CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES python3 -m accelerate.commands.launch \
                --main_process_port=28170 \
                --mixed_precision=bf16 \
                --num_processes=$NUM_PROCESSES \
                -m lmms_eval \
                --model qwen2_5_vl_with_token_compression \
                --model_args pretrained=${MODEL_PATH},method=orig,attn_implementation=flash_attention_2 \
                --tasks $TASK \
                --batch_size 1 \
                --log_samples \
                --output_path "$OUTPUT_PATH" \
                2>&1 | tee "${LOG_FILE}"

            echo "✅ ${METHOD_KEY} completed!"
            echo ""

            continue
        fi

        # 其他方法，跑每个 budget
        for BUDGET in "${BUDGETS[@]}"; do
            echo "========================================"
            echo "Running: ${METHOD_KEY} @ budget=${BUDGET}"
            echo "Model: ${MODEL_PATH}"
            echo "Output: ${OUTPUT_PATH}"
            echo "========================================"

            OUTPUT_PATH="${ROOT_DIR}/results/${TASK}/${BUDGET}/${METHOD_KEY}"
            LOG_FILE="${ROOT_DIR}/logs/${METHOD_KEY}_${BUDGET}.log"

            if [ -d "$OUTPUT_PATH" ] && [ "$(ls -A $OUTPUT_PATH)" ]; then
                echo "✅ ${METHOD_KEY} @ budget=${BUDGET} already done, skipping."
                echo ""
                continue
            fi

            mkdir -p "$OUTPUT_PATH"

            # 调用 lmms-eval（使用 probability analysis hooks）
            CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES python3 -m accelerate.commands.launch \
                --main_process_port=28170 \
                --mixed_precision=bf16 \
                --num_processes=$NUM_PROCESSES \
                -m lmms_eval \
                --model qwen2_5_vl_with_token_compression \
                --model_args pretrained=${MODEL_PATH},method=${METHOD_KEY},budgets=${BUDGET},attn_implementation=flash_attention_2 \
                --tasks $TASK \
                --batch_size 1 \
                --log_samples \
                --output_path "$OUTPUT_PATH" \
                --probability_analysis \
                --prob_analysis_output "$OUTPUT_PATH/probability_stats.json" \
                2>&1 | tee "${LOG_FILE}"

            echo "✅ ${METHOD_KEY} @ budget=${BUDGET} completed!"
            echo ""
        done
    done
done

# ========================================
# 生成对比表格和图表
# ========================================

echo "========================================"
echo "GENERATING COMPARISON TABLES AND FIGURES"
echo "========================================"

python3 probability_analysis/generate_tables.py \
    --results_dir "${ROOT_DIR}/results" \
    --budgets ${BUDGETS[@]} \
    --output_dir "${ROOT_DIR}/figures"

echo ""
echo "✅ All analyses completed!"
echo "========================================"
echo "Results saved to: ${ROOT_DIR}/results/"
echo "Figures saved to: ${ROOT_DIR}/figures/"
echo "Logs saved to: ${ROOT_DIR}/logs/"
echo "========================================"
