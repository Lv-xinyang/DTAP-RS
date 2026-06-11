#!/bin/bash

# ========================================
# DocVQA Probability Distribution Analysis - FULL VISION ONLY
# 只测试原模型，不做任何token压缩
# ========================================

set -euo pipefail

# ========================================
# 配置
# ========================================

# 结果保存路径
ROOT_DIR="./probability_analysis/results"
mkdir -p "$ROOT_DIR"

# GPU 配置
NUM_PROCESSES=1

# Budget 配置（原模型没有budget概念，用1.0表示不压缩）
BUDGETS=(1.0)

# 任务配置（只跑 DocVQA）
TASKS=("docvqa_val")

# 是否记录时间/内存
EVAL_TIME=False

# 是否启用 probability analysis
export PROBABILITY_ANALYSIS=true

# Hugging Face 缓存与镜像
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HOME="/root/autodl-tmp/hf_cache"
export HF_HUB_CACHE="${HF_HOME}/hub"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"

mkdir -p "${HF_HUB_CACHE}" "${HF_DATASETS_CACHE}"

# lmms-eval 基础命令
BASE_COMMAND="CUDA_VISIBLE_DEVICES=0 \
    PROBABILITY_ANALYSIS=${PROBABILITY_ANALYSIS} \
    EVAL_TIME=${EVAL_TIME} \
    python3 -m accelerate.commands.launch \
    --main_process_port=28170 \
    --mixed_precision=bf16 \
    --num_processes=${NUM_PROCESSES} \
    -m lmms_eval \
    --model qwen2_5_vl_with_token_compression \
    --batch_size 1 \
    --log_samples"

echo "========================================"
echo "EVALUATING FULL VISION MODEL"
echo "========================================"
echo "测试原模型（不做任何token压缩）"
echo "PROBABILITY_ANALYSIS=${PROBABILITY_ANALYSIS}"
echo "HF_HOME=${HF_HOME}"
echo ""

# ========================================
# Full Vision 模型配置
# ========================================

# 使用官方Qwen2.5-VL模型
FULL_MODEL_PATH="Qwen/Qwen2.5-VL-7B-Instruct"
METHOD="full"
METHOD_DISPLAY="Full-Vision"

for TASK in "${TASKS[@]}"; do
    for BUDGET in "${BUDGETS[@]}"; do
        OUTPUT_PATH="${ROOT_DIR}/${TASK}/${BUDGET}/${METHOD_DISPLAY}-Qwen2.5-VL-7B"
        LOG_FILE="${OUTPUT_PATH}/log_time.log"

        if [ -d "${OUTPUT_PATH}" ] && [ "$(ls -A "${OUTPUT_PATH}" 2>/dev/null)" ]; then
            echo "✅ Full-Vision @ budget=${BUDGET} already done, skipping."
            continue
        fi

        mkdir -p "${OUTPUT_PATH}"

        echo "Running: Full-Vision @ budget=${BUDGET}"
        echo "Output: ${OUTPUT_PATH}"
        echo "Probability Analysis: ${PROBABILITY_ANALYSIS}"
        echo "ENV check: $(if [[ "${PROBABILITY_ANALYSIS}" == "true" ]]; then echo '✅ ENABLED'; else echo '❌ DISABLED'; fi)"
        echo "Model: ${FULL_MODEL_PATH}"
        echo ""
        echo "注意：这是原模型，不做任何token压缩，保留所有vision tokens"

        # 原模型不需要method和budget参数
        MODEL_ARGS="pretrained=${FULL_MODEL_PATH},attn_implementation=flash_attention_2"

        COMMAND="${BASE_COMMAND} \
            --tasks ${TASK} \
            --output_path ${OUTPUT_PATH} \
            --log_samples_suffix ${TASK} \
            --model_args \"${MODEL_ARGS}\""

        set +e
        eval "${COMMAND}" 2>&1 | tee "${LOG_FILE}"
        CMD_EXIT=${PIPESTATUS[0]}
        set -e

        if [ "${CMD_EXIT}" -ne 0 ]; then
            echo "❌ Full-Vision failed with exit code ${CMD_EXIT}"
            echo "Check log: ${LOG_FILE}"
            exit "${CMD_EXIT}"
        fi

        if [[ "${EVAL_TIME,,}" == "true" ]]; then
            echo "===== Summary =====" | tee -a "${LOG_FILE}"
            echo "extract memory/latency" | tee -a "${LOG_FILE}"
            python3 ../extract_time.py --path "${LOG_FILE}" 2>&1 | tee -a "${LOG_FILE}"
        fi

        echo "✅ Full-Vision @ budget=${BUDGET} completed!"
        echo ""
    done
done

echo ""
echo "========================================"
echo "✅ FULL VISION COMPLETED"
echo "========================================"
echo "Results saved to: ${ROOT_DIR}"
echo ""
echo "Next steps:"
echo "1. Check metrics files:"
echo "   find ${ROOT_DIR} -name '*_metrics.json'"
echo ""
echo "2. View Full-Vision probability metrics:"
echo "   cat ${ROOT_DIR}/docvqa_val/1.0/Full-Vision-*/full_1.0_metrics.json | python -m json.tool | head -30"
echo ""
echo "3. Compare with DTAP:"
echo "   python3 probability_analysis/generate_tables.py \\"
echo "       --results_dir ${ROOT_DIR} \\"
echo "       --budgets 1.0 \\"
echo "       --output_dir probability_analysis/tables"
