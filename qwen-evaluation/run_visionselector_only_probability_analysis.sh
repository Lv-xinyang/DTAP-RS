#!/bin/bash

# ========================================
# DocVQA Probability Distribution Analysis - DTAP ONLY
# 只运行DTAP方法
# ========================================

set -e  # 遇到错误立即退出

# ========================================
# 配置
# ========================================

# 结果保存路径
ROOT_DIR="./probability_analysis/results"
mkdir -p "$ROOT_DIR"

# GPU 配置
NUM_PROCESSES=1

# Budget 配置（只跑 0.2 和 0.1）
BUDGETS=(0.2 0.1)

# 任务配置（只跑 DocVQA）
TASKS=("docvqa_val")

# 是否记录时间/内存
EVAL_TIME=False

# 是否启用 probability analysis
PROBABILITY_ANALYSIS=true
export PROBABILITY_ANALYSIS

# 使用HF mirror加速下载
export HF_ENDPOINT=https://hf-mirror.com
export HF_DATASETS_CACHE=/root/autodl-tmp/hf_cache/datasets

# lmms-eval 基础命令
BASE_COMMAND="CUDA_VISIBLE_DEVICES=0 PROBABILITY_ANALYSIS=$PROBABILITY_ANALYSIS \
    python3 -m accelerate.commands.launch \
    --main_process_port=28170 \
    --mixed_precision=bf16 \
    --num_processes=$NUM_PROCESSES \
    -m lmms_eval \
    --model qwen2_5_vl_with_token_compression \
    --batch_size 1 \
    --log_samples"

# ========================================
# DTAP 模型配置
# ========================================

echo "========================================"
echo "EVALUATING DTAP ONLY"
echo "========================================"

# DTAP 模型路径
MODEL_PATH="../output_ckpt/DTAP-Qwen2.5-VL-7B"
MODEL_NAME="DTAP-Qwen2.5-VL-7B"

# 方法配置：dtap
METHOD="dtap"
FILENAME="7b"
ADDITIONAL_ARGS="attn_implementation=flash_attention_2"

for TASK in "${TASKS[@]}"; do
    for BUDGET in "${BUDGETS[@]}"; do
        OUTPUT_PATH="$ROOT_DIR/${TASK}/${BUDGET}/${MODEL_NAME}_${METHOD}_${BUDGET}_${FILENAME}"
        LOG_FILE="${OUTPUT_PATH}/log_time.log"

        if [ -d "$OUTPUT_PATH" ] && [ "$(ls -A $OUTPUT_PATH 2>/dev/null)" ]; then
            echo "✅ DTAP @ budget=${BUDGET} already done, skipping."
            continue
        fi

        mkdir -p "$OUTPUT_PATH"

        echo "Running: DTAP @ budget=${BUDGET}"
        echo "Output: ${OUTPUT_PATH}"
        echo "Probability Analysis: ${PROBABILITY_ANALYSIS} (should be 'true')"
        echo "ENV check: $(if [[ "${PROBABILITY_ANALYSIS}" == "true" ]]; then echo '✅ ENABLED'; else echo '❌ DISABLED'; fi)"

        MODEL_ARGS="pretrained=${MODEL_PATH},method=${METHOD},budgets=${BUDGET},${ADDITIONAL_ARGS}"

        # 显式传递环境变量
        COMMAND="EVAL_TIME=$EVAL_TIME PROBABILITY_ANALYSIS=$PROBABILITY_ANALYSIS ${BASE_COMMAND} \
            --tasks ${TASK} \
            --output_path ${OUTPUT_PATH} \
            --log_samples_suffix ${TASK} \
            --model_args \"${MODEL_ARGS}\""

        {
            eval "${COMMAND}"
            if [[ "${EVAL_TIME,,}" == "true" ]]; then
                echo "===== Summary ====="
                echo "extract memory/latency"
                python3 ../extract_time.py --path "${LOG_FILE}"
            fi
        } 2>&1 | tee "${LOG_FILE}"

        echo "✅ DTAP @ budget=${BUDGET} completed!"
        echo ""
    done
done

echo ""
echo "========================================"
echo "✅ DTAP COMPLETED"
echo "========================================"
echo "Results saved to: ${ROOT_DIR}"
echo ""
echo "Next steps:"
echo "1. Check metrics files:"
echo "   find ${ROOT_DIR} -name '*_metrics.json'"
echo ""
echo "2. View results:"
echo "   cat ${ROOT_DIR}/docvqa_val/0.2/*dtap*/dtap_0.2_metrics.json | python -m json.tool | head -30"
echo ""
echo "3. Generate comparison with baselines:"
echo "   python3 probability_analysis/generate_tables.py \\"
echo "       --results_dir ${ROOT_DIR} \\"
echo "       --budgets 0.2 0.1 \\"
echo "       --output_dir probability_analysis/tables"
