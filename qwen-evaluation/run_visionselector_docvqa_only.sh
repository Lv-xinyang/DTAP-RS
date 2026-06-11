#!/bin/bash

# ========================================
# DTAP ONLY - DocVQA Evaluation
# 只评估 DTAP 方法
# 参考 run_selector.sh 的配置
# ========================================

set -e

# ========================================
# 配置（与 run_selector.sh 一致）
# ========================================

# 结果保存路径
ROOT_DIR="./result/eval_time"
mkdir -p "$ROOT_DIR"

NUM_PROCESSES=1

export OPENAI_API_URL=""
export OPENAI_API_KEY=""
set -x

EVAL_TIME=False
PROBABILITY_ANALYSIS=true
export PROBABILITY_ANALYSIS  # 显式导出，确保Python进程能读取到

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
# DTAP 配置
# ========================================

# 方法配置：dtap 7b
METHODS=(
    "dtap 7b attn_implementation="flash_attention_2""
)

# Budget 配置（只跑 0.2 和 0.1）
BUDGETS=(0.2 0.1)

# DTAP 模型路径
MODEL_PATH="../output_ckpt/DTAP-Qwen2.5-VL-7B"
MODEL_NAME="DTAP-Qwen2.5-VL-7B"

# 任务配置（只跑 DocVQA）
TASKS=("docvqa_val")

# ========================================
# 运行评估
# ========================================

echo "========================================"
echo "DTAP DOCVQA EVALUATION"
echo "========================================"
echo "Model: ${MODEL_PATH}"
echo "Budgets: ${BUDGETS[@]}"
echo "Tasks: ${TASKS[@]}"
echo "========================================"
echo ""

for TASK in "${TASKS[@]}"; do
    for METHOD_CONFIG in "${METHODS[@]}"; do
        METHOD=$(echo "$METHOD_CONFIG" | awk '{print $1}')
        FILENAME=$(echo "$METHOD_CONFIG" | awk '{print $2}')
        ADDITIONAL_ARGS=$(echo "$METHOD_CONFIG" | awk '{$1="";$2=""; print $0}' | xargs)

        for BUDGET in "${BUDGETS[@]}"; do
            OUTPUT_PATH="$ROOT_DIR/${TASK}/${BUDGET}/${MODEL_NAME}_${METHOD}_${BUDGET}_${FILENAME}"
            LOG_FILE="${OUTPUT_PATH}/log_time.log"

            if [ -d "$OUTPUT_PATH" ]; then
                echo "folder exists, skip."
                continue
            fi

            mkdir -p "$OUTPUT_PATH"

            echo "========================================"
            echo "Running: ${MODEL_NAME} @ budget=${BUDGET}"
            echo "Task: ${TASK}"
            echo "Output: ${OUTPUT_PATH}"
            echo "========================================"

            MODEL_ARGS="pretrained=${MODEL_PATH},method=${METHOD},budgets=${BUDGET},${ADDITIONAL_ARGS}"

            COMMAND="EVAL_TIME=$EVAL_TIME ${BASE_COMMAND} \
                --tasks ${TASK} \
                --output_path ${OUTPUT_PATH} \
                --log_samples_suffix ${TASK} \
                --model_args \"${MODEL_ARGS}\""

            {
                eval "${COMMAND}"
                if [[ "${EVAL_TIME,,}" == "true" ]]; then
                    echo "===== Summary ====="
                    echo "extract memory/latency"
                    python3 extract_time.py --path "${LOG_FILE}"
                fi
            } 2>&1 | tee "${LOG_FILE}"

            echo "✅ ${MODEL_NAME} @ budget=${BUDGET} completed!"
            echo ""
        done
    done
done

echo "========================================"
echo "✅ DTAP EVALUATION COMPLETED"
echo "========================================"
echo "Results saved to: ${ROOT_DIR}/"
echo ""
echo "Next steps:"
echo "1. Check results: ls ${ROOT_DIR}/docvqa_val/0.2/"
echo "2. Check logs: cat ${ROOT_DIR}/docvqa_val/0.2/*/log_time.log"
echo "========================================"
