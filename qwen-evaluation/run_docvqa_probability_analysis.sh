#!/bin/bash

# ========================================
# DocVQA Probability Distribution Analysis
# DTAP vs Baselines
# ========================================
# 参考 run_selector.sh 的配置方式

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
# 关键：这里必须显式export，否则Python进程的os.environ.get()读取不到
PROBABILITY_ANALYSIS=true
export PROBABILITY_ANALYSIS

# lmms-eval 基础命令
# 注意：这里通过命令行传递环境变量给子进程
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
# 方法 1: DTAP（我们的方法）
# ========================================

echo "========================================"
echo "EVALUATING DTAP"
echo "========================================"

# DTAP 模型路径
MODEL_PATH="../output_ckpt/DTAP-Qwen2.5-VL-7B"
MODEL_NAME="DTAP-Qwen2.5-VL-7B"

# 方法配置：dtap 7b
METHOD="dtap"
FILENAME="7b"
ADDITIONAL_ARGS="attn_implementation=flash_attention_2"

for TASK in "${TASKS[@]}"; do
    for BUDGET in "${BUDGETS[@]}"; do
        OUTPUT_PATH="$ROOT_DIR/${TASK}/${BUDGET}/${MODEL_NAME}_${METHOD}_${BUDGET}_${FILENAME}"
        LOG_FILE="${OUTPUT_PATH}/log_time.log"

        if [ -d "$OUTPUT_PATH" ]; then
            echo "✅ DTAP @ budget=${BUDGET} already done, skipping."
            continue
        fi

        mkdir -p "$OUTPUT_PATH"

        echo "Running: DTAP @ budget=${BUDGET}"
        echo "Output: ${OUTPUT_PATH}"
        echo "Probability Analysis: ${PROBABILITY_ANALYSIS} (should be 'true')"
        echo "ENV check: $(if [[ "${PROBABILITY_ANALYSIS}" == "true" ]]; then echo '✅ ENABLED'; else echo '❌ DISABLED'; fi)"

        MODEL_ARGS="pretrained=${MODEL_PATH},method=${METHOD},budgets=${BUDGET},${ADDITIONAL_ARGS}"

        # 显式传递环境变量，确保Python进程能读取到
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

# ========================================
# 方法 2-5: Baseline 方法
# ========================================

echo "========================================"
echo "EVALUATING BASELINE METHODS"
echo "========================================"

# Baseline 模型路径（使用官方预训练模型）
BASE_MODEL_PATH="Qwen/Qwen2.5-VL-7B-Instruct"
BASE_MODEL_NAME="qwen25vl_7b"

# Baseline 方法配置
BASELINE_METHODS=(
    # FastV
    "fastv fastv attn_implementation=flash_attention_2"
    # DivPrune
    "divprune divprune attn_implementation=flash_attention_2"
    # VisionZip
    "visionzip_official visionzip attn_implementation=flash_attention_2"
    # PruneMerge+
    "prumerge+ prumerge+ attn_implementation=flash_attention_2"
    # DART
    "dart dart attn_implementation=flash_attention_2"
    # Full-Vision (baseline, 只跑一次)
    "orig new_preprocess attn_implementation=flash_attention_2"
)

for METHOD_CONFIG in "${BASELINE_METHODS[@]}"; do
    METHOD=$(echo "$METHOD_CONFIG" | awk '{print $1}')
    FILENAME=$(echo "$METHOD_CONFIG" | awk '{print $2}')
    ADDITIONAL_ARGS=$(echo "$METHOD_CONFIG" | awk '{$1="";$2=""; print $0}' | xargs)

    # Full-Vision 只跑一次（不区分 budget）
    if [ "$METHOD" = "orig" ]; then
        echo "Running: Full-Vision (baseline)"
        echo "Probability Analysis: ${PROBABILITY_ANALYSIS} (should be 'true')"
        echo "ENV check: $(if [[ "${PROBABILITY_ANALYSIS}" == "true" ]]; then echo '✅ ENABLED'; else echo '❌ DISABLED'; fi)"

        OUTPUT_PATH="$ROOT_DIR/docvqa_val/full_vision/${BASE_MODEL_NAME}_${METHOD}"
        LOG_FILE="${OUTPUT_PATH}/log_time.log"

        if [ -d "$OUTPUT_PATH" ]; then
            echo "✅ Full-Vision already done, skipping."
            continue
        fi

        mkdir -p "$OUTPUT_PATH"

        MODEL_ARGS="pretrained=${BASE_MODEL_PATH},method=${METHOD},${ADDITIONAL_ARGS}"

        # Full-Vision 也启用 probability analysis（用于JS/KL对比和full-vision分布统计）
        COMMAND="EVAL_TIME=$EVAL_TIME PROBABILITY_ANALYSIS=$PROBABILITY_ANALYSIS ${BASE_COMMAND} \
            --tasks docvqa_val \
            --output_path ${OUTPUT_PATH} \
            --log_samples_suffix docvqa_val \
            --model_args \"${MODEL_ARGS}\""

        {
            eval "${COMMAND}"
            if [[ "${EVAL_TIME,,}" == "true" ]]; then
                echo "===== Summary ====="
                python3 ../extract_time.py --path "${LOG_FILE}"
            fi
        } 2>&1 | tee "${LOG_FILE}"

        echo "✅ Full-Vision completed!"
        echo ""

        continue  # Full-Vision 跳过 budget 循环
    fi

    # 其他 baseline 方法，跑每个 budget
    for BUDGET in "${BUDGETS[@]}"; do
        OUTPUT_PATH="$ROOT_DIR/docvqa_val/${BUDGET}/${BASE_MODEL_NAME}_${METHOD}_${BUDGET}_${FILENAME}"
        LOG_FILE="${OUTPUT_PATH}/log_time.log"

        if [ -d "$OUTPUT_PATH" ]; then
            echo "✅ ${METHOD} @ budget=${BUDGET} already done, skipping."
            continue
        fi

        mkdir -p "$OUTPUT_PATH"

        echo "Running: ${METHOD} @ budget=${BUDGET}"
        echo "Output: ${OUTPUT_PATH}"
        echo "Probability Analysis: ${PROBABILITY_ANALYSIS} (should be 'true')"
        echo "ENV check: $(if [[ "${PROBABILITY_ANALYSIS}" == "true" ]]; then echo '✅ ENABLED'; else echo '❌ DISABLED'; fi)"

        MODEL_ARGS="pretrained=${BASE_MODEL_PATH},method=${METHOD},budgets=${BUDGET},${ADDITIONAL_ARGS}"

        # 显式传递环境变量，确保Python进程能读取到
        COMMAND="EVAL_TIME=$EVAL_TIME PROBABILITY_ANALYSIS=$PROBABILITY_ANALYSIS ${BASE_COMMAND} \
            --tasks docvqa_val \
            --output_path ${OUTPUT_PATH} \
            --log_samples_suffix docvqa_val \
            --model_args \"${MODEL_ARGS}\""

        {
            eval "${COMMAND}"
            if [[ "${EVAL_TIME,,}" == "true" ]]; then
                echo "===== Summary ====="
                echo "extract memory/latency"
                python3 ../extract_time.py --path "${LOG_FILE}"
            fi
        } 2>&1 | tee "${LOG_FILE}"

        echo "✅ ${METHOD} @ budget=${BUDGET} completed!"
        echo ""
    done
done

# ========================================
# 生成对比表格和图表
# ========================================

echo "========================================"
echo "POST-PROCESSING: Extracting Task Metrics"
echo "========================================"

# Step 1: 从 lmms-eval 结果提取 EM/ANLS 并合并到 probability metrics
echo "[1/3] Extracting EM/ANLS from lmms-eval results..."
python3 probability_analysis/extract_task_metrics.py \
    --prob_results_dir "${ROOT_DIR}" \
    --lmms_results_root "${ROOT_DIR}" \
    --task docvqa_val

echo ""
echo "========================================"
echo "GENERATING COMPARISON TABLES AND FIGURES"
echo "========================================"

# Step 2: 生成表格
echo "[2/3] Generating comparison tables..."
python3 probability_analysis/generate_tables.py \
    --results_dir "${ROOT_DIR}" \
    --budgets ${BUDGETS[@]} \
    --output_dir "${ROOT_DIR}/../figures"

# Step 3: 生成图表
echo "[3/3] Generating figures..."
python3 probability_analysis/generate_all_figures.py \
    --results_dir "${ROOT_DIR}" \
    --budgets ${BUDGETS[@]} \
    --output_dir "${ROOT_DIR}/../figures"

echo ""
echo "✅ ALL ANALYSES COMPLETED!"
echo "========================================"
echo "Results saved to: ${ROOT_DIR}/"
echo "Figures saved to: ${ROOT_DIR}/../figures/"
echo "Logs saved to: ${ROOT_DIR}/*/"
echo "========================================"
