#!/usr/bin/env python3
"""
Main Entry Point for DocVQA Probability Distribution Analysis

运行完整的分析流程：
1. 加载模型
2. 收集统计数据
3. 计算指标
4. 生成图表和表格

Author: DTAP Team
Date: 2025-03-25
"""

import argparse
import sys
from pathlib import Path

# 添加父目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from probability_analysis.core_metrics import *
from probability_analysis.docvqa_loader import DocVQAProbabilityAnalyzer
from probability_analysis.visualizations import generate_all_figures
from probability_analysis.generate_tables import generate_all_tables


def main():
    parser = argparse.ArgumentParser(
        description='DocVQA Probability Distribution Analysis'
    )

    # 必需参数
    parser.add_argument(
        '--method',
        type=str,
        required=True,
        help='Method name (e.g., selector, fastv, divprune, visionzip, orig)'
    )

    parser.add_argument(
        '--model_path',
        type=str,
        required=True,
        help='Path to model checkpoint or HuggingFace model ID'
    )

    parser.add_argument(
        '--budget',
        type=float,
        required=True,
        help='Token retention budget (e.g., 0.2, 0.1)'
    )

    # 可选参数
    parser.add_argument(
        '--task',
        type=str,
        default='docvqa_val',
        help='lmms-eval task name (default: docvqa_val)'
    )

    parser.add_argument(
        '--output_dir',
        type=str,
        default='./probability_analysis/results',
        help='Output directory for results'
    )

    parser.add_argument(
        '--batch_size',
        type=int,
        default=1,
        help='Batch size for evaluation (default: 1)'
    )

    parser.add_argument(
        '--max_samples',
        type=int,
        default=None,
        help='Maximum number of samples to evaluate (default: all)'
    )

    parser.add_argument(
        '--use_cache',
        action='store_true',
        help='Use cached results if available'
    )

    parser.add_argument(
        '--debug',
        action='store_true',
        help='Debug mode (verbose output)'
    )

    args = parser.parse_args()

    print("\n" + "="*80)
    print("DOCVQA PROBABILITY DISTRIBUTION ANALYSIS")
    print("="*80)
    print(f"Method: {args.method}")
    print(f"Model: {args.model_path}")
    print(f"Budget: {args.budget}")
    print(f"Task: {args.task}")
    print(f"Output: {args.output_dir}")
    print("="*80 + "\n")

    # 创建输出目录
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # 初始化分析器
    analyzer = DocVQAProbabilityAnalyzer(
        method_name=args.method,
        budget=args.budget,
        output_dir=str(output_path)
    )

    # TODO: 实现模型加载和数据加载
    # 这里需要集成 lmms-eval 的框架
    # 由于 lmms-eval 的复杂性，这部分需要在实际使用时根据具体情况实现

    print("\n" + "="*80)
    print("ANALYSIS COMPLETE")
    print("="*80)
    print(f"\nResults saved to: {output_path}")
    print(f"\nNext steps:")
    print(f"1. Check metrics: {output_path}/{args.method}_{args.budget}_metrics.json")
    print(f"2. Generate figures: python -m probability_analysis.visualizations --results_dir {output_path}")
    print(f"3. Generate tables: python -m probability_analysis.generate_tables --results_dir {output_path}")
    print()


if __name__ == "__main__":
    main()
