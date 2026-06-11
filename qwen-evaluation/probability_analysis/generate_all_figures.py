"""
Generate all publication-quality figures from collected probability analysis metrics

从收集的 probability analysis metrics 生成所有论文级图表
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import numpy as np


def load_all_metrics(results_path: str, budgets: List[float]) -> Dict[str, Dict]:
    """
    加载所有方法的 metrics

    Args:
        results_path: probability analysis 结果根目录
        budgets: 要分析的 budgets 列表

    Returns:
        results: dict，{method_display_name: {budget: metrics}}
    """
    results_path = Path(results_path)

    # 方法名映射表
    METHOD_DISPLAY_NAME = {
        "selector_model": "DTAP",
        "selector": "DTAP",
        "fastv": "FastV",
        "divprune": "DivPrune",
        "visionzip": "VisionZip",
        "visionzip_official": "VisionZip",
        "prunerplus": "PruneMerge+",
        "prumerge+": "PruneMerge+",
        "dart": "DART",
        "orig": "Full-Vision",
        "new_preprocess": "Full-Vision",
    }

    results = {}

    # 递归查找所有 *_metrics.json 文件
    for json_file in results_path.rglob("*_metrics.json"):
        try:
            # 解析文件名：{method}_{budget}_metrics.json
            parts = json_file.stem.replace('_metrics', '').split('_')

            if len(parts) >= 2:
                method = '_'.join(parts[:-1])
                budget = float(parts[-1])

                # 使用方法名映射表
                display_name = METHOD_DISPLAY_NAME.get(method, method)

                # 只处理指定 budgets
                if budget not in budgets:
                    continue

                # 加载 metrics
                with open(json_file, 'r') as f:
                    metrics = json.load(f)

                # 初始化方法字典
                if display_name not in results:
                    results[display_name] = {}

                results[display_name][budget] = metrics

        except Exception as e:
            print(f"⚠️  Warning: Failed to load {json_file}: {e}")
            continue

    return results


def plot_cumulative_mass(
    results: Dict[str, Dict],
    budgets: List[float],
    output_path: str
):
    """
    绘制 Cumulative Mass Curve

    Shows how probability mass concentrates across top-k positions
    """
    fig, axes = plt.subplots(1, len(budgets), figsize=(6 * len(budgets), 5))

    if len(budgets) == 1:
        axes = [axes]

    # 颜色配置
    COLORS = {
        'DTAP': '#66c2a5',
        'FastV': '#fc8d62',
        'DivPrune': '#8da0cb',
        'VisionZip': '#e78ac3',
        'PruneMerge+': '#a6d854',
        'DART': '#ffd92f',
        'Full-Vision': '#1f77b4',
    }

    k_values = [1, 5, 10, 20, 50]

    for ax_idx, budget in enumerate(budgets):
        ax = axes[ax_idx]

        for method in ['DTAP', 'FastV', 'DivPrune', 'VisionZip']:
            if method not in results or budget not in results[method]:
                continue

            metrics = results[method][budget]
            mass_values = []

            for k in k_values:
                key = f'cumulative_mass_{k}'
                if key in metrics:
                    mass_values.append(metrics[key])
                else:
                    mass_values.append(0.0)

            ax.plot(k_values, mass_values, marker='o', label=method,
                   color=COLORS.get(method, '#333333'), linewidth=2)

        ax.set_xlabel('Top-k', fontsize=12)
        ax.set_ylabel('Cumulative Probability Mass', fontsize=12)
        ax.set_title(f'Budget = {budget*100:.0f}%', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0, 1.05])

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"  ✅ Saved: {output_path}")


def plot_gold_coverage_cdf(
    results: Dict[str, Dict],
    budgets: List[float],
    output_path: str
):
    """
    绘制 Gold Token Coverage CDF

    Shows cumulative distribution of gold token ranks
    """
    fig, axes = plt.subplots(1, len(budgets), figsize=(6 * len(budgets), 5))

    if len(budgets) == 1:
        axes = [axes]

    COLORS = {
        'DTAP': '#66c2a5',
        'FastV': '#fc8d62',
        'DivPrune': '#8da0cb',
        'VisionZip': '#e78ac3',
    }

    for ax_idx, budget in enumerate(budgets):
        ax = axes[ax_idx]

        for method in ['DTAP', 'FastV', 'DivPrune', 'VisionZip']:
            if method not in results or budget not in results[method]:
                continue

            metrics = results[method][budget]

            # 计算 CDF（需要原始 rank 数据，这里用 coverage 近似）
            coverages = []
            for k in [1, 5, 10, 20, 50]:
                key = f'coverage_{k}'
                if key in metrics:
                    coverages.append(metrics[key])
                else:
                    coverages.append(0.0)

            k_values = [1, 5, 10, 20, 50]
            ax.plot(k_values, coverages, marker='o', label=method,
                   color=COLORS.get(method, '#333333'), linewidth=2)

        ax.set_xlabel('Top-k', fontsize=12)
        ax.set_ylabel('Gold Token Coverage', fontsize=12)
        ax.set_title(f'Budget = {budget*100:.0f}%', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0, 1.05])

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"  ✅ Saved: {output_path}")


def plot_calibration_curve(
    results: Dict[str, Dict],
    budgets: List[float],
    output_path: str
):
    """
    绘制 Calibration Curve

    Shows confidence vs accuracy across bins
    """
    fig, axes = plt.subplots(1, len(budgets), figsize=(6 * len(budgets), 5))

    if len(budgets) == 1:
        axes = [axes]

    COLORS = {
        'DTAP': '#66c2a5',
        'FastV': '#fc8d62',
        'DivPrune': '#8da0cb',
        'VisionZip': '#e78ac3',
    }

    for ax_idx, budget in enumerate(budgets):
        ax = axes[ax_idx]

        for method in ['DTAP', 'FastV', 'DivPrune', 'VisionZip']:
            if method not in results or budget not in results[method]:
                continue

            metrics = results[method][budget]

            if 'prob_pred' not in metrics or 'prob_true' not in metrics:
                continue

            prob_pred = metrics['prob_pred']
            prob_true = metrics['prob_true']

            ax.plot(prob_pred, prob_true, marker='o', label=method,
                   color=COLORS.get(method, '#333333'), linewidth=2)

        # 对角线（perfect calibration）
        ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5, label='Perfect')

        ax.set_xlabel('Confidence', fontsize=12)
        ax.set_ylabel('Accuracy', fontsize=12)
        ax.set_title(f'Budget = {budget*100:.0f}%', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"  ✅ Saved: {output_path}")


def plot_support_rank_scatter(
    results: Dict[str, Dict],
    budgets: List[float],
    output_path: str
):
    """
    绘制 Support Size vs Rank Scatter

    Shows relationship between distribution richness and gold rank
    """
    fig, axes = plt.subplots(1, len(budgets), figsize=(6 * len(budgets), 5))

    if len(budgets) == 1:
        axes = [axes]

    COLORS = {
        'DTAP': '#66c2a5',
        'FastV': '#fc8d62',
        'DivPrune': '#8da0cb',
        'VisionZip': '#e78ac3',
    }

    for ax_idx, budget in enumerate(budgets):
        ax = axes[ax_idx]

        for method in ['DTAP', 'FastV', 'DivPrune', 'VisionZip']:
            if method not in results or budget not in results[method]:
                continue

            metrics = results[method][budget]

            support_mean = metrics.get('support_mean', 0)
            rank_mean = metrics.get('gold_rank_mean', 0)

            # 添加误差条（如果有标准差）
            support_std = metrics.get('support_std', 0)
            rank_std = metrics.get('gold_rank_std', 0)

            ax.errorbar(support_mean, rank_mean,
                      xerr=support_std, yerr=rank_std,
                      fmt='o', label=method,
                      color=COLORS.get(method, '#333333'),
                      capsize=5, markersize=10)

        ax.set_xlabel('Effective Support Size', fontsize=12)
        ax.set_ylabel('Mean Gold Rank', fontsize=12)
        ax.set_title(f'Budget = {budget*100:.0f}%', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"  ✅ Saved: {output_path}")


def plot_all_metrics(
    results: Dict[str, Dict],
    budgets: List[float],
    output_path: str
):
    """
    生成所有核心图表

    Args:
        results: dict，{method_name: {budget: metrics}}
        budgets: list of float，要分析的 budgets
        output_path: str，输出目录
    """
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*80}")
    print(f"GENERATING PUBLICATION-QUALITY FIGURES")
    print(f"{'='*80}")
    print(f"Output directory: {output_path}")
    print(f"Budgets: {[f'{b*100:.0f}%' for b in budgets]}")
    print(f"Methods: {list(results.keys())}")
    print(f"{'='*80}\n")

    # 1. Cumulative Mass Curve
    print("[1/4] Generating Cumulative Mass Curve...")
    plot_cumulative_mass(
        results, budgets,
        str(output_path / 'figure_cumulative_mass.png')
    )

    # 2. Gold Coverage CDF
    print("\n[2/4] Generating Gold Coverage CDF...")
    plot_gold_coverage_cdf(
        results, budgets,
        str(output_path / 'figure_gold_coverage_cdf.png')
    )

    # 3. Calibration Curve
    print("\n[3/4] Generating Calibration Curve...")
    plot_calibration_curve(
        results, budgets,
        str(output_path / 'figure_calibration_curve.png')
    )

    # 4. Support vs Rank Scatter
    print("\n[4/4] Generating Support vs Rank Scatter...")
    plot_support_rank_scatter(
        results, budgets,
        str(output_path / 'figure_support_rank_scatter.png')
    )

    print(f"\n{'='*80}")
    print(f"✅ ALL FIGURES GENERATED SUCCESSFULLY")
    print(f"{'='*80}")
    print(f"Output directory: {output_path}")
    print(f"Generated files:")
    print(f"  1. figure_cumulative_mass.png")
    print(f"  2. figure_gold_coverage_cdf.png")
    print(f"  3. figure_calibration_curve.png")
    print(f"  4. figure_support_rank_scatter.png")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Generate publication-quality figures from probability analysis metrics',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python generate_all_figures.py \\
      --results_dir probability_analysis/results \\
      --budgets 0.2 0.1 \\
      --output_dir probability_analysis/figures
        """
    )

    parser.add_argument(
        '--results_dir',
        type=str,
        required=True,
        help='Probability analysis results directory'
    )
    parser.add_argument(
        '--budgets',
        nargs='+',
        default=[0.2, 0.1],
        type=float,
        help='Budgets to analyze (default: 0.2 0.1)'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='./probability_analysis/figures',
        help='Output directory for figures (default: ./probability_analysis/figures)'
    )

    args = parser.parse_args()

    # 加载所有 metrics
    results = load_all_metrics(args.results_dir, args.budgets)

    if len(results) == 0:
        print(f"❌ Error: No metrics found in {args.results_dir}")
        print(f"   Please run probability analysis first")
        exit(1)

    # 生成所有图表
    plot_all_metrics(results, args.budgets, args.output_dir)
