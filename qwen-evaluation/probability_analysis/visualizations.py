"""
Visualization Functions for Probability Distribution Analysis

生成 4 个核心论文级别图表

Author: DTAP Team
Date: 2025-03-25
"""

import matplotlib.pyplot as plt
import matplotlib
import numpy as np
from typing import Dict, List, Any
from pathlib import Path

# 设置全局样式
matplotlib.rcParams['font.size'] = 12
matplotlib.rcParams['axes.linewidth'] = 1.5
matplotlib.rcParams['lines.linewidth'] = 2.5
matplotlib.rcParams['lines.markersize'] = 8


# 顶会级别配色方案
COLORS = {
    'DTAP': '#66c2a5',  # 青绿色
    'FastV': '#fc8d62',           # 橙色
    'DivPrune': '#8da0cb',         # 蓝色
    'VisionZip': '#e78ac3',        # 粉色
    'Full-Vision': '#a6d854',      # 绿色
    'Orig': '#ffd92f',             # 黄色
}

MARKERS = {
    'DTAP': 'o',
    'FastV': 's',
    'DivPrune': '^',
    'VisionZip': 'D',
    'Full-Vision': 'v',
    'Orig': 'p',
}


def plot_cumulative_mass_curve(
    results: Dict[str, Dict],
    budgets: List[float],
    save_path: str
):
    """
    Figure 1: Top-K Cumulative Mass Distribution

    证明分布更不塌缩（更低的累积质量）

    Args:
        results: dict，{method_name: {budget: metrics}}
        budgets: list of float，要对比的 budget
        save_path: str，保存路径
    """
    fig, axes = plt.subplots(1, len(budgets), figsize=(6*len(budgets), 6))
    if len(budgets) == 1:
        axes = [axes]

    for idx, budget in enumerate(budgets):
        ax = axes[idx]

        for method_name in results.keys():
            if budget not in results[method_name]:
                continue

            metrics = results[method_name][budget]

            # 提取 top-k 数据
            ks = [1, 5, 10, 20, 50]
            masses = [
                metrics.get(f'cumulative_mass_{k}', 0)
                for k in ks
            ]
            stds = [
                metrics.get(f'cumulative_mass_{k}_std', 0)
                for k in ks
            ]

            color = COLORS.get(method_name, '#333333')
            marker = MARKERS.get(method_name, 'o')

            # 绘制曲线
            ax.plot(ks, masses, marker=marker, linewidth=3,
                    color=color, label=method_name, alpha=0.8)

            # 绘制误差带（如果有 std）
            if any(std > 0 for std in stds):
                masses_arr = np.array(masses)
                stds_arr = np.array(stds)
                ax.fill_between(ks, masses_arr - stds_arr, masses_arr + stds_arr,
                               alpha=0.2, color=color)

        ax.set_xlabel('Top-K', fontsize=14, fontweight='bold')
        ax.set_ylabel('Cumulative Probability Mass', fontsize=14, fontweight='bold')
        ax.set_title(f'Budget = {budget*100:.0f}%', fontsize=16, fontweight='bold')
        ax.legend(loc='lower right', fontsize=11, framealpha=0.9)
        ax.grid(alpha=0.3, linestyle='--')
        ax.set_xscale('log')
        ax.set_xlim([0.5, 60])

    plt.suptitle('Figure 1: Top-K Cumulative Mass Distribution on DocVQA\n'
                 'Lower concentration = More diverse probability distribution',
                 fontsize=18, fontweight='bold', y=1.02)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✅ Figure 1 saved to {save_path}")


def plot_gold_coverage_cdf(
    results: Dict[str, Dict],
    budgets: List[float],
    save_path: str
):
    """
    Figure 2: Gold Token Coverage CDF

    证明更好的 gold token 覆盖率（更高的曲线）

    Args:
        results: dict，{method_name: {budget: metrics}}
        budgets: list of float，要对比的 budget
        save_path: str，保存路径
    """
    fig, axes = plt.subplots(1, len(budgets), figsize=(6*len(budgets), 6))
    if len(budgets) == 1:
        axes = [axes]

    for idx, budget in enumerate(budgets):
        ax = axes[idx]

        for method_name in results.keys():
            if budget not in results[method_name]:
                continue

            metrics = results[method_name][budget]

            # 提取 coverage 数据
            ks = [1, 5, 10, 20, 50]
            coverages = [
                metrics.get(f'coverage_{k}', 0)
                for k in ks
            ]

            color = COLORS.get(method_name, '#333333')
            marker = MARKERS.get(method_name, 'o')

            # 绘制曲线
            ax.plot(ks, coverages, marker=marker, linewidth=3,
                    color=color, label=method_name, alpha=0.8)

        ax.set_xlabel('Rank Threshold (K)', fontsize=14, fontweight='bold')
        ax.set_ylabel('Coverage (P(rank ≤ K))', fontsize=14, fontweight='bold')
        ax.set_title(f'Budget = {budget*100:.0f}%', fontsize=16, fontweight='bold')
        ax.legend(loc='lower right', fontsize=11, framealpha=0.9)
        ax.grid(alpha=0.3, linestyle='--')
        ax.set_xscale('log')
        ax.set_xlim([0.5, 60])
        ax.set_ylim([0, 1.05])

    plt.suptitle('Figure 2: Gold Token Coverage CDF on DocVQA\n'
                 'Higher curve = Better preservation of correct answers',
                 fontsize=18, fontweight='bold', y=1.02)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✅ Figure 2 saved to {save_path}")


def plot_calibration_curve(
    results: Dict[str, Dict],
    budgets: List[float],
    save_path: str
):
    """
    Figure 3: Calibration Curve

    证明更好的概率校准（更接近对角线）

    Args:
        results: dict，{method_name: {budget: metrics}}
        budgets: list of float，要对比的 budget
        save_path: str，保存路径
    """
    fig, axes = plt.subplots(1, len(budgets), figsize=(10, 10))
    if len(budgets) == 1:
        axes = [axes]

    for idx, budget in enumerate(budgets):
        ax = axes[idx]

        # 绘制完美校准线
        ax.plot([0, 1], [0, 1], linestyle='--', color='gray',
                linewidth=2, label='Perfect Calibration', alpha=0.8)

        for method_name in results.keys():
            if budget not in results[method_name]:
                continue

            metrics = results[method_name][budget]

            prob_true = np.array(metrics.get('prob_true', []))
            prob_pred = np.array(metrics.get('prob_pred', []))

            if len(prob_true) == 0:
                continue

            color = COLORS.get(method_name, '#333333')
            marker = MARKERS.get(method_name, 'o')

            # 绘制校准曲线
            ax.plot(prob_pred, prob_true, marker=marker, linewidth=3,
                    color=color, label=method_name, alpha=0.8)

            # 填充区域
            ax.fill_between(prob_pred, prob_true, prob_pred,
                           alpha=0.15, color=color)

        ax.set_xlabel('Confidence (Predicted Probability)', fontsize=14, fontweight='bold')
        ax.set_ylabel('Accuracy (True Probability)', fontsize=14, fontweight='bold')
        ax.set_title(f'Budget = {budget*100:.0f}%', fontsize=16, fontweight='bold')
        ax.legend(loc='lower right', fontsize=11, framealpha=0.9)
        ax.grid(alpha=0.3, linestyle='--')
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])

        # 添加 ECE 标注
        y_offset = 0.95
        for method_name in results.keys():
            if budget not in results[method_name]:
                continue

            metrics = results[method_name][budget]
            ece = metrics.get('global_ece', 0)

            ax.text(0.05, y_offset, f'{method_name}: ECE = {ece:.3f}',
                   transform=ax.transAxes, fontsize=10,
                   verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

            y_offset -= 0.05

    plt.suptitle('Figure 3: Calibration Curve on DocVQA\n'
                 'Closer to diagonal = Better calibrated',
                 fontsize=18, fontweight='bold', y=1.02)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✅ Figure 3 saved to {save_path}")


def plot_support_vs_rank(
    results: Dict[str, Dict],
    budgets: List[float],
    save_path: str
):
    """
    Figure 4: Support Size vs Gold Rank Scatter

    证明 richer + more accurate（左下角 = 最好）

    Args:
        results: dict，{method_name: {budget: metrics}}
        budgets: list of float，要对比的 budget
        save_path: str，保存路径
    """
    fig, axes = plt.subplots(1, len(budgets), figsize=(6*len(budgets), 6))
    if len(budgets) == 1:
        axes = [axes]

    for idx, budget in enumerate(budgets):
        ax = axes[idx]

        for method_name in results.keys():
            if budget not in results[method_name]:
                continue

            metrics = results[method_name][budget]

            support_mean = metrics.get('support_mean', 0)
            support_std = metrics.get('support_std', 0)
            rank_mean = metrics.get('gold_rank_mean', 0)
            rank_std = metrics.get('gold_rank_std', 0)

            color = COLORS.get(method_name, '#333333')
            marker = MARKERS.get(method_name, 'o')

            # 绘制散点（均值）
            ax.scatter(support_mean, rank_mean, s=200, marker=marker,
                      color=color, label=method_name, alpha=0.8, edgecolors='black', linewidth=2)

            # 绘制误差棒
            ax.errorbar(support_mean, rank_mean,
                        xerr=support_std, yerr=rank_std,
                        fmt='none', ecolor=color, alpha=0.5, linewidth=2)

        ax.set_xlabel('Effective Support Size', fontsize=14, fontweight='bold')
        ax.set_ylabel('Mean Gold Rank', fontsize=14, fontweight='bold')
        ax.set_title(f'Budget = {budget*100:.0f}%', fontsize=16, fontweight='bold')
        ax.legend(loc='upper right', fontsize=11, framealpha=0.9)
        ax.grid(alpha=0.3, linestyle='--')

        # 添加理想区域标注
        ax.text(0.95, 0.05, '← Better\n(Richer + More Accurate)',
               transform=ax.transAxes, fontsize=11, fontweight='bold',
               verticalalignment='bottom', horizontalalignment='right',
               bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))

    plt.suptitle('Figure 4: Support Size vs Gold Rank on DocVQA\n'
                 'Left-bottom = Best (richer + more accurate)',
                 fontsize=18, fontweight='bold', y=1.02)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✅ Figure 4 saved to {save_path}")


def plot_entropy_distribution(
    results: Dict[str, Dict],
    budgets: List[float],
    save_path: str
):
    """
    补充图：Entropy 分布对比（Violin Plot）

    Args:
        results: dict，{method_name: {budget: metrics}}
        budgets: list of float，要对比的 budget
        save_path: str，保存路径
    """
    fig, axes = plt.subplots(1, len(budgets), figsize=(6*len(budgets), 5))
    if len(budgets) == 1:
        axes = [axes]

    for idx, budget in enumerate(budgets):
        ax = axes[idx]

        # 收集所有方法的 entropy 数据
        all_entropies = []
        labels = []

        for method_name in results.keys():
            if budget not in results[method_name]:
                continue

            metrics = results[method_name][budget]

            # 这里假设有原始数据，如果没有就用均值±std模拟
            entropy_mean = metrics.get('entropy_mean', 0)
            entropy_std = metrics.get('entropy_std', 0)

            # 生成模拟数据（仅用于可视化）
            # 实际应用中应该使用原始数据
            simulated_entropies = np.random.normal(entropy_mean, entropy_std, 1000)
            all_entropies.append(simulated_entropies)
            labels.append(method_name)

        # 绘制 violin plot
        parts = ax.violinplot(all_entropies, positions=range(len(labels)),
                              showmeans=True, showmedians=True)

        # 美化
        for i, (method_name, pc) in enumerate(zip(labels, parts['bodies'])):
            color = COLORS.get(method_name, '#333333')
            pc.set_facecolor(color)
            pc.set_alpha(0.7)

        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha='right')
        ax.set_ylabel('Entropy', fontsize=14, fontweight='bold')
        ax.set_title(f'Budget = {budget*100:.0f}%', fontsize=16, fontweight='bold')
        ax.grid(alpha=0.3, axis='y')

    plt.suptitle('Entropy Distribution on DocVQA\nHigher = More diverse',
                 fontsize=18, fontweight='bold', y=1.02)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✅ Entropy distribution saved to {save_path}")


# ============================================================================
# 批量生成所有图表
# ============================================================================

def generate_all_figures(
    results: Dict[str, Dict],
    budgets: List[float],
    output_dir: str
):
    """
    生成所有图表

    Args:
        results: dict，{method_name: {budget: metrics}}
        budgets: list of float，要对比的 budget
        output_dir: str，输出目录
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    print("\n" + "="*80)
    print("GENERATING ALL FIGURES")
    print("="*80)

    # Figure 1: Cumulative Mass Curve
    print("\n[1/5] Generating Figure 1: Cumulative Mass Curve...")
    plot_cumulative_mass_curve(
        results, budgets,
        str(output_path / 'figure1_cumulative_mass.png')
    )

    # Figure 2: Gold Coverage CDF
    print("[2/5] Generating Figure 2: Gold Coverage CDF...")
    plot_gold_coverage_cdf(
        results, budgets,
        str(output_path / 'figure2_gold_coverage.png')
    )

    # Figure 3: Calibration Curve
    print("[3/5] Generating Figure 3: Calibration Curve...")
    plot_calibration_curve(
        results, budgets,
        str(output_path / 'figure3_calibration.png')
    )

    # Figure 4: Support Size vs Rank
    print("[4/5] Generating Figure 4: Support Size vs Rank...")
    plot_support_vs_rank(
        results, budgets,
        str(output_path / 'figure4_support_vs_rank.png')
    )

    # 补充图：Entropy Distribution（⚠️ 非论文图：仅用于内部预览）
    print("[5/5] Generating Supplemental Figure: Entropy Distribution...")
    print("  ⚠️  WARNING: This figure uses simulated data and is NOT suitable for publication!")
    plot_entropy_distribution(
        results, budgets,
        str(output_path / 'figure_entropy_distribution_PREVIEW_ONLY.png')
    )

    print("\n" + "="*80)
    print(f"✅ ALL FIGURES SAVED TO {output_dir}")
    print("="*80)
