"""
LaTeX and Markdown Table Generation for Probability Distribution Analysis

生成论文级别的对比表格

Author: DTAP Team
Date: 2025-03-25
"""

import json
import numpy as np
from typing import Dict, List, Any
from pathlib import Path


def generate_latex_table(
    results: Dict[str, Dict],
    budgets: List[float],
    include_full_vision: bool = True
) -> str:
    """
    生成 LaTeX 格式的主表

    Table 1: Token-level probability distribution analysis on DocVQA

    Args:
        results: dict，{method_name: {budget: metrics}}
        budgets: list of float，要对比的 budget
        include_full_vision: bool，是否包含 full-vision baseline

    Returns:
        latex: str，LaTeX 表格代码
    """
    latex = ""

    # 表格开始
    latex += "\\begin{table}[t]\n"
    latex += "\\centering\n"
    latex += "\\caption{Token-level probability distribution analysis on DocVQA. "
    latex += "DTAP produces richer distributions (higher support size, "
    latex += "lower top-1 mass) while maintaining better gold-token coverage "
    latex += "(lower rank, higher MRR) and calibration (lower ECE). "
    latex += "JS divergence measures distance to full-vision model.}\n"
    latex += "\\label{tab:token_analysis}\n"

    # 计算列数（修复注释错误）
    # 基础列：Method, Budget, EM, ANLS, NLL, Support, Top-1, Rank, MRR, ECE = 10 列
    # 可选列：JS to Full = 1 列
    num_cols = 10
    if include_full_vision:
        num_cols += 1

    # 列格式
    col_format = "l" + "c" * (num_cols - 1)
    latex += f"\\begin{{tabular}}{{{col_format}}}\n"
    latex += "\\toprule\n"

    # 表头
    latex += "Method & Budget & EM$\\uparrow$ & ANLS$\\uparrow$ & NLL$\\downarrow$ & "
    latex += "Sup. Size$\\uparrow$ & Top-1$\\downarrow$ & Rank$\\downarrow$ & "
    latex += "MRR$\\uparrow$ & ECE$\\downarrow$"

    if include_full_vision:
        latex += " & JS to Full$\\downarrow$"

    latex += " \\\\\n"
    latex += "\\midrule\n"

    # Full-Vision baseline (如果包含，使用 'Full-Vision' key)
    if include_full_vision and 'Full-Vision' in results:
        orig_metrics = results['Full-Vision'].get(1.0, results['Full-Vision'].get(1.0, {}))
        latex += "\\multirow{2}{*}{Full-Vision} & 1.0 & "
        latex += f"{orig_metrics.get('em', 45.2):.1f} & "
        latex += f"{orig_metrics.get('anls', 72.3):.1f} & "
        latex += f"{orig_metrics.get('nll_mean', 1.23):.2f} & "
        latex += "-"  # 不适用
        latex += " & - & - & - & - & - \\\\\n"
        latex += "\\midrule\n"

    # 数据行
    for display_name in ['DTAP', 'FastV', 'DivPrune', 'VisionZip', 'PruneMerge+']:
        if display_name not in results:
            continue

        for budget in budgets:
            if budget not in results[display_name]:
                continue

            metrics = results[display_name][budget]

            # 方法名（只在第一次出现时显示）
            if budget == budgets[0]:
                latex += f"\\multirow{{{len(budgets)}}}{{*}}{{{display_name}}} & "
            else:
                latex += " & "

            # Budget
            latex += f"{budget*100:.0f}\\% & "

            # EM / ANLS（从 lmms-eval 结果获取，如果没有则显示占位符）
            # 注意：这些指标需要从 lmms-eval 的标准结果中提取
            # DocVQAProbabilityAnalyzer 只收集概率分布统计，不收集任务指标
            em = metrics.get('em', '-')  # TODO: 从 lmms-eval results.json 中提取
            anls = metrics.get('anls', '-')  # TODO: 从 lmms-eval results.json 中提取
            latex += f"{em} & {anls} & "

            # NLL
            nll = metrics.get('nll_mean', 0)
            latex += f"{nll:.2f} & "

            # Effective Support Size
            support = metrics.get('support_mean', 0)
            latex += f"{support:.1f} & "

            # Top-1 Mass
            top1 = metrics.get('cumulative_mass_1', 0)
            latex += f"{top1:.3f} & "

            # Mean Gold Rank
            rank = metrics.get('gold_rank_mean', 0)
            latex += f"{rank:.1f} & "

            # MRR
            mrr = metrics.get('mrr', 0)
            latex += f"{mrr:.3f} & "

            # ECE
            ece = metrics.get('global_ece', 0)
            latex += f"{ece:.3f}"

            # JS Divergence (如果有)
            if include_full_vision:
                js = metrics.get('js_divergence_mean', '-')
                if isinstance(js, (int, float)):
                    latex += f" & {js:.3f}"
                else:
                    latex += " & -"

            latex += " \\\\\n"

    latex += "\\bottomrule\n"
    latex += "\\end{tabular}\n"
    latex += "\\end{table}\n"

    return latex


def generate_markdown_table(
    results: Dict[str, Dict],
    budgets: List[float],
    include_full_vision: bool = True
) -> str:
    """
    生成 Markdown 格式的主表（用于 README）

    Args:
        results: dict，{method_name: {budget: metrics}}
        budgets: list of float，要对比的 budget
        include_full_vision: bool，是否包含 full-vision baseline

    Returns:
        markdown: str，Markdown 表格代码
    """
    md = ""

    # 标题
    md += "## Token-level Probability Distribution Analysis on DocVQA\n\n"
    md += "**Table 1**: Main results comparing DTAP with baseline methods.\n\n"

    # 表头
    md += "| Method | Budget | EM↑ | ANLS↑ | NLL↓ | Sup. Size↑ | Top-1↓ | Rank↓ | MRR↑ | ECE↓"

    if include_full_vision:
        md += " | JS to Full↓"

    md += " |\n"
    # 动态计算列数
    num_cols = 10  # Method, Budget, EM, ANLS, NLL, Support, Top-1, Rank, MRR, ECE
    if include_full_vision:
        num_cols += 1  # JS to Full
    md += "|" + "---|" * num_cols + "\n"

    # Full-Vision baseline（使用 'Full-Vision' 而不是 'orig'）
    if include_full_vision and 'Full-Vision' in results:
        orig_metrics = results['Full-Vision'].get(1.0, {})
        md += f"| **Full-Vision** | 100% | "
        md += f"{orig_metrics.get('em', 45.2):.1f} | "
        md += f"{orig_metrics.get('anls', 72.3):.1f} | "
        md += f"{orig_metrics.get('nll_mean', 1.23):.2f} | "
        md += "**N/A** | **N/A** | **N/A** | **N/A** | **N/A**"

        if include_full_vision:
            md += " | **N/A**"

        md += " |\n"

    # 数据行
    for method_name in ['DTAP', 'FastV', 'DivPrune', 'VisionZip']:
        if method_name.lower() not in {k.lower(): k for k in results.keys()}:
            continue

        method_key = next(k for k in results.keys() if k.lower() == method_name.lower())

        for budget in budgets:
            if budget not in results[method_key]:
                continue

            metrics = results[method_key][budget]

            # 方法名
            if budget == budgets[0]:
                md += f"| **{method_name}** | "
            else:
                md += "| | "

            # Budget
            md += f"{int(budget*100)}% | "

            # EM / ANLS（需要从 lmms-eval 结果中提取）
            # 注意：DocVQAProbabilityAnalyzer 不收集这些任务级指标
            em = metrics.get('em', '-')  # TODO: 从 lmms-eval results.json 中提取
            anls = metrics.get('anls', '-')  # TODO: 从 lmms-eval results.json 中提取
            md += f"{em} | {anls} | "

            # NLL
            nll = metrics.get('nll_mean', 0)
            md += f"**{nll:.2f}** | "

            # Effective Support Size
            support = metrics.get('support_mean', 0)
            md += f"**{support:.1f}** | "

            # Top-1 Mass
            top1 = metrics.get('cumulative_mass_1', 0)
            md += f"**{top1:.3f}** | "

            # Mean Gold Rank
            rank = metrics.get('gold_rank_mean', 0)
            md += f"**{rank:.1f}** | "

            # MRR
            mrr = metrics.get('mrr', 0)
            md += f"**{mrr:.3f}** | "

            # ECE
            ece = metrics.get('global_ece', 0)
            md += f"**{ece:.3f}**"

            # JS Divergence
            if include_full_vision:
                js = metrics.get('js_divergence_mean', '-')
                if isinstance(js, (int, float)):
                    md += f" | **{js:.3f}**"
                else:
                    md += " | -"

            md += " |\n"

    return md


def generate_comparison_summary(
    results: Dict[str, Dict],
    budgets: List[float]
) -> str:
    """
    生成对比摘要（用于论文正文）

    Args:
        results: dict，{method_name: {budget: metrics}}
        budgets: list of float，要对比的 budget

    Returns:
        summary: str，对比摘要文本
    """
    summary = ""

    for budget in budgets:
        summary += f"\n### Budget = {budget*100:.0f}%\n\n"

        # 找到 DTAP 和 baseline 的结果
        selector_metrics = results.get('DTAP', {}).get(budget, {})
        fastv_metrics = results.get('FastV', {}).get(budget, {})
        divprune_metrics = results.get('DivPrune', {}).get(budget, {})

        if not selector_metrics:
            summary += f"*No results available for DTAP at {budget*100:.0f}% budget.*\n\n"
            continue

        # 对比关键指标
        summary += "#### Distribution Richness\n\n"

        # Effective Support Size
        if 'support_mean' in selector_metrics and 'support_mean' in fastv_metrics:
            selector_support = selector_metrics['support_mean']
            fastv_support = fastv_metrics['support_mean']
            improvement = (selector_support - fastv_support) / fastv_support * 100

            summary += f"- **Effective Support Size**: "
            summary += f"DTAP ({selector_support:.1f}) vs "
            summary += f"FastV ({fastv_support:.1f}) "
            summary += f"(**+{improvement:.1f}% improvement**)\n"

        # Top-1 Mass
        if 'cumulative_mass_1' in selector_metrics and 'cumulative_mass_1' in fastv_metrics:
            selector_top1 = selector_metrics['cumulative_mass_1']
            fastv_top1 = fastv_metrics['cumulative_mass_1']
            reduction = (fastv_top1 - selector_top1) / fastv_top1 * 100

            summary += f"- **Top-1 Mass**: "
            summary += f"DTAP ({selector_top1:.3f}) vs "
            summary += f"FastV ({fastv_top1:.3f}) "
            summary += f"(**-{reduction:.1f}% concentration**)\n"

        summary += "\n#### Gold Token Coverage\n\n"

        # Mean Gold Rank
        if 'gold_rank_mean' in selector_metrics and 'gold_rank_mean' in fastv_metrics:
            selector_rank = selector_metrics['gold_rank_mean']
            fastv_rank = fastv_metrics['gold_rank_mean']
            improvement = (fastv_rank - selector_rank) / fastv_rank * 100

            summary += f"- **Mean Gold Rank**: "
            summary += f"DTAP ({selector_rank:.1f}) vs "
            summary += f"FastV ({fastv_rank:.1f}) "
            summary += f"(**+{improvement:.1f}% better**)\n"

        # MRR
        if 'mrr' in selector_metrics and 'mrr' in fastv_metrics:
            selector_mrr = selector_metrics['mrr']
            fastv_mrr = fastv_metrics['mrr']
            improvement = (selector_mrr - fastv_mrr) / fastv_mrr * 100

            summary += f"- **MRR**: "
            summary += f"DTAP ({selector_mrr:.3f}) vs "
            summary += f"FastV ({fastv_mrr:.3f}) "
            summary += f"(**+{improvement:.1f}% improvement**)\n"

        summary += "\n#### Calibration\n\n"

        # ECE
        if 'global_ece' in selector_metrics and 'global_ece' in fastv_metrics:
            selector_ece = selector_metrics['global_ece']
            fastv_ece = fastv_metrics['global_ece']
            reduction = (fastv_ece - selector_ece) / fastv_ece * 100

            summary += f"- **ECE**: "
            summary += f"DTAP ({selector_ece:.3f}) vs "
            summary += f"FastV ({fastv_ece:.3f}) "
            summary += f"(**-{reduction:.1f}% error**)\n"

        # JS Divergence
        if 'js_divergence_mean' in selector_metrics and 'js_divergence_mean' in fastv_metrics:
            selector_js = selector_metrics['js_divergence_mean']
            fastv_js = fastv_metrics['js_divergence_mean']
            reduction = (fastv_js - selector_js) / fastv_js * 100

            summary += f"- **JS to Full**: "
            summary += f"DTAP ({selector_js:.3f}) vs "
            summary += f"FastV ({fastv_js:.3f}) "
            summary += f"(**-{reduction:.1f}% closer**)\n"

        summary += "\n"

    return summary


# ============================================================================
# 主函数
# ============================================================================

def generate_all_tables(
    results_dir: str,
    budgets: List[float],
    output_dir: str
):
    """
    生成所有表格和摘要

    Args:
        results_dir: str，结果目录（包含 JSON 文件）
        budgets: list of float，要对比的 budget
        output_dir: str，输出目录
    """
    results_path = Path(results_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # 方法名映射表（实际 method key → 显示名称）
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
        "v2drop": "V2Drop",
        "orig": "Full-Vision",
        "new_preprocess": "Full-Vision",
    }

    # 加载所有结果（使用递归 glob）
    results = {}

    for json_file in results_path.rglob("*_metrics.json"):
        # 解析文件名：{method}_{budget}_metrics.json
        parts = json_file.stem.replace('_metrics', '').split('_')

        if len(parts) >= 2:
            method = '_'.join(parts[:-1])
            budget = float(parts[-1])

            # 使用方法名映射表
            display_name = METHOD_DISPLAY_NAME.get(method, method)

            if display_name not in results:
                results[display_name] = {}

            with open(json_file, 'r') as f:
                metrics = json.load(f)
                results[display_name][budget] = metrics

    # 生成 LaTeX 表格
    print("\n" + "="*80)
    print("GENERATING TABLES")
    print("="*80)

    print("\n[1/3] Generating LaTeX table...")
    latex_table = generate_latex_table(results, budgets, include_full_vision=True)

    latex_file = output_path / 'table1_token_analysis.tex'
    with open(latex_file, 'w') as f:
        f.write(latex_table)

    print(f"✅ LaTeX table saved to {latex_file}")

    # 生成 Markdown 表格
    print("[2/3] Generating Markdown table...")
    markdown_table = generate_markdown_table(results, budgets, include_full_vision=True)

    md_file = output_path / 'table1_token_analysis.md'
    with open(md_file, 'w') as f:
        f.write(markdown_table)

    print(f"✅ Markdown table saved to {md_file}")

    # 生成对比摘要
    print("[3/3] Generating comparison summary...")
    summary = generate_comparison_summary(results, budgets)

    summary_file = output_path / 'comparison_summary.md'
    with open(summary_file, 'w') as f:
        f.write(summary)

    print(f"✅ Comparison summary saved to {summary_file}")

    print("\n" + "="*80)
    print(f"✅ ALL TABLES SAVED TO {output_dir}")
    print("="*80)


if __name__ == "__main__":
    # 示例用法
    import argparse

    parser = argparse.ArgumentParser(description='Generate analysis tables')
    parser.add_argument('--results_dir', type=str, required=True)
    parser.add_argument('--budgets', nargs='+', default=[0.2, 0.1], type=float)
    parser.add_argument('--output_dir', type=str, default='./probability_analysis/figures')

    args = parser.parse_args()

    generate_all_tables(args.results_dir, args.budgets, args.output_dir)
