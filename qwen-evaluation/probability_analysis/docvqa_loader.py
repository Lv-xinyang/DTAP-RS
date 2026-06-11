"""
DocVQA Probability Distribution Analyzer

按 token 位置聚合的分析器，统一统计口径

Author: DTAP Team
Date: 2025-03-25
"""

import torch
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from pathlib import Path
import json

try:
    # 作为包导入时使用相对导入
    from .core_metrics import (
        compute_entropy,
        compute_effective_support_size,
        compute_gold_token_statistics,
        compute_cumulative_mass,
        compute_global_calibration,
        compute_js_divergence,
        compute_kl_divergence,
        compute_mrr,
        compute_coverage_at_k,
    )
except ImportError:
    # 直接导入时使用绝对导入
    from probability_analysis.core_metrics import (
        compute_entropy,
        compute_effective_support_size,
        compute_gold_token_statistics,
        compute_cumulative_mass,
        compute_global_calibration,
        compute_js_divergence,
        compute_kl_divergence,
        compute_mrr,
        compute_coverage_at_k,
    )


class DocVQAProbabilityAnalyzer:
    """
    DocVQA 概率分布分析器

    按 token 位置聚合，统一统计口径：
    - 只统计 response tokens (labels != -100)
    - 所有指标按 token 位置聚合（不按 sample）
    - 支持多 budget 分析
    """

    def __init__(
        self,
        method_name: str,
        budget: float,
        output_dir: str = "./probability_analysis/results"
    ):
        """
        初始化分析器

        Args:
            method_name: str，方法名称（如 "selector", "fastv"）
            budget: float，budget（如 0.2, 0.1）
            output_dir: str，输出目录
        """
        self.method_name = method_name
        self.budget = budget
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # 收集的数据（所有 token 位置）
        self.collected_data = {
            'entropies': [],
            'support_sizes': [],
            'gold_probs': [],
            'gold_ranks': [],
            'confidences': [],
            'correct': [],
            'cumulative_mass': {k: [] for k in [1, 5, 10, 20, 50]},
            'nlls': [],  # Negative log-likelihood
            'num_samples': 0,
            'num_tokens': 0,
        }

    def collect_from_batch(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        teacher_logits: Optional[torch.Tensor] = None
    ):
        """
        从单个 batch 收集统计数据

        Args:
            logits: [B, L, V]，模型输出的 logits
            labels: [B, L]，真实标签（-100 表示 ignore）
            teacher_logits: Optional [B, L, V]，teacher 的 logits（用于计算 JS/KL）
        """
        with torch.no_grad():
            # Shift 到 target 位置
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()

            # 只统计 response tokens
            valid_mask = (shift_labels != -100)

            if valid_mask.sum() == 0:
                return  # 没有 response tokens

            # ===== 1. 计算概率分布 =====
            probs = torch.softmax(shift_logits, dim=-1)  # [B, L, V]

            # 提取 valid tokens
            valid_probs = probs[valid_mask]  # [L_valid, V]
            valid_labels = shift_labels[valid_mask]  # [L_valid]

            # ===== 2. Entropy & Effective Support Size =====
            entropies = compute_entropy(valid_probs)  # [L_valid]
            support_sizes = compute_effective_support_size(valid_probs)  # [L_valid]

            self.collected_data['entropies'].extend(entropies.cpu().tolist())
            self.collected_data['support_sizes'].extend(support_sizes.cpu().tolist())

            # ===== 3. Gold Token Statistics =====
            gold_probs, gold_ranks = compute_gold_token_statistics(
                valid_probs, valid_labels
            )

            self.collected_data['gold_probs'].extend(gold_probs.cpu().tolist())
            self.collected_data['gold_ranks'].extend(gold_ranks.cpu().tolist())

            # ===== 4. Calibration =====
            top1_probs = probs.max(dim=-1)[0]  # [B, L]
            top1_preds = probs.argmax(dim=-1)  # [B, L]
            correct = (top1_preds == shift_labels).float()  # [B, L]

            valid_conf = top1_probs[valid_mask]
            valid_corr = correct[valid_mask]

            self.collected_data['confidences'].extend(valid_conf.cpu().tolist())
            self.collected_data['correct'].extend(valid_corr.cpu().tolist())

            # ===== 5. Cumulative Mass =====
            for k in self.collected_data['cumulative_mass'].keys():
                topk_probs, _ = torch.topk(valid_probs, k=min(k, valid_probs.shape[-1]), dim=-1)
                mass = topk_probs.sum(dim=-1)  # [L_valid]
                self.collected_data['cumulative_mass'][k].extend(mass.cpu().tolist())

            # ===== 6. NLL (Negative Log-Likelihood) =====
            log_probs = torch.log_softmax(shift_logits, dim=-1)

            # 正确的 NLL 计算：取 gold token 的负 log prob
            token_nll = -log_probs[valid_mask].gather(
                dim=-1,
                index=valid_labels.unsqueeze(-1)
            ).squeeze(-1)

            self.collected_data['nlls'].extend(token_nll.cpu().tolist())

            # ===== 7. JS/KL Divergence to Teacher (if provided) =====
            if teacher_logits is not None:
                shift_teacher_logits = teacher_logits[..., :-1, :].contiguous()
                teacher_probs = torch.softmax(shift_teacher_logits, dim=-1)
                valid_teacher_probs = teacher_probs[valid_mask]

                js_div = compute_js_divergence(valid_probs, valid_teacher_probs)
                kl_div = compute_kl_divergence(valid_probs, valid_teacher_probs)

                if 'js_divergences' not in self.collected_data:
                    self.collected_data['js_divergences'] = []
                    self.collected_data['kl_divergences'] = []

                self.collected_data['js_divergences'].extend(js_div.cpu().tolist())
                self.collected_data['kl_divergences'].extend(kl_div.cpu().tolist())

            # 更新计数
            self.collected_data['num_samples'] += logits.shape[0]
            self.collected_data['num_tokens'] += valid_mask.sum().item()

    def collect_from_generation(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        teacher_logits: Optional[torch.Tensor] = None
    ):
        """
        从 model.generate() 的输出收集统计数据

        与 collect_from_batch() 的区别：
        - collect_from_batch() 用于 teacher-forcing，需要 shift logits/labels
        - collect_from_generation() 用于 autoregressive generation，logits/labels 已经对齐

        Args:
            logits: [B, L, V]，每个生成token的logits（已对齐，不需要shift）
            labels: [B, L]，生成的token IDs（已对齐，不需要shift）
            teacher_logits: Optional [B, L, V]，teacher 的 logits（用于计算 JS/KL）
        """
        with torch.no_grad():
            # ===== 关键区别：这里不需要 shift =====
            # logits 和 labels 已经是对齐的：logits[i] 预测 labels[i]
            # 不需要 shift_logits = logits[..., :-1, :]
            # 不需要 shift_labels = labels[..., 1:]

            # 只统计 response tokens（过滤 padding）
            # 注意：生成的 tokens 中不应该有 -100，但为了保险起见
            valid_mask = (labels >= 0)  # 生成模式下使用 >=0 而不是 != -100

            if valid_mask.sum() == 0:
                return  # 没有 valid tokens

            # ===== 1. 计算概率分布 =====
            probs = torch.softmax(logits, dim=-1)  # [B, L, V]

            # 提取 valid tokens
            valid_probs = probs[valid_mask]  # [L_valid, V]
            valid_labels = labels[valid_mask]  # [L_valid]

            # ===== 2. Entropy & Effective Support Size =====
            entropies = compute_entropy(valid_probs)  # [L_valid]
            support_sizes = compute_effective_support_size(valid_probs)  # [L_valid]

            self.collected_data['entropies'].extend(entropies.cpu().tolist())
            self.collected_data['support_sizes'].extend(support_sizes.cpu().tolist())

            # ===== 3. Gold Token Statistics =====
            gold_probs, gold_ranks = compute_gold_token_statistics(
                valid_probs, valid_labels
            )

            self.collected_data['gold_probs'].extend(gold_probs.cpu().tolist())
            self.collected_data['gold_ranks'].extend(gold_ranks.cpu().tolist())

            # ===== 4. Calibration =====
            # 对于生成模式，top-1 概率就是生成的token的概率
            top1_probs = probs.max(dim=-1)[0]  # [B, L]
            top1_preds = probs.argmax(dim=-1)  # [B, L] - 修复：不要 [0]，保留 batch 维
            correct = (top1_preds == labels).float()  # [B, L]

            valid_conf = top1_probs[valid_mask]
            valid_corr = correct[valid_mask]

            self.collected_data['confidences'].extend(valid_conf.cpu().tolist())
            self.collected_data['correct'].extend(valid_corr.cpu().tolist())

            # ===== 5. Cumulative Mass =====
            for k in self.collected_data['cumulative_mass'].keys():
                topk_probs, _ = torch.topk(valid_probs, k=min(k, valid_probs.shape[-1]), dim=-1)
                mass = topk_probs.sum(dim=-1)  # [L_valid]
                self.collected_data['cumulative_mass'][k].extend(mass.cpu().tolist())

            # ===== 6. NLL (Negative Log-Likelihood) =====
            # 关键：直接取 gold token 的负 log prob，不需要 shift
            log_probs = torch.log_softmax(logits, dim=-1)
            token_nll = -log_probs[valid_mask].gather(
                dim=-1,
                index=valid_labels.unsqueeze(-1)
            ).squeeze(-1)

            self.collected_data['nlls'].extend(token_nll.cpu().tolist())

            # ===== 7. JS/KL Divergence to Teacher (if provided) =====
            if teacher_logits is not None:
                valid_teacher_probs = torch.softmax(teacher_logits, dim=-1)[valid_mask]

                js_div = compute_js_divergence(valid_probs, valid_teacher_probs)
                kl_div = compute_kl_divergence(valid_probs, valid_teacher_probs)

                if 'js_divergences' not in self.collected_data:
                    self.collected_data['js_divergences'] = []
                    self.collected_data['kl_divergences'] = []

                self.collected_data['js_divergences'].extend(js_div.cpu().tolist())
                self.collected_data['kl_divergences'].extend(kl_div.cpu().tolist())

            # 更新计数
            self.collected_data['num_samples'] += logits.shape[0]
            self.collected_data['num_tokens'] += valid_mask.sum().item()

    def compute_aggregated_metrics(self) -> Dict[str, Any]:
        """
        聚合所有数据，计算 8 个核心指标

        Returns:
            metrics: dict，包含所有统计指标
        """
        data = self.collected_data

        if data['num_tokens'] == 0:
            raise ValueError("No tokens collected! Please check if data collection was successful.")

        metrics = {}

        # ===== 1. Entropy =====
        metrics['entropy_mean'] = np.mean(data['entropies'])
        metrics['entropy_std'] = np.std(data['entropies'])
        metrics['entropy_median'] = np.median(data['entropies'])

        # ===== 2. Effective Support Size =====
        metrics['support_mean'] = np.mean(data['support_sizes'])
        metrics['support_std'] = np.std(data['support_sizes'])
        metrics['support_median'] = np.median(data['support_sizes'])

        # ===== 3. Gold Token Statistics =====
        metrics['gold_prob_mean'] = np.mean(data['gold_probs'])
        metrics['gold_prob_std'] = np.std(data['gold_probs'])

        metrics['gold_rank_mean'] = np.mean(data['gold_ranks'])
        metrics['gold_rank_std'] = np.std(data['gold_ranks'])
        metrics['gold_rank_median'] = np.median(data['gold_ranks'])

        # MRR
        metrics['mrr'] = compute_mrr(data['gold_ranks'])

        # Coverage at k
        for k in [1, 5, 10, 20, 50]:
            metrics[f'coverage_{k}'] = compute_coverage_at_k(data['gold_ranks'], k)

        # ===== 4. NLL =====
        metrics['nll_mean'] = np.mean(data['nlls'])
        metrics['nll_std'] = np.std(data['nlls'])

        # ===== 5. Calibration (ECE) =====
        global_ece, prob_true, prob_pred, bin_counts = compute_global_calibration(
            data['confidences'], data['correct'], num_bins=10
        )

        metrics['global_ece'] = global_ece
        metrics['prob_true'] = prob_true.tolist()
        metrics['prob_pred'] = prob_pred.tolist()
        metrics['bin_counts'] = bin_counts.tolist()

        # ===== 6. Cumulative Mass =====
        for k in data['cumulative_mass'].keys():
            metrics[f'cumulative_mass_{k}'] = np.mean(data['cumulative_mass'][k])
            metrics[f'cumulative_mass_{k}_std'] = np.std(data['cumulative_mass'][k])

        # ===== 7. JS/KL Divergence (if available) =====
        if 'js_divergences' in data and len(data['js_divergences']) > 0:
            metrics['js_divergence_mean'] = np.mean(data['js_divergences'])
            metrics['js_divergence_std'] = np.std(data['js_divergences'])

            metrics['kl_divergence_mean'] = np.mean(data['kl_divergences'])
            metrics['kl_divergence_std'] = np.std(data['kl_divergences'])

        # ===== 8. Metadata =====
        metrics['method'] = self.method_name
        metrics['budget'] = self.budget
        metrics['num_samples'] = data['num_samples']
        metrics['num_tokens'] = data['num_tokens']

        return metrics

    def save_results(self, metrics: Dict[str, Any]):
        """
        保存分析结果到 JSON

        Args:
            metrics: dict，聚合后的指标
        """
        output_file = self.output_dir / f"{self.method_name}_{self.budget}_metrics.json"

        with open(output_file, 'w') as f:
            json.dump(metrics, f, indent=2)

        print(f"✅ Results saved to {output_file}")

        # 打印摘要
        self._print_summary(metrics)

    def _print_summary(self, metrics: Dict[str, Any]):
        """打印分析摘要"""
        print("\n" + "="*80)
        print(f"PROBABILITY DISTRIBUTION ANALYSIS SUMMARY")
        print(f"Method: {metrics['method']}, Budget: {metrics['budget']}")
        print(f"Samples: {metrics['num_samples']}, Tokens: {metrics['num_tokens']}")
        print("="*80)

        print(f"\n{'Distribution Richness':<30}")
        print(f"  Entropy:              {metrics['entropy_mean']:.4f} ± {metrics['entropy_std']:.4f}")
        print(f"  Effective Support:    {metrics['support_mean']:.2f} ± {metrics['support_std']:.2f}")

        print(f"\n{'Probability Concentration':<30}")
        print(f"  Top-1 Mass:           {metrics['cumulative_mass_1']:.4f}")
        print(f"  Top-5 Mass:           {metrics['cumulative_mass_5']:.4f}")
        print(f"  Top-10 Mass:          {metrics['cumulative_mass_10']:.4f}")

        print(f"\n{'Gold Token Coverage':<30}")
        print(f"  Mean Gold Prob:       {metrics['gold_prob_mean']:.4f}")
        print(f"  Mean Gold Rank:       {metrics['gold_rank_mean']:.2f}")
        print(f"  MRR:                  {metrics['mrr']:.4f}")
        print(f"  Coverage @1:          {metrics['coverage_1']:.4f}")
        print(f"  Coverage @5:          {metrics['coverage_5']:.4f}")
        print(f"  Coverage @10:         {metrics['coverage_10']:.4f}")

        print(f"\n{'Calibration':<30}")
        print(f"  Global ECE:           {metrics['global_ece']:.4f}")

        print(f"\n{'Task Quality':<30}")
        print(f"  NLL:                  {metrics['nll_mean']:.4f}")

        if 'js_divergence_mean' in metrics:
            print(f"\n{'Divergence to Full-Vision':<30}")
            print(f"  JS Divergence:       {metrics['js_divergence_mean']:.4f}")
            print(f"  KL Divergence:       {metrics['kl_divergence_mean']:.4f}")

        print("="*80)

    def get_collected_data(self) -> Dict[str, Any]:
        """
        获取原始收集的数据（用于可视化）

        Returns:
            data: dict，包含所有原始统计数据
        """
        return self.collected_data.copy()


# ============================================================================
# 辅助函数
# ============================================================================

def load_metrics_from_json(json_path: str) -> Dict[str, Any]:
    """
    从 JSON 文件加载指标

    Args:
        json_path: str，JSON 文件路径

    Returns:
        metrics: dict，加载的指标
    """
    with open(json_path, 'r') as f:
        metrics = json.load(f)

    return metrics


def compare_methods(
    metrics_list: List[Dict[str, Any]],
    methods: List[str]
) -> Dict[str, Any]:
    """
    对比多个方法的指标

    Args:
        metrics_list: list of dict，每个方法的指标
        methods: list of str，方法名称

    Returns:
        comparison: dict，对比结果
    """
    comparison = {
        'methods': methods,
        'metrics': {}
    }

    # 提取关键指标
    key_metrics = [
        'entropy_mean',
        'support_mean',
        'cumulative_mass_1',
        'gold_rank_mean',
        'mrr',
        'global_ece',
        'nll_mean',
    ]

    if 'js_divergence_mean' in metrics_list[0]:
        key_metrics.append('js_divergence_mean')

    for metric_name in key_metrics:
        comparison['metrics'][metric_name] = [
            m.get(metric_name, None) for m in metrics_list
        ]

    return comparison
