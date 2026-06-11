"""
Core Metrics for Token-Level Probability Distribution Analysis

Implementing 8 key metrics:
1. Entropy & Effective Support Size
2. Gold Token Statistics (rank, probability, MRR)
3. Cumulative Mass Concentration
4. Calibration (ECE)
5. JS/KL Divergence

Author: DTAP Team
Date: 2025-03-25
"""

import torch
import numpy as np
from typing import List, Tuple, Dict, Any
from scipy import stats


def compute_entropy(probs: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """
    计算 Shannon 熵

    H(p) = -Σ p(x) * log(p(x))

    Args:
        probs: [L, V] 或 [B, L, V]，预测概率分布
        eps: float，避免 log(0)

    Returns:
        entropy: [L] 或 [B, L]，每个位置的熵
    """
    # 避免数值问题
    log_probs = torch.log(probs + eps)

    # 计算熵
    entropy = -(probs * log_probs).sum(dim=-1)

    return entropy


def compute_effective_support_size(probs: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """
    计算有效支持集大小：N_eff = exp(H(p))

    含义：这个位置上"有效参与竞争"的 token 数量

    Args:
        probs: [L, V] 或 [B, L, V]，预测概率分布
        eps: float，避免 log(0)

    Returns:
        effective_support: [L] 或 [B, L]，有效支持集大小

    Example:
        如果分布很尖（p=[0.9, 0.05, 0.05]），N_eff ≈ 1.5
        如果分布很平（p=[0.33, 0.33, 0.34]），N_eff ≈ 3.0
    """
    entropy = compute_entropy(probs, eps)
    effective_support = torch.exp(entropy)

    return effective_support


def compute_gold_token_statistics(
    probs: torch.Tensor,
    gold_labels: torch.Tensor,
    eps: float = 1e-12
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    计算 gold token 的排名统计（修正版）

    使用严格大于 (>) 而非 >=，确保标准的 1-based rank

    Args:
        probs: [L, V]，预测概率
        gold_labels: [L]，真实标签
        eps: float，处理浮点精度

    Returns:
        gold_probs: [L]，gold token 的预测概率
        gold_ranks: [L]，gold token 的排名（1-based，标准定义）

    Example:
        probs = [[0.1, 0.6, 0.3],  # gold=1 → rank=1
                 [0.5, 0.2, 0.3],  # gold=0 → rank=1
                 [0.2, 0.4, 0.4]]  # gold=1 → rank=2
        gold_labels = [1, 0, 1]

        gold_probs = [0.6, 0.5, 0.4]
        gold_ranks = [1, 1, 2]
    """
    # 获取 gold token 的概率
    gold_probs = probs.gather(
        dim=-1,
        index=gold_labels.unsqueeze(-1)
    ).squeeze(-1)  # [L]

    # 计算严格大于 gold prob 的 token 数量（排除自身）
    # 使用 eps 避免浮点并列导致的 rank 偏大
    greater_mask = probs > (gold_probs.unsqueeze(-1) + eps)
    gold_ranks = greater_mask.sum(dim=-1) + 1  # [L]

    return gold_probs, gold_ranks


def compute_cumulative_mass(
    probs: torch.Tensor,
    top_k: List[int]
) -> Dict[int, torch.Tensor]:
    """
    计算 top-k 累积概率质量

    Args:
        probs: [L, V] 或 [B, L, V]，预测概率
        top_k: list of int，要统计的 k 值

    Returns:
        cumulative_mass: dict, {k: average_cumulative_mass}
            每个位置 top-k 的累积概率质量

    Example:
        probs = [[0.5, 0.3, 0.2],  # top-1: 0.5, top-2: 0.8
                 [0.4, 0.4, 0.2]]  # top-1: 0.4, top-2: 0.8

        cumulative_mass[1] = [0.5, 0.4].mean() = 0.45
        cumulative_mass[2] = [0.8, 0.8].mean() = 0.8
    """
    cumulative_mass = {}

    for k in top_k:
        # Top-k 概率
        topk_probs, _ = torch.topk(
            probs,
            k=min(k, probs.shape[-1]),
            dim=-1
        )

        # 累积质量
        mass = topk_probs.sum(dim=-1)  # [L] 或 [B, L]

        cumulative_mass[k] = mass

    return cumulative_mass


def compute_global_calibration(
    all_conf: List[np.ndarray],
    all_correct: List[np.ndarray],
    num_bins: int = 10
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """
    计算标准的 Expected Calibration Error (ECE)

    按样本数加权的 bin-wise calibration error（全局聚合版）

    Args:
        all_conf: list of array，所有 valid token 的 top-1 概率
        all_correct: list of array，所有 valid token 的正确性 (0/1)
        num_bins: int，bin 数量

    Returns:
        ece: float，全局 ECE
        prob_true: array, 每个 bin 的真实准确率
        prob_pred: array, 每个 bin 的平均置信度
        bin_counts: array, 每个 bin 的样本数

    Reference:
        Naeini, K., et al. "Uncertainty quantification for deep learning."
        NeurIPS 2015.
    """
    # 转换为 numpy 并确保至少是1维数组
    all_conf = np.concatenate([
        np.atleast_1d(c) if isinstance(c, np.ndarray) else np.atleast_1d(np.array(c))
        for c in all_conf
    ])
    all_correct = np.concatenate([
        np.atleast_1d(c) if isinstance(c, np.ndarray) else np.atleast_1d(np.array(c))
        for c in all_correct
    ])

    # 分 bin
    bin_boundaries = np.linspace(0, 1, num_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]

    prob_true = []
    prob_pred = []
    bin_counts = []
    ece = 0.0

    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        # 在 bin 中的样本（第一个 bin 用 >=，最后一个 bin 用 <=，中间用 > & <=）
        if bin_lower == 0.0:
            # 第一个 bin：[0, bin_upper]
            in_bin = (all_conf >= bin_lower) & (all_conf <= bin_upper)
        elif bin_upper == 1.0:
            # 最后一个 bin：(bin_lower, 1.0]
            in_bin = (all_conf > bin_lower) & (all_conf <= bin_upper)
        else:
            # 中间 bins：(bin_lower, bin_upper]
            in_bin = (all_conf > bin_lower) & (all_conf <= bin_upper)

        count = in_bin.sum()

        if count > 0:
            # Bin 中的准确率和置信度
            accuracy = all_correct[in_bin].mean()
            avg_confidence = all_conf[in_bin].mean()

            prob_true.append(accuracy)
            prob_pred.append(avg_confidence)
            bin_counts.append(count)

            # 加权误差（按样本数加权）
            weight = count / len(all_conf)
            ece += weight * np.abs(accuracy - avg_confidence)
        else:
            # 空 bin 也记录，方便绘图
            prob_true.append(0.0)
            prob_pred.append((bin_lower + bin_upper) / 2)
            bin_counts.append(0)

    return ece, np.array(prob_true), np.array(prob_pred), np.array(bin_counts)


def compute_js_divergence(
    p: torch.Tensor,
    q: torch.Tensor,
    eps: float = 1e-12
) -> torch.Tensor:
    """
    计算 Jensen-Shannon 散度

    JS(p || q) = 0.5 * KL(p || m) + 0.5 * KL(q || m)
    where m = 0.5 * (p + q)

    JS 散度的优点：
    - 对称性：JS(p || q) = JS(q || p)
    - 有界性：JS(p || q) ∈ [0, log(2)]
    - 数值稳定性

    Args:
        p: [L, V]，分布 1
        q: [L, V]，分布 2
        eps: float，避免数值问题

    Returns:
        js_div: [L]，JS 散度

    Example:
        p = [0.5, 0.3, 0.2]
        q = [0.4, 0.4, 0.2]

        m = [0.45, 0.35, 0.2]
        KL(p || m) ≈ 0.012
        KL(q || m) ≈ 0.008
        JS(p || q) ≈ 0.01
    """
    # 平均分布
    m = (p + q) / 2.0

    # KL 散度：KL(p || q) = Σ p(x) * log(p(x) / q(x))
    kl_p_m = (p * torch.log((p + eps) / (m + eps))).sum(dim=-1)
    kl_q_m = (q * torch.log((q + eps) / (m + eps))).sum(dim=-1)

    # JS 散度
    js_div = (kl_p_m + kl_q_m) / 2.0

    return js_div


def compute_kl_divergence(
    p: torch.Tensor,
    q: torch.Tensor,
    eps: float = 1e-12
) -> torch.Tensor:
    """
    计算 KL 散度（Kullback-Leibler divergence）

    KL(p || q) = Σ p(x) * log(p(x) / q(x))

    注意：KL 散度不对称，KL(p || q) ≠ KL(q || p)

    Args:
        p: [L, V]，分布 1
        q: [L, V]，分布 2
        eps: float，避免数值问题

    Returns:
        kl_div: [L]，KL 散度

    Example:
        p = [0.5, 0.3, 0.2]
        q = [0.4, 0.4, 0.2]

        KL(p || q) ≈ 0.012
        KL(q || p) ≈ 0.015
    """
    kl_div = (p * torch.log((p + eps) / (q + eps))).sum(dim=-1)
    return kl_div


# ============================================================================
# 高级统计函数
# ============================================================================

def compute_mrr(gold_ranks: List[int]) -> float:
    """
    计算 Mean Reciprocal Rank

    MRR = mean(1 / rank)

    Args:
        gold_ranks: list of int，gold token 的排名

    Returns:
        mrr: float，MRR 分数

    Example:
        gold_ranks = [1, 5, 10, 3]

        MRR = (1/1 + 1/5 + 1/10 + 1/3) / 4 ≈ 0.45
    """
    valid_ranks = [r for r in gold_ranks if r > 0]

    if len(valid_ranks) == 0:
        return 0.0

    mrr = np.mean([1.0 / rank for rank in valid_ranks])

    return mrr


def compute_coverage_at_k(gold_ranks: List[int], k: int) -> float:
    """
    计算 top-k 覆盖率

    Coverage = P(rank <= k)

    Args:
        gold_ranks: list of int，gold token 的排名
        k: int，阈值

    Returns:
        coverage: float，覆盖率

    Example:
        gold_ranks = [1, 5, 10, 3, 20]

        coverage at k=5 = 3/5 = 0.6
        coverage at k=10 = 4/5 = 0.8
    """
    if len(gold_ranks) == 0:
        return 0.0

    coverage = np.mean([rank <= k for rank in gold_ranks])

    return coverage


# ============================================================================
# 统计检验函数
# ============================================================================

def paired_t_test(
    values_a: List[float],
    values_b: List[float],
    alpha: float = 0.05
) -> Dict[str, Any]:
    """
    配对 t 检验（用于对比两个方法）

    H0: 两个方法的均值相同
    H1: 两个方法的均值不同

    Args:
        values_a: list of float，方法 A 的值
        values_b: list of float，方法 B 的值
        alpha: float，显著性水平

    Returns:
        result: dict，包含统计量、p-value、是否显著
    """
    if len(values_a) != len(values_b):
        raise ValueError(f"Sample sizes must match: {len(values_a)} vs {len(values_b)}")

    # 配对 t 检验
    t_statistic, p_value = stats.ttest_rel(values_a, values_b)

    # 是否显著
    is_significant = p_value < alpha

    # 效应量（Cohen's d）
    diff = np.array(values_a) - np.array(values_b)
    cohen_d = np.mean(diff) / np.std(diff, ddof=1)

    result = {
        't_statistic': t_statistic,
        'p_value': p_value,
        'is_significant': is_significant,
        'cohen_d': cohen_d,
        'mean_a': np.mean(values_a),
        'mean_b': np.mean(values_b),
        'std_a': np.std(values_a, ddof=1),
        'std_b': np.std(values_b, ddof=1),
    }

    return result


def wilcoxon_signed_rank_test(
    values_a: List[float],
    values_b: List[float],
    alpha: float = 0.05
) -> Dict[str, Any]:
    """
    Wilcoxon 符号秩检验（非参数配对检验）

    适用场景：
    - 数据不满足正态分布
    - 样本量较小

    Args:
        values_a: list of float，方法 A 的值
        values_b: list of float，方法 B 的值
        alpha: float，显著性水平

    Returns:
        result: dict，包含统计量、p-value、是否显著
    """
    if len(values_a) != len(values_b):
        raise ValueError(f"Sample sizes must match: {len(values_a)} vs {len(values_b)}")

    # Wilcoxon 符号秩检验
    statistic, p_value = stats.wilcoxon(values_a, values_b)

    # 是否显著
    is_significant = p_value < alpha

    # 中位数
    median_a = np.median(values_a)
    median_b = np.median(values_b)

    result = {
        'statistic': statistic,
        'p_value': p_value,
        'is_significant': is_significant,
        'median_a': median_a,
        'median_b': median_b,
    }

    return result


# ============================================================================
# 测试函数
# ============================================================================

def test_gold_rank_calculation():
    """测试 gold rank 计算正确性"""
    print("\n" + "="*60)
    print("Testing Gold Rank Calculation")
    print("="*60)

    # 测试用例 1：简单情况
    probs1 = torch.tensor([
        [0.1, 0.6, 0.3],  # gold=1 → rank=1
        [0.5, 0.2, 0.3],  # gold=0 → rank=1
        [0.2, 0.4, 0.4],  # gold=1 → rank=2
    ])
    gold_labels1 = torch.tensor([1, 0, 1])

    gold_probs1, gold_ranks1 = compute_gold_token_statistics(
        probs1, gold_labels1
    )

    print("\n[Test 1] Simple case:")
    print(f"Gold probs: {gold_probs1.numpy()}")
    print(f"Gold ranks: {gold_ranks1.numpy()}")
    print(f"Expected: probs=[0.6, 0.5, 0.4], ranks=[1, 1, 2]")

    assert torch.allclose(gold_probs1, torch.tensor([0.6, 0.5, 0.4]))
    assert torch.all(gold_ranks1 == torch.tensor([1, 1, 2]))
    print("✅ Test 1 passed!")

    # 测试用例 2：浮点精度
    probs2 = torch.tensor([
        [0.333333, 0.333333, 0.333334],  # gold=2 → rank=1
    ])
    gold_labels2 = torch.tensor([2])

    gold_probs2, gold_ranks2 = compute_gold_token_statistics(
        probs2, gold_labels2
    )

    print("\n[Test 2] Floating point precision:")
    print(f"Gold probs: {gold_probs2.numpy()}")
    print(f"Gold ranks: {gold_ranks2.numpy()}")
    print(f"Expected: rank=1")

    assert gold_ranks2.item() == 1
    print("✅ Test 2 passed!")

    # 测试用例 3：并列概率
    probs3 = torch.tensor([
        [0.3, 0.3, 0.4],  # gold=0 或 1 → rank=2
    ])
    gold_labels3 = torch.tensor([0])

    gold_probs3, gold_ranks3 = compute_gold_token_statistics(
        probs3, gold_labels3
    )

    print("\n[Test 3] Tied probabilities:")
    print(f"Gold probs: {gold_probs3.numpy()}")
    print(f"Gold ranks: {gold_ranks3.numpy()}")
    print(f"Expected: rank=2")

    assert gold_ranks3.item() == 2
    print("✅ Test 3 passed!")

    print("\n✅ All gold rank tests passed!")


def test_effective_support_size():
    """测试有效支持集大小计算"""
    print("\n" + "="*60)
    print("Testing Effective Support Size")
    print("="*60)

    # 测试用例 1：尖锐分布
    probs1 = torch.tensor([[0.9, 0.05, 0.05]])
    support1 = compute_effective_support_size(probs1)

    print("\n[Test 1] Sharp distribution:")
    print(f"Probs: {probs1.numpy()}")
    print(f"Support size: {support1.numpy()}")
    print(f"Expected: ~1.5 (very sharp)")

    assert support1.item() < 2.0
    print("✅ Test 1 passed!")

    # 测试用例 2：平坦分布
    probs2 = torch.tensor([[0.33, 0.33, 0.34]])
    support2 = compute_effective_support_size(probs2)

    print("\n[Test 2] Flat distribution:")
    print(f"Probs: {probs2.numpy()}")
    print(f"Support size: {support2.numpy()}")
    print(f"Expected: ~3.0 (very flat)")

    assert support2.item() > 2.5 and support2.item() < 3.5
    print("✅ Test 2 passed!")

    print("\n✅ All effective support size tests passed!")


def test_js_divergence():
    """测试 JS 散度计算"""
    print("\n" + "="*60)
    print("Testing JS Divergence")
    print("="*60)

    # 测试用例 1：对称性
    p = torch.tensor([[0.5, 0.3, 0.2]])
    q = torch.tensor([[0.4, 0.4, 0.2]])

    js_pq = compute_js_divergence(p, q)
    js_qp = compute_js_divergence(q, p)

    print("\n[Test 1] Symmetry:")
    print(f"JS(p || q): {js_pq.numpy()}")
    print(f"JS(q || p): {js_qp.numpy()}")
    print(f"Expected: JS(p || q) = JS(q || p)")

    assert torch.allclose(js_pq, js_qp, atol=1e-6)
    print("✅ Test 1 passed!")

    # 测试用例 2：非负性
    assert js_pq.item() >= 0
    print("✅ Test 2 passed (non-negativity)!")

    # 测试用例 3：相同分布
    js_pp = compute_js_divergence(p, p)

    print("\n[Test 3] Identical distributions:")
    print(f"JS(p || p): {js_pp.numpy()}")
    print(f"Expected: ~0.0")

    assert js_pp.item() < 1e-6
    print("✅ Test 3 passed!")

    print("\n✅ All JS divergence tests passed!")


if __name__ == "__main__":
    # 运行所有测试
    test_gold_rank_calculation()
    test_effective_support_size()
    test_js_divergence()

    print("\n" + "="*60)
    print("✅ ALL TESTS PASSED!")
    print("="*60)
