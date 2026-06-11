"""
Extract EM/ANLS from lmms-eval results and merge into probability analysis metrics

从 lmms-eval 的 results.json 中提取 EM 和 ANLS 指标，并合并到 probability analysis 的 metrics 文件中
"""

import json
import argparse
from pathlib import Path
from typing import Dict, Any, Optional
import shutil


def load_lmms_eval_results(results_path: str) -> Optional[Dict[str, Any]]:
    """
    从 lmms-eval 的 results.json 加载结果

    Args:
        results_path: lmms-eval 输出目录（包含 results.json）

    Returns:
        results: dict，包含 EM/ANLS 等指标，如果文件不存在返回 None
    """
    results_file = Path(results_path) / "results.json"

    if not results_file.exists():
        print(f"⚠️  Warning: {results_file} not found")
        return None

    try:
        with open(results_file, 'r') as f:
            results = json.load(f)
        return results
    except Exception as e:
        print(f"⚠️  Warning: Failed to load {results_file}: {e}")
        return None


def extract_em_anls(results: Optional[Dict[str, Any]], task: str = "docvqa_val") -> Dict[str, Optional[float]]:
    """
    从 lmms-eval 结果中提取 EM 和 ANLS

    Args:
        results: lmms-eval results 字典
        task: 任务名称（如 "docvqa_val"）

    Returns:
        metrics: dict，包含 'em' 和 'anls' 字段，如果未找到则为 None
    """
    metrics = {
        'em': None,
        'anls': None
    }

    if results is None:
        return metrics

    # 尝试多种可能的路径来找到 EM
    possible_paths_em = [
        f"results.{task}.em",
        f"results.{task}.EM",
        f"{task}.em",
        f"{task}.EM",
        "em",
        "EM",
        "exact_match",
        "ExactMatch",
    ]

    for path in possible_paths_em:
        em = results
        try:
            for key in path.split('.'):
                if key in em:
                    em = em[key]
                else:
                    em = None
                    break

            if em is not None and isinstance(em, (int, float)):
                metrics['em'] = float(em)
                print(f"  ✅ Found EM: {em}")
                break
        except (KeyError, TypeError):
            em = None
            continue

    # 尝试多种可能的路径来找到 ANLS
    possible_paths_anls = [
        f"results.{task}.anls",
        f"results.{task}.ANLS",
        f"{task}.anls",
        f"{task}.ANLS",
        "anls",
        "ANLS",
        "anls_score",
    ]

    for path in possible_paths_anls:
        anls = results
        try:
            for key in path.split('.'):
                if key in anls:
                    anls = anls[key]
                else:
                    anls = None
                    break

            if anls is not None and isinstance(anls, (int, float)):
                metrics['anls'] = float(anls)
                print(f"  ✅ Found ANLS: {anls}")
                break
        except (KeyError, TypeError):
            anls = None
            continue

    return metrics


def merge_metrics(
    prob_metrics_path: str,
    lmms_results_path: str,
    task: str = "docvqa_val"
) -> bool:
    """
    合并 probability analysis metrics 和 lmms-eval results

    Args:
        prob_metrics_path: probability analysis metrics JSON 文件路径
        lmms_results_path: lmms-eval 结果目录（包含 results.json）
        task: 任务名称

    Returns:
        success: bool，是否成功合并
    """
    prob_metrics_file = Path(prob_metrics_path)

    if not prob_metrics_file.exists():
        print(f"❌ Error: {prob_metrics_file} not found")
        return False

    # 加载 probability analysis metrics
    print(f"\n📄 Loading probability metrics from: {prob_metrics_file}")
    try:
        with open(prob_metrics_file, 'r') as f:
            prob_metrics = json.load(f)
    except Exception as e:
        print(f"❌ Error: Failed to load {prob_metrics_file}: {e}")
        return False

    # 加载 lmms-eval results
    print(f"📄 Loading lmms-eval results from: {lmms_results_path}")
    lmms_results = load_lmms_eval_results(lmms_results_path)

    if lmms_results is None:
        print(f"⚠️  Could not load lmms-eval results from {lmms_results_path}")
        print(f"   EM/ANLS will remain as placeholders in the tables")
        return False

    # 提取 EM/ANLS
    print(f"\n🔍 Extracting EM/ANLS from lmms-eval results...")
    task_metrics = extract_em_anls(lmms_results, task)

    # 显示提取结果
    print(f"\n📊 Extracted metrics:")
    if task_metrics['em'] is not None:
        print(f"   EM:   {task_metrics['em']:.2f}")
    else:
        print(f"   EM:   Not found ❌")

    if task_metrics['anls'] is not None:
        print(f"   ANLS: {task_metrics['anls']:.2f}")
    else:
        print(f"   ANLS: Not found ❌")

    # 备份原文件
    backup_path = prob_metrics_file.with_suffix('.json.backup')
    try:
        shutil.copy(prob_metrics_file, backup_path)
        print(f"\n💾 Backup saved to: {backup_path}")
    except Exception as e:
        print(f"⚠️  Warning: Failed to create backup: {e}")

    # 合并 metrics
    updated = False
    if task_metrics['em'] is not None:
        prob_metrics['em'] = task_metrics['em']
        updated = True

    if task_metrics['anls'] is not None:
        prob_metrics['anls'] = task_metrics['anls']
        updated = True

    if not updated:
        print(f"\n⚠️  No EM/ANLS metrics found to merge")
        return False

    # 保存更新后的 metrics
    try:
        with open(prob_metrics_file, 'w') as f:
            json.dump(prob_metrics, f, indent=2)
        print(f"\n✅ Updated metrics saved to: {prob_metrics_file}")
        return True
    except Exception as e:
        print(f"❌ Error: Failed to save updated metrics: {e}")
        return False


def batch_merge(
    prob_results_dir: str,
    lmms_results_root: str,
    task: str = "docvqa_val"
) -> int:
    """
    批量合并所有方法的 metrics

    Args:
        prob_results_dir: probability analysis 结果根目录
        lmms_results_root: lmms-eval 结果根目录
        task: 任务名称

    Returns:
        success_count: int，成功合并的文件数量
    """
    prob_results_path = Path(prob_results_dir)
    lmms_results_path = Path(lmms_results_root)

    if not prob_results_path.exists():
        print(f"❌ Error: {prob_results_dir} not found")
        return 0

    # 找到所有 *_metrics.json 文件
    metrics_files = list(prob_results_path.rglob("*_metrics.json"))

    if len(metrics_files) == 0:
        print(f"❌ Error: No *_metrics.json files found in {prob_results_dir}")
        return 0

    print(f"\n{'='*80}")
    print(f"BATCH MERGE: EM/ANLS Extraction")
    print(f"{'='*80}")
    print(f"Found {len(metrics_files)} metrics files")
    print(f"Probability analysis root: {prob_results_dir}")
    print(f"lmms-eval results root: {lmms_results_root}")
    print(f"Task: {task}")
    print(f"{'='*80}\n")

    success_count = 0

    for idx, metrics_file in enumerate(metrics_files, 1):
        print(f"\n[{idx}/{len(metrics_files)}] Processing: {metrics_file.name}")

        # 解析文件路径找到对应的 lmms-eval 结果目录
        # 文件路径格式: prob_results_dir/task/budget/method_dir/*_metrics.json
        # 需要映射到: lmms_results_root/task/budget/method_dir/

        try:
            parts = metrics_file.parts

            # 找到 task 和 budget 在路径中的位置
            task_idx = -1
            budget_idx = -1

            for i, part in enumerate(parts):
                if part == task:
                    task_idx = i
                elif part.replace('.', '').isdigit() and task_idx > 0 and i == task_idx + 1:
                    # 这可能是 budget（如 "0.2"）
                    try:
                        float(part)
                        budget_idx = i
                    except ValueError:
                        continue

            if task_idx == -1 or budget_idx == -1:
                print(f"   ⚠️  Could not parse path structure")
                continue

            budget = parts[budget_idx]

            # method_dir 应该在 budget 之后，metrics 文件之前
            if budget_idx + 1 < len(parts):
                method_dir = parts[budget_idx + 1]
            else:
                print(f"   ⚠️  Could not find method directory")
                continue

            # 构建 lmms-eval 结果路径
            lmms_eval_dir = lmms_results_path / task / budget / method_dir

            if not lmms_eval_dir.exists():
                print(f"   ⚠️  lmms-eval results not found at: {lmms_eval_dir}")
                # 尝试其他可能的路径结构
                continue

            # 合并 metrics
            if merge_metrics(str(metrics_file), str(lmms_eval_dir), task):
                success_count += 1

        except Exception as e:
            print(f"   ❌ Error processing {metrics_file.name}: {e}")
            import traceback
            traceback.print_exc()
            continue

    print(f"\n{'='*80}")
    print(f"✅ BATCH MERGE COMPLETED")
    print(f"{'='*80}")
    print(f"Processed: {len(metrics_files)} files")
    print(f"Successful: {success_count} files")
    print(f"Failed: {len(metrics_files) - success_count} files")
    print(f"{'='*80}\n")

    return success_count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Extract EM/ANLS from lmms-eval results and merge into probability analysis metrics',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Batch process all metrics files
  python extract_task_metrics.py \\
      --prob_results_dir probability_analysis/results \\
      --lmms_results_root result/eval_time \\
      --task docvqa_val

  # Process a single metrics file
  python extract_task_metrics.py \\
      --prob_results_dir probability_analysis/results \\
      --lmms_results_root result/eval_time \\
      --task docvqa_val \\
      --single probability_analysis/results/docvqa_val/0.2/DTAP*/0.2/*_metrics.json
        """
    )

    parser.add_argument(
        '--prob_results_dir',
        type=str,
        required=True,
        help='Probability analysis results directory (containing *_metrics.json files)'
    )
    parser.add_argument(
        '--lmms_results_root',
        type=str,
        required=True,
        help='lmms-eval results root directory (containing results.json files)'
    )
    parser.add_argument(
        '--task',
        type=str,
        default='docvqa_val',
        help='Task name (default: docvqa_val)'
    )
    parser.add_argument(
        '--single',
        type=str,
        default=None,
        help='Process a single metrics file (provide full path to *_metrics.json)'
    )

    args = parser.parse_args()

    if args.single:
        # 处理单个文件
        single_file = Path(args.single)

        if not single_file.exists():
            print(f"❌ Error: File not found: {args.single}")
            exit(1)

        if not single_file.name.endswith("_metrics.json"):
            print(f"❌ Error: File must be *_metrics.json: {args.single}")
            exit(1)

        # 从文件路径解析 task 和 budget
        parts = single_file.parts

        task_idx = -1
        budget_idx = -1

        for i, part in enumerate(parts):
            if part == args.task:
                task_idx = i
            elif part.replace('.', '').isdigit() and task_idx > 0 and i == task_idx + 1:
                try:
                    float(part)
                    budget_idx = i
                except ValueError:
                    continue

        if task_idx == -1 or budget_idx == -1:
            print(f"❌ Error: Could not parse task/budget from file path")
            exit(1)

        budget = parts[budget_idx]

        if budget_idx + 1 < len(parts):
            method_dir = parts[budget_idx + 1]
        else:
            print(f"❌ Error: Could not find method directory")
            exit(1)

        # 构建 lmms-eval 结果路径
        lmms_eval_dir = Path(args.lmms_results_root) / args.task / budget / method_dir

        if not lmms_eval_dir.exists():
            print(f"❌ Error: lmms-eval results not found at: {lmms_eval_dir}")
            exit(1)

        # 合并单个文件
        success = merge_metrics(str(single_file), str(lmms_eval_dir), args.task)

        if success:
            print(f"\n✅ Successfully processed {single_file.name}")
            exit(0)
        else:
            print(f"\n❌ Failed to process {single_file.name}")
            exit(1)
    else:
        # 批量处理
        success_count = batch_merge(
            args.prob_results_dir,
            args.lmms_results_root,
            args.task
        )

        if success_count > 0:
            print(f"✅ Successfully merged EM/ANLS for {success_count} files")
            exit(0)
        else:
            print(f"❌ No files were successfully processed")
            exit(1)
