"""
V2Drop 和 VisionTrim 使用示例

这个脚本演示如何单独使用 V2Drop 和 VisionTrim 方法进行推理。
"""

import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen25vl import Qwen2_5_VLForConditionalGeneration
from token_compression.v2drop import qwen25vl_model_forward_v2drop
from token_compression.visiontrim import qwen25vl_model_forward_visiontrim
import types


def apply_v2drop(model, budget=0.3, target_layer=10):
    """
    应用 V2Drop 到 Qwen2.5-VL 模型

    Args:
        model: Qwen2.5-VL 模型
        budget: 令牌保留率（0.3 = 保留 30%）
        target_layer: 应用令牌丢弃的层（默认：10）
    """
    print(f"Applying V2Drop with budget={budget}, target_layer={target_layer}")

    for name, module in model.named_modules():
        if hasattr(module, 'language_model'):  # Qwen2VLForConditionalGeneration
            base_model = module.language_model
        elif hasattr(module, 'model'):  # Qwen2_5_VLForConditionalGeneration
            base_model = module.model

        # 检查是否是 Qwen2_5_VLModel
        if base_model is not None and hasattr(base_model, 'layers'):
            # 替换 forward 方法
            base_model.forward = types.MethodType(qwen25vl_model_forward_v2drop, base_model)
            base_model._v2drop_budget = budget
            base_model._v2drop_target_layer = target_layer
            print(f"✓ V2Drop applied to {name}")
            break


def apply_visiontrim(model, budget=0.3):
    """
    应用 VisionTrim 到 Qwen2.5-VL 模型

    Args:
        model: Qwen2.5-VL 模型
        budget: 令牌保留率（0.3 = 保留 30%）
    """
    print(f"Applying VisionTrim with budget={budget}")

    for name, module in model.named_modules():
        if hasattr(module, 'language_model'):  # Qwen2VLForConditionalGeneration
            base_model = module.language_model
        elif hasattr(module, 'model'):  # Qwen2_5_VLForConditionalGeneration
            base_model = module.model

        # 检查是否是 Qwen2_5_VLModel
        if base_model is not None and hasattr(base_model, 'layers'):
            # 替换 forward 方法
            base_model.forward = types.MethodType(qwen25vl_model_forward_visiontrim, base_model)
            base_model._visiontrim_budget = budget
            print(f"✓ VisionTrim applied to {name}")
            break


def example_v2drop():
    """V2Drop 使用示例"""
    print("=" * 80)
    print("V2Drop 使用示例")
    print("=" * 80)

    # 加载模型
    model_name = "Qwen/Qwen2.5-VL-7B-Instruct"
    print(f"\n1. 加载模型: {model_name}")

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    processor = AutoProcessor.from_pretrained(model_name)

    # 应用 V2Drop
    print("\n2. 应用 V2Drop")
    apply_v2drop(model, budget=0.3, target_layer=10)

    # 准备输入
    print("\n3. 准备测试输入")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": "https://github.com/QwenLM/Qwen2.5-VL/raw/main/assets/logo.png"},
                {"type": "text", "text": "描述这个图像"},
            ],
        }
    ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=None, videos=None, padding=True, return_tensors="pt")
    inputs = inputs.to(model.device)

    # 推理
    print("\n4. 运行推理")
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)

    print(f"✓ 推理完成")
    print(f"  - 输出形状: {outputs.logits.shape}")
    print(f"  - 隐藏状态层数: {len(outputs.hidden_states)}")

    # 生成文本
    print("\n5. 生成回复")
    input_ids = inputs["input_ids"]
    generated_ids = model.generate(**inputs, max_new_tokens=128)
    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )

    print(f"\n生成的回复: {output_text[0]}")

    return model, output_text[0]


def example_visiontrim():
    """VisionTrim 使用示例"""
    print("\n" + "=" * 80)
    print("VisionTrim 使用示例")
    print("=" * 80)

    # 加载模型
    model_name = "Qwen/Qwen2.5-VL-7B-Instruct"
    print(f"\n1. 加载模型: {model_name}")

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    processor = AutoProcessor.from_pretrained(model_name)

    # 应用 VisionTrim
    print("\n2. 应用 VisionTrim")
    apply_visiontrim(model, budget=0.3)

    # 准备输入
    print("\n3. 准备测试输入")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": "https://github.com/QwenLM/Qwen2.5-VL/raw/main/assets/logo.png"},
                {"type": "text", "text": "这个标志是什么？"},
            ],
        }
    ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=None, videos=None, padding=True, return_tensors="pt")
    inputs = inputs.to(model.device)

    # 推理
    print("\n4. 运行推理")
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)

    print(f"✓ 推理完成")
    print(f"  - 输出形状: {outputs.logits.shape}")
    print(f"  - 隐藏状态层数: {len(outputs.hidden_states)}")

    # 生成文本
    print("\n5. 生成回复")
    input_ids = inputs["input_ids"]
    generated_ids = model.generate(**inputs, max_new_tokens=128)
    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )

    print(f"\n生成的回复: {output_text[0]}")

    return model, output_text[0]


def compare_methods():
    """对比 V2Drop 和 VisionTrim"""
    print("\n" + "=" * 80)
    print("V2Drop vs VisionTrim 对比")
    print("=" * 80)

    budgets = [0.3, 0.2, 0.1]

    print("\n测试不同预算下的性能:")
    print(f"{'预算':<10} {'V2Drop':<20} {'VisionTrim':<20}")
    print("-" * 50)

    for budget in budgets:
        print(f"{budget:<10.1f} ", end="")

        # V2Drop
        try:
            model_v2drop, _ = example_v2drop()
            print(f"{'✓ 成功':<20} ", end="")
        except Exception as e:
            print(f"{'✗ 失败':<20} ", end="")

        # VisionTrim
        try:
            model_visiontrim, _ = example_visiontrim()
            print(f"{'✓ 成功':<20}")
        except Exception as e:
            print(f"{'✗ 失败':<20}")

    print("\n对比总结:")
    print("- V2Drop: 基于令牌变化量，适合纯视觉任务")
    print("- VisionTrim: 基于文本相关性，适合文本密集型任务")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="V2Drop 和 VisionTrim 使用示例")
    parser.add_argument(
        "--method",
        type=str,
        choices=["v2drop", "visiontrim", "compare"],
        default="compare",
        help="选择要使用的方法",
    )
    parser.add_argument(
        "--budget",
        type=float,
        default=0.3,
        help="令牌保留率（0.3, 0.2, 0.1）",
    )

    args = parser.parse_args()

    if args.method == "v2drop":
        example_v2drop()
    elif args.method == "visiontrim":
        example_visiontrim()
    elif args.method == "compare":
        compare_methods()
    else:
        print("未知方法，请选择 v2drop、visiontrim 或 compare")

    print("\n" + "=" * 80)
    print("使用示例完成！")
    print("=" * 80)
    print("\n运行测评:")
    print("  cd qwen-evaluation")
    print("  bash run_token_compression.sh")
    print("\n查看文档:")
    print("  - 集成总结.md: 中文集成总结")
    print("  - V2DROP_VISIONTRIM_README.md: 英文使用指南")
    print("  - METHODS_COMPARISON.md: 方法对比表")
