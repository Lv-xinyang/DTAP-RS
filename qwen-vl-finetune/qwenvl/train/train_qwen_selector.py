# Adopted from https://github.com/lm-sys/FastChat. Below is the original copyright:
# Adopted from tatsu-lab@stanford_alpaca. Below is the original copyright:
#    Copyright 2023 Rohan Taori, Ishaan Gulrajani, Tianyi Zhang, Yann Dubois, Xuechen Li
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.

import os
import logging
import pathlib
import torch
import transformers
import json
from typing import Dict
import shutil
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

import qwenvl.train.trainer
from trainer import replace_qwen2_vl_attention_class

from transformers import (
    Qwen2VLForConditionalGeneration,
    Qwen2_5_VLForConditionalGeneration,
)

from qwenvl.data.data_qwen import make_supervised_data_module
from qwenvl.data.data_qwen_packed import make_supervised_data_module_packed
from qwenvl.train.argument import (
    ModelArguments,
    DataArguments,
    TrainingArguments,
)
from transformers import AutoTokenizer, AutoProcessor, Qwen2VLImageProcessor, Trainer
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2RMSNorm, Qwen2_5_VLVisionFlashAttention2, Qwen2_5_VLVisionBlock
import torch.nn as nn
from compression_method.selector_scorer import TransformerScorer, TextAwareScorer
from compression_method.selector_model import (
   qwen25vl_vision_tower_forward_selector,
   qwen25vl_generation_forward_selector
)
from qwenvl.train.trainer import DistillationTrainer  # Import DistillationTrainer
import types
import random
import numpy as np

local_rank = None

class ScheduledWeightTrainer(Trainer):
    def __init__(self, *args, reg_weight_start=0.1, reg_weight_end=2.0, distill_weight=None, distill_temp=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.reg_weight_start = reg_weight_start
        self.reg_weight_end = reg_weight_end
        self.distill_weight = distill_weight
        self.distill_temp = distill_temp if distill_temp is not None else 2.0

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """
        Overrides compute_loss to:
        1. Dynamically calculate regularization_weight (for BCE sparsity loss)
        2. Optionally compute distillation loss (if enabled)
        """
        # ========== 1. Update Scheduled Regularization Weight ==========
        total_steps = self.state.max_steps
        current_step = self.state.global_step

        if total_steps > 0:
            # Use min to ensure progress does not exceed 1.0
            progress = min(current_step / total_steps, 1.0)
            current_weight = self.reg_weight_start + (self.reg_weight_end - self.reg_weight_start) * progress
        else:
            # Use the starting weight if total_steps is not yet computed (value is -1)
            current_weight = self.reg_weight_start

        # Set the calculated weight on the actual model
        actual_model = model.module if hasattr(model, 'module') else model
        actual_model.regularization_weight = current_weight

        # Log the weight
        if self.state.global_step > 0 and self.state.global_step % self.args.logging_steps == 0:
            # Print only on the main process to avoid duplicates
            if self.is_world_process_zero():
                print(f"\n[Step {self.state.global_step}] Set regularization_weight to: {current_weight:.4f}")

                # Print TextAwareScorer gate weight
                if hasattr(actual_model, 'model') and hasattr(actual_model.model, 'visual'):
                    visual_model = actual_model.model.visual
                    if hasattr(visual_model, 'importance_scorer'):
                        scorer = visual_model.importance_scorer
                        # Check if text_gate parameter exists (TextAwareScorer)
                        if hasattr(scorer, 'text_gate'):
                            gate_value = scorer.text_gate.item()
                            # tanh(x) has range [-1, 1], measures scaling effect on text_score
                            print(f"[Step {self.state.global_step}] TextAwareScorer gate (tanh): {gate_value:.6f}")

        # ========== 2. Compute Loss (with optional distillation) ==========
        if self.distill_weight is not None:
            # Use distillation loss (CE + KL + BCE)
            return self._compute_distillation_loss(model, inputs, return_outputs)
        else:
            # Use standard loss (CE + BCE)
            return super().compute_loss(model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)

    def _compute_distillation_loss(self, model, inputs, return_outputs=False):
        """
        Compute combined loss: CE loss + KL divergence with teacher + BCE sparsity.

        This implements the same distillation logic as DistillationTrainer,
        but combined with the scheduled regularization weight functionality.
        """
        import torch.nn.functional as F

        # Check if this batch contains images (only then we do distillation)
        has_images = (
            'pixel_values' in inputs and
            inputs['pixel_values'] is not None and
            any(pv is not None for pv in inputs['pixel_values'])
        )

        if not has_images:
            # Text-only batch: use standard loss
            outputs = model(**inputs, return_dict=True)
            loss = outputs.loss
            return (loss, outputs) if return_outputs else loss

        # ========== Teacher Forward Pass (Full Visual Tokens) ==========
        # Run teacher in no_grad mode to save memory and prevent gradient flow
        with torch.no_grad():
            teacher_outputs = model(
                **inputs,
                force_full_visual=True,  # Teacher sees all visual tokens
                return_dict=True
            )
            teacher_logits = teacher_outputs.logits

        # ========== Student Forward Pass (Pruned Visual Tokens) ==========
        student_outputs = model(
            **inputs,
            force_full_visual=False,  # Student uses token selection
            return_dict=True
        )
        student_logits = student_outputs.logits

        # ========== Compute Losses ==========

        # 1. Task Loss (Cross Entropy with Ground Truth + BCE sparsity)
        # The model's forward pass already computes CE + BCE loss
        ce_loss = student_outputs.loss

        # 2. Knowledge Distillation Loss (KL Divergence)
        # Shift logits for next-token prediction
        shift_student_logits = student_logits[..., :-1, :].contiguous()
        shift_teacher_logits = teacher_logits[..., :-1, :].contiguous()

        # Get labels to create attention mask (ignore padding tokens)
        labels = inputs.get('labels', None)
        if labels is not None:
            shift_labels = labels[..., 1:].contiguous()
            valid_mask = (shift_labels != -100).float()
        else:
            valid_mask = torch.ones(
                shift_student_logits.shape[:2],
                device=shift_student_logits.device
            )

        # Compute KL Divergence with memory-efficient chunking
        chunk_size = 1024
        seq_len = shift_student_logits.shape[1]

        kl_div_total = 0.0
        valid_tokens_total = 0.0

        for start_idx in range(0, seq_len, chunk_size):
            end_idx = min(start_idx + chunk_size, seq_len)

            chunk_student_logits = shift_student_logits[:, start_idx:end_idx, :]
            chunk_teacher_logits = shift_teacher_logits[:, start_idx:end_idx, :]
            chunk_valid_mask = valid_mask[:, start_idx:end_idx]

            log_prob_student = F.log_softmax(
                chunk_student_logits / self.distill_temp,
                dim=-1
            )
            prob_teacher = F.softmax(
                chunk_teacher_logits / self.distill_temp,
                dim=-1
            )

            kl_div = F.kl_div(
                log_prob_student,
                prob_teacher,
                reduction='none'
            )

            kl_div = kl_div.sum(dim=-1)
            kl_div_total += (kl_div * chunk_valid_mask).sum()
            valid_tokens_total += chunk_valid_mask.sum()

            del log_prob_student, prob_teacher, kl_div

        kl_div = kl_div_total / valid_tokens_total
        distill_loss = kl_div * (self.distill_temp ** 2)

        # 3. Combine Losses
        # Total = 1.0 * CE (includes BCE) + beta * KL
        total_loss = ce_loss + self.distill_weight * distill_loss

        return (total_loss, student_outputs) if return_outputs else total_loss



def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def rank0_print(*args):
    if local_rank == 0:
        print(*args)


def safe_save_model_for_hf_trainer(trainer: transformers.Trainer, output_dir: str):
    """Collects the state dict and dump to disk."""

    if trainer.deepspeed:
        torch.cuda.synchronize()
        trainer.save_model(output_dir)
        return

    state_dict = trainer.model.state_dict()
    if trainer.args.should_save:
        cpu_state_dict = {key: value.cpu() for key, value in state_dict.items()}
        del state_dict
        trainer._save(output_dir, state_dict=cpu_state_dict)  # noqa


def set_model(model_args, model):
    if model_args.tune_mm_vision:
        for n, p in model.visual.named_parameters():
            p.requires_grad = True
    else:
        for n, p in model.visual.named_parameters():
            p.requires_grad = False
    if model_args.tune_mm_mlp:
        for n, p in model.visual.merger.named_parameters():
            p.requires_grad = True
    else:
        for n, p in model.visual.merger.named_parameters():
            p.requires_grad = False
    if model_args.tune_mm_llm:
        for n, p in model.model.named_parameters():
            p.requires_grad = True
        for n, p in model.lm_head.named_parameters():
            p.requires_grad = True
    else:
        for n, p in model.model.named_parameters():
            p.requires_grad = False
        for n, p in model.lm_head.named_parameters():
            p.requires_grad = False
    # -------------------------add compressor tuning---------------------------------
    if model_args.tune_compressor:
        for n, p in model.visual.importance_scorer.named_parameters():
            p.requires_grad = True
    else:
        for n, p in model.visual.importance_scorer.named_parameters():
            p.requires_grad = False
    # -------------------------------------------------------------------------------

def train(attn_implementation="flash_attention_2"):
    global local_rank

    parser = transformers.HfArgumentParser(
        (ModelArguments, DataArguments, TrainingArguments)
    )
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    print('seed:', training_args.seed)
    print('data_seed:', training_args.data_seed)
    set_seed(training_args.seed)

    local_rank = training_args.local_rank
    os.makedirs(training_args.output_dir, exist_ok=True)

    if "qwen2.5" in model_args.model_name_or_path.lower():
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            attn_implementation=attn_implementation,
            torch_dtype=(torch.bfloat16 if training_args.bf16 else None),
        )
        data_args.image_processor = AutoProcessor.from_pretrained(
            model_args.model_name_or_path,
        ).image_processor

        data_args.model_type = "qwen2.5vl"
    else:
        raise ValueError("Model not currently supported")
        
    # ----------------------------add compressor setup-------------------------------
    model.visual.budgets = model_args.budget
    model.visual.forward = types.MethodType(qwen25vl_vision_tower_forward_selector, model.visual)

    # Choose scorer based on model size and whether to use text-aware scoring
    # Set model_args.use_text_aware = True to enable text-guided visual selection
    use_text_aware = getattr(model_args, 'use_text_aware', False)

    # Get text hidden dimension for text-aware scorer
    # Qwen2.5-VL uses config.hidden_size directly (not config.text_config.hidden_size)
    if hasattr(model.config, 'text_config'):
        text_hidden_dim = model.config.text_config.hidden_size
    else:
        # Qwen2.5-VL structure: text and vision share the same config.hidden_size
        text_hidden_dim = model.config.hidden_size

    if "3b" in model_args.model_name_or_path.lower():
        print("3b")
        if use_text_aware:
            # Text-aware scorer: uses text embeddings to guide visual token selection
            # text_hidden_dim should match the model's text embedding dimension (e.g., 2048 for Qwen2.5-VL-3B)
            model.visual.importance_scorer = TextAwareScorer(
                in_features=2048,
                text_hidden_dim=text_hidden_dim,  # Text embedding dimension
                hidden_dim=1024
            )
            print("Using TextAwareScorer for 3B model")
        else:
            # Standard visual-only scorer
            model.visual.importance_scorer = TransformerScorer(in_features=2048, hidden_dim=1024)
            print("Using TransformerScorer for 3B model")
    elif "7b" in model_args.model_name_or_path.lower():
        print("7b")
        if use_text_aware:
            # Text-aware scorer for 7B model
            model.visual.importance_scorer = TextAwareScorer(
                in_features=3584,
                text_hidden_dim=text_hidden_dim,  # Text embedding dimension
                hidden_dim=1792
            )
            print("Using TextAwareScorer for 7B model")
        else:
            # Standard visual-only scorer
            model.visual.importance_scorer = TransformerScorer(in_features=3584, hidden_dim=1792)
            print("Using TransformerScorer for 7B model")
    else:
        raise ValueError("Model not currently supported")

    model.forward = types.MethodType(qwen25vl_generation_forward_selector, model)
    # -------------------------------------------------------------------------------

    # Set context-aware text features configuration
    use_contextual = getattr(model_args, 'use_contextual_text_features', False)
    num_text_layers = getattr(model_args, 'num_text_layers', 4)
    model.config.use_contextual_text_features = use_contextual
    model.config.num_text_layers = num_text_layers
    print(f"[Config] Context-Aware Text Features: {use_contextual} (Layer-{num_text_layers})")

    if data_args.data_flatten:
        replace_qwen2_vl_attention_class()
    model.config.use_cache = False


    if training_args.gradient_checkpointing:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        else:

            def make_inputs_require_grad(module, input, output):
                output.requires_grad_(True)

            model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        cache_dir=training_args.cache_dir,
        model_max_length=training_args.model_max_length,
        padding_side="right",
        use_fast=False,
    )
    set_model(model_args, model)

    # --- print trainable parameters ---
    if local_rank == 0: 
        print("="*80)
        print("Printing trainable parameters...")
        trainable_param_names = []
        
        for name, param in model.named_parameters():
            if param.requires_grad:
                trainable_param_names.append(name)
        
        for name in trainable_param_names:
            print(f"- {name}")
        print("="*80)
    # -----------------------------------

    if torch.distributed.get_rank() == 0:
        model.visual.print_trainable_parameters()
        model.model.print_trainable_parameters()
    
    if data_args.data_packing:
        data_module = make_supervised_data_module_packed(tokenizer=tokenizer, data_args=data_args)
    else:
        data_module = make_supervised_data_module(tokenizer=tokenizer, data_args=data_args)

    # Choose trainer based on whether distillation is enabled
    if training_args.use_distillation:
        print(f"\n{'='*60}")
        print("Using ScheduledWeightTrainer with distillation")
        print(f"  - Distillation Weight (KL): {training_args.distill_weight}")
        print(f"  - Actual KL Contribution: {training_args.distill_weight * (training_args.distill_temp ** 2):.2f}")
        print(f"  - Distillation Temperature: {training_args.distill_temp}")
        print(f"  - Regularization Weight: {training_args.reg_weight_start} -> {training_args.reg_weight_end}")
        print(f"  - Loss Formula: 1.0*CE + {training_args.distill_weight}*T²*KL + λ(t)*BCE")
        print(f"{'='*60}\n")

        trainer = ScheduledWeightTrainer(
            model=model,
            processing_class=tokenizer,
            args=training_args,
            reg_weight_start=training_args.reg_weight_start,  # Set starting weight
            reg_weight_end=training_args.reg_weight_end,      # Set ending weight
            distill_weight=training_args.distill_weight,      # KL distillation weight
            distill_temp=training_args.distill_temp,          # Temperature
            **data_module
        )
    else:
        print(f"\nUsing standard ScheduledWeightTrainer (no distillation)")
        print(f"  - Regularization Weight: {training_args.reg_weight_start} -> {training_args.reg_weight_end}\n")

        trainer = ScheduledWeightTrainer(
            model=model,
            processing_class=tokenizer,
            args=training_args,
            reg_weight_start=training_args.reg_weight_start,  # Set starting weight
            reg_weight_end=training_args.reg_weight_end,      # Set ending weight
            **data_module
        )

    # trainer = Trainer(
    #     model=model, processing_class=tokenizer, args=training_args, **data_module
    # )


    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        logging.info("checkpoint found, resume training")
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()
    trainer.save_state()
    data_args.image_processor.save_pretrained(training_args.output_dir)

    model.config.use_cache = True

    safe_save_model_for_hf_trainer(trainer=trainer, output_dir=training_args.output_dir)

    # After training, copy preprocessor_config.json and chat_template.json
    if local_rank == 0:
        source_dir = pathlib.Path(model_args.model_name_or_path)
        dest_dir = pathlib.Path(training_args.output_dir)
        
        preprocessor_file = "preprocessor_config.json"
        chat_template_file = "chat_template.json"
        
        # Copy preprocessor_config.json
        source_preprocessor_path = source_dir / preprocessor_file
        dest_preprocessor_path = dest_dir / preprocessor_file
        if source_preprocessor_path.exists():
            shutil.copy(source_preprocessor_path, dest_preprocessor_path)
            rank0_print(f"Copied {source_preprocessor_path} to {dest_preprocessor_path}")
        else:
            rank0_print(f"Warning: {source_preprocessor_path} not found.")

        # Copy chat_template.json
        source_chat_template_path = source_dir / chat_template_file
        dest_chat_template_path = dest_dir / chat_template_file
        if source_chat_template_path.exists():
            shutil.copy(source_chat_template_path, dest_chat_template_path)
            rank0_print(f"Copied {source_chat_template_path} to {dest_chat_template_path}")
        else:
            rank0_print(f"Warning: {source_chat_template_path} not found.")


if __name__ == "__main__":
    train(attn_implementation="flash_attention_2")
