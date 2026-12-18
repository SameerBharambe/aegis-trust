"""Multi-Method Post-Training Runner (SFT / DPO / KTO / RLOO / GRPO / Distillation via TRL).

The ``distillation`` option is response-level SFT on teacher text completions. It is not
logit/probability-distribution distillation, which would require teacher token logits.
"""

from __future__ import annotations

import argparse
from pathlib import Path

SUPPORTED_METHODS: tuple[str, ...] = ("sft", "dpo", "kto", "rloo", "grpo", "distillation")


def _syntax_reward_fn(completions: list[str], **kwargs: object) -> list[float]:
    rewards: list[float] = []
    for text in completions:
        try:
            compile(text, "<rl_eval>", "exec")
            rewards.append(1.0)
        except SyntaxError:
            rewards.append(-0.5)
    return rewards


def run_alignment(method: str, model_name: str, dataset_path: Path, output_dir: Path) -> None:
    """Runs LoRA post-training on GPU using Hugging Face TRL & PEFT.

    Requires optional `[ml]` dependencies: `uv pip install -e ".[ml]"`.
    """
    import json

    import torch
    from datasets import Dataset
    from peft import LoraConfig

    if method not in SUPPORTED_METHODS:
        raise ValueError(f"Unsupported alignment method: {method!r} (expected {SUPPORTED_METHODS})")

    with dataset_path.open("r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    dataset = Dataset.from_list(rows)
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    if method in ("sft", "distillation"):
        # Response-level SFT on teacher completions; true logit distillation is not implemented.
        from trl import SFTConfig, SFTTrainer

        cfg = SFTConfig(
            output_dir=str(output_dir),
            per_device_train_batch_size=2,
            max_steps=100,
            bf16=torch.cuda.is_available(),
            logging_steps=10,
        )
        trainer = SFTTrainer(
            model=model_name, train_dataset=dataset, args=cfg, peft_config=lora_cfg
        )
        trainer.train()
    elif method == "dpo":
        from trl import DPOConfig, DPOTrainer

        cfg = DPOConfig(
            output_dir=str(output_dir),
            beta=0.1,
            per_device_train_batch_size=2,
            max_steps=100,
            bf16=torch.cuda.is_available(),
        )
        trainer = DPOTrainer(
            model=model_name, train_dataset=dataset, args=cfg, peft_config=lora_cfg
        )
        trainer.train()
    elif method == "kto":
        from trl import KTOConfig, KTOTrainer

        cfg = KTOConfig(
            output_dir=str(output_dir),
            beta=0.1,
            per_device_train_batch_size=2,
            max_steps=100,
            bf16=torch.cuda.is_available(),
        )
        trainer = KTOTrainer(
            model=model_name, train_dataset=dataset, args=cfg, peft_config=lora_cfg
        )
        trainer.train()
    elif method == "rloo":
        from trl import RLOOConfig, RLOOTrainer

        cfg = RLOOConfig(
            output_dir=str(output_dir),
            per_device_train_batch_size=2,
            num_generations=4,
            max_steps=100,
            bf16=torch.cuda.is_available(),
        )
        trainer = RLOOTrainer(
            model=model_name,
            reward_funcs=_syntax_reward_fn,
            train_dataset=dataset,
            args=cfg,
            peft_config=lora_cfg,
        )
        trainer.train()
    elif method == "grpo":
        from trl import GRPOConfig, GRPOTrainer

        cfg = GRPOConfig(
            output_dir=str(output_dir),
            beta=0.04,
            num_generations=4,
            per_device_train_batch_size=1,
            max_steps=100,
            bf16=torch.cuda.is_available(),
        )
        trainer = GRPOTrainer(
            model=model_name,
            reward_funcs=_syntax_reward_fn,
            train_dataset=dataset,
            args=cfg,
            peft_config=lora_cfg,
        )
        trainer.train()


def main() -> None:
    parser = argparse.ArgumentParser(description="AegisTrust Multi-Method Alignment Runner")
    parser.add_argument(
        "--method",
        choices=list(SUPPORTED_METHODS),
        default="grpo",
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/adapter"))
    args = parser.parse_args()
    run_alignment(args.method, args.model, args.dataset, args.output_dir)


if __name__ == "__main__":
    main()
