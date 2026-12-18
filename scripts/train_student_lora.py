#!/usr/bin/env python3
"""Optional, opt-in student training worker for user-owned compute.

CPU-safe import: heavy ML packages (torch, transformers, peft, trl, bitsandbytes)
are imported only inside runtime paths. The core gateway never imports this module.
Methods: ``classic_ml`` (CPU), ``qlora_sft`` (default GPU), conditional ``dpo`` and
``grpo``. Supports local GPU, an opt-in Colab OAuth adapter stub, and Kaggle 2x T4
notebook generation. No weights are trained in CPU CI.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aegis_trust.evolution import (  # noqa: E402
    build_adapter_manifest,
    load_evo_policy,
    sha256_directory,
    sha256_file,
)

COLAB_MCP_URL = "https://colaboratory.googleapis.com/mcp"
DEFAULT_METHODS = ("classic_ml", "qlora_sft", "dpo", "grpo")


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def detect_hardware() -> dict[str, Any]:
    """Detects CPU/GPU capabilities without importing torch at module load time."""
    hardware: dict[str, Any] = {
        "cpu_count": os.cpu_count() or 1,
        "cuda_available": False,
        "gpu_name": None,
        "vram_gb": 0.0,
        "device": "cpu",
        "precision": "fp32",
        "torch_available": _has_module("torch"),
        "transformers_available": _has_module("transformers"),
        "peft_available": _has_module("peft"),
        "trl_available": _has_module("trl"),
        "datasets_available": _has_module("datasets"),
        "bitsandbytes_available": _has_module("bitsandbytes"),
        "unsloth_available": _has_module("unsloth"),
        "liger_available": _has_module("liger_kernel"),
        "is_t4": False,
    }
    if not hardware["torch_available"]:
        return hardware
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            name = str(props.name)
            vram = float(props.total_memory) / (1024**3)
            is_t4 = "T4" in name.upper()
            bf16_supported = bool(
                hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported()
            )
            hardware.update(
                {
                    "cuda_available": True,
                    "gpu_name": name,
                    "vram_gb": round(vram, 2),
                    "device": "cuda",
                    "precision": "fp16"
                    if is_t4 and not bf16_supported
                    else ("bf16" if bf16_supported else "fp16"),
                    "is_t4": is_t4,
                }
            )
        else:
            hardware["device"] = "cpu"
            hardware["precision"] = "fp32"
    except Exception:  # pragma: no cover - hardware probe must never break core import
        return hardware
    return hardware


def build_training_config(
    *,
    method: str = "qlora_sft",
    hardware: dict[str, Any] | None = None,
    kd_mode: str = "hard",
    kd_temperature: float = 1.0,
    neftune_alpha: float = 0.0,
    resume_from_checkpoint: str = "",
    early_stopping_patience: int = 2,
    merge_and_export: str = "adapter",
    quantization: str = "",
    max_seq_len: int = 2048,
) -> dict[str, Any]:
    hw = hardware or detect_hardware()
    clean_method = str(method).strip().lower()
    if clean_method not in DEFAULT_METHODS:
        raise ValueError(f"Unsupported method {method!r}; expected {list(DEFAULT_METHODS)}")
    clean_kd = str(kd_mode).strip().lower()
    if clean_kd not in {"hard", "topk_kl"}:
        raise ValueError("kd_mode must be 'hard' or 'topk_kl'")
    if float(kd_temperature) <= 0:
        raise ValueError("kd_temperature must be positive")
    if float(neftune_alpha) < 0:
        raise ValueError("neftune_alpha must be >= 0")
    optim = "paged_adamw_8bit" if hw.get("bitsandbytes_available") else "adamw_torch"
    return {
        "method": clean_method,
        "device": hw.get("device", "cpu"),
        "precision": hw.get("precision", "fp32"),
        "bf16": hw.get("precision") == "bf16",
        "fp16": hw.get("precision") == "fp16",
        "load_in_4bit": clean_method in {"qlora_sft", "dpo", "grpo"},
        "quantization": str(quantization or ("nf4" if clean_method == "qlora_sft" else "")),
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "max_seq_len": int(max_seq_len),
        "per_device_train_batch_size": 2,
        "gradient_accumulation_steps": 4,
        "learning_rate": 2e-4,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.03,
        "weight_decay": 0.01,
        "gradient_checkpointing": True,
        "sequence_packing": True,
        "group_by_length": True,
        "optim": optim,
        "completion_only_loss": True,
        "kd_mode": clean_kd,
        "kd_temperature": float(kd_temperature),
        "neftune_alpha": float(neftune_alpha),
        "resume_from_checkpoint": str(resume_from_checkpoint or ""),
        "early_stopping_patience": max(0, int(early_stopping_patience)),
        "eval_strategy": "epoch" if int(early_stopping_patience) > 0 else "no",
        "save_strategy": "epoch",
        "load_best_model_at_end": int(early_stopping_patience) > 0,
        "merge_and_export": str(merge_and_export or "adapter").lower(),
        "unsloth_preferred": bool(hw.get("unsloth_available")),
        "liger_preferred": bool(hw.get("liger_available")),
        "can_run_gpu_locally": bool(hw.get("cuda_available")),
    }


def _load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Dataset not found: {source}")
    rows: list[dict[str, Any]] = []
    for line in source.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        if isinstance(item, dict):
            rows.append(item)
    return rows


def validate_dataset_for_method(
    rows: list[dict[str, Any]], method: str, *, min_pairs: int = 2
) -> dict[str, Any]:
    clean_method = str(method).strip().lower()
    if clean_method in {"qlora_sft", "classic_ml"}:
        usable = []
        for row in rows:
            if not str(row.get("prompt") or row.get("raw_prompt") or "").strip():
                continue
            has_target = any(
                row.get(key) not in (None, "")
                for key in (
                    "response",
                    "completion",
                    "raw_completion",
                    "label",
                    "accepted",
                    "verified",
                )
            )
            if has_target:
                usable.append(row)
        if not usable:
            raise ValueError("No prompt/response rows available for SFT/classic_ml")
        return {"usable_rows": len(usable), "method": clean_method}
    if clean_method == "dpo":
        pairs = [
            row
            for row in rows
            if str(row.get("prompt") or "").strip()
            and str(row.get("chosen") or "").strip()
            and str(row.get("rejected") or "").strip()
        ]
        if len(pairs) < min_pairs:
            raise ValueError(
                f"DPO requires at least {min_pairs} verified (chosen, rejected) pairs; "
                f"found {len(pairs)}"
            )
        return {"usable_rows": len(pairs), "method": clean_method}
    if clean_method == "grpo":
        usable = [
            row
            for row in rows
            if str(row.get("prompt") or "").strip()
            and any(
                key in row and row[key] is not None
                for key in ("verifiable_reward", "reward", "verifiable", "tests")
            )
        ]
        if len(usable) < min_pairs:
            raise ValueError(
                f"GRPO requires at least {min_pairs} verifiable-reward prompts; found {len(usable)}"
            )
        return {"usable_rows": len(usable), "method": clean_method}
    raise ValueError(f"Unsupported method: {method}")


def colab_oauth_config(*, use_oauth: bool = False) -> dict[str, Any]:
    """Returns opt-in Colab OAuth adapter metadata; never logs or stores raw tokens."""
    token_present = bool(os.environ.get("COLAB_OAUTH_TOKEN", "").strip())
    return {
        "enabled": bool(use_oauth),
        "mcp_url": COLAB_MCP_URL,
        "token_env": "COLAB_OAUTH_TOKEN",  # nosec B105
        "token_present": token_present,
        "token_source": "short_lived_revocable_oauth",  # nosec B105
        "stored_in_ledger": False,
        "stored_in_logs": False,
    }


def write_kaggle_notebook(
    out_dir: str | Path, *, config: dict[str, Any] | None = None
) -> dict[str, Path]:
    """Writes a Kaggle 2x T4 notebook template and kernel metadata (CPU-only)."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    cfg = config or build_training_config(method="qlora_sft")
    notebook = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# AegisTrust Tier 2 QLoRA / DPO / GRPO Worker\n",
                    "Generated template for Kaggle 2x T4. No training runs in CPU CI.\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "!pip -q install 'aegis-trust[train]'\n",
                    "!python scripts/train_student_lora.py --dataset /kaggle/input/aegis-train/train.jsonl "
                    f"--method {cfg['method']} --backend transformers --output-dir /kaggle/working/student\n",
                ],
            },
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "accelerator": "NvidiaTeslaT4",
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    metadata = {
        "id": "aegis-trust-tier2-worker",
        "title": "AegisTrust Tier 2 Worker",
        "code_file": "train_student_lora.py",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "accelerator": "NvidiaTeslaT4",
    }
    notebook_path = target / "kaggle_train_notebook.ipynb"
    metadata_path = target / "kernel-metadata.json"
    notebook_path.write_text(json.dumps(notebook, indent=2, sort_keys=True), encoding="utf-8")
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return {"notebook": notebook_path, "metadata": metadata_path}


def _train_classic_ml(rows: list[dict[str, Any]], output_dir: Path) -> dict[str, Any]:
    from aegis_trust.gateway import SklearnLogRegRouter

    shaped: list[dict[str, Any]] = []
    for row in rows:
        prompt = str(row.get("prompt") or row.get("raw_prompt") or "")
        if not prompt.strip():
            continue
        item = dict(row)
        item["prompt"] = prompt
        if "label" not in item and "accepted" in item:
            item["label"] = 1 if bool(item["accepted"]) else 0
        shaped.append(item)
    if not shaped:
        raise ValueError("No usable rows for classic_ml router training")
    router = SklearnLogRegRouter().fit_records(shaped)
    payload = {"default": router.to_dict()}
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "router_model.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {
        "status": "trained_classic_ml",
        "output": str(path),
        "rows": len(shaped),
        "fingerprint": router.fingerprint(),
    }


def topk_kl_loss(
    student_logprobs: list[float],
    teacher_logprobs: list[float],
    *,
    temperature: float = 1.0,
) -> float:
    """Computes temperature-scaled KL(teacher || student) over top-k logprobs."""
    if float(temperature) <= 0:
        raise ValueError("temperature must be positive")
    if len(student_logprobs) != len(teacher_logprobs) or not student_logprobs:
        raise ValueError("student and teacher logprob lists must be non-empty and equal length")

    def _softmax(logprobs: list[float]) -> list[float]:
        scaled = [float(value) / float(temperature) for value in logprobs]
        maximum = max(scaled)
        exps = [2.718281828459045 ** (value - maximum) for value in scaled]
        total = sum(exps)
        return [value / total for value in exps]

    teacher_probs = _softmax(teacher_logprobs)
    student_probs = _softmax(student_logprobs)
    kl = 0.0
    for teacher_p, student_p in zip(teacher_probs, student_probs, strict=True):
        if teacher_p > 0:
            kl += teacher_p * (math.log(teacher_p) - math.log(max(student_p, 1e-12)))
    return float(kl) * (float(temperature) ** 2)


def _prepare_sft_rows(rows: list[dict[str, Any]]) -> list[dict[str, str]]:
    prepared: list[dict[str, str]] = []
    for row in rows:
        prompt = str(row.get("prompt") or row.get("raw_prompt") or "").strip()
        completion = str(
            row.get("response") or row.get("completion") or row.get("raw_completion") or ""
        ).strip()
        if prompt and completion:
            prepared.append({"prompt": prompt, "completion": completion})
    return prepared


def _verifiable_reward(completions: list[str], **kwargs: Any) -> list[float]:
    """Deterministic GRPO reward sourced from verifiable schema/pytest/as_of tags."""
    rewards = kwargs.get("verifiable_reward")
    if rewards is None:
        rewards = kwargs.get("reward")
    if isinstance(rewards, (int, float)):
        return [float(rewards)] * len(completions)
    if isinstance(rewards, list) and len(rewards) == len(completions):
        return [float(value) for value in rewards]
    return [0.0] * len(completions)


def _run_hf_training(  # pragma: no cover - requires optional GPU training stack
    rows: list[dict[str, Any]],
    config: dict[str, Any],
    *,
    base_model_id: str,
    output_dir: Path,
) -> dict[str, Any]:
    try:
        from datasets import Dataset  # type: ignore
        from peft import LoraConfig, get_peft_model  # type: ignore
        from transformers import (  # type: ignore
            AutoModelForCausalLM,
            AutoTokenizer,
            EarlyStoppingCallback,
        )
        from trl import SFTConfig, SFTTrainer  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "GPU training packages are not installed. "
            "Install with: pip install 'aegis-trust[train]'"
        ) from exc
    revision = os.environ.get("AEGIS_BASE_MODEL_REVISION", "main")
    backend_used = "transformers"
    model = None
    tokenizer = None
    if config.get("backend") == "unsloth":
        try:
            from unsloth import FastLanguageModel  # type: ignore

            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=base_model_id,
                max_seq_length=int(config["max_seq_len"]),
                load_in_4bit=bool(config["load_in_4bit"]),
            )
            model = FastLanguageModel.get_peft_model(
                model,
                r=int(config["lora_r"]),
                lora_alpha=int(config["lora_alpha"]),
                lora_dropout=float(config["lora_dropout"]),
                use_gradient_checkpointing="unsloth" if config["gradient_checkpointing"] else False,
            )
            backend_used = "unsloth"
        except Exception:
            model = None
            tokenizer = None
    if config.get("liger_preferred"):
        try:
            from liger_kernel.transformers import apply_liger_kernel_to_llama  # type: ignore

            apply_liger_kernel_to_llama()
            backend_used = f"{backend_used}+liger"
        except Exception as exc:
            backend_used = f"{backend_used} (liger_unavailable:{type(exc).__name__})"
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(base_model_id, revision=revision)
    tokenizer.padding_side = "right"
    sft_rows = _prepare_sft_rows(rows)
    if not sft_rows:
        raise ValueError("No prompt/completion rows available after formatting")
    dataset = Dataset.from_list(sft_rows)
    common_args: dict[str, Any] = {
        "output_dir": str(output_dir),
        "num_train_epochs": float(config.get("num_train_epochs", 1.0)),
        "per_device_train_batch_size": int(config["per_device_train_batch_size"]),
        "gradient_accumulation_steps": int(config["gradient_accumulation_steps"]),
        "learning_rate": float(config["learning_rate"]),
        "lr_scheduler_type": str(config["lr_scheduler_type"]),
        "warmup_ratio": float(config["warmup_ratio"]),
        "weight_decay": float(config["weight_decay"]),
        "optim": str(config["optim"]),
        "bf16": bool(config["bf16"]),
        "fp16": bool(config["fp16"]),
        "gradient_checkpointing": bool(config["gradient_checkpointing"]),
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "report_to": [],
    }
    if model is None:
        model = AutoModelForCausalLM.from_pretrained(
            base_model_id, load_in_4bit=True, revision=revision
        )
        lora = LoraConfig(
            r=int(config["lora_r"]),
            lora_alpha=int(config["lora_alpha"]),
            lora_dropout=float(config["lora_dropout"]),
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora)
    if config["method"] == "qlora_sft":
        args = SFTConfig(
            **common_args,
            max_length=int(config["max_seq_len"]),
            packing=bool(config["sequence_packing"]),
            group_by_length=bool(config["group_by_length"]),
            completion_only_loss=bool(config["completion_only_loss"]),
            eval_strategy=str(config["eval_strategy"]),
            save_strategy=str(config["save_strategy"]),
            load_best_model_at_end=bool(config["load_best_model_at_end"]),
            neftune_noise_alpha=(
                float(config["neftune_alpha"]) if float(config["neftune_alpha"]) > 0 else None
            ),
        )
        callbacks = []
        if int(config["early_stopping_patience"]) > 0:
            callbacks.append(
                EarlyStoppingCallback(
                    early_stopping_patience=int(config["early_stopping_patience"])
                )
            )
        trainer = SFTTrainer(
            model=model,
            args=args,
            train_dataset=dataset,
            processing_class=tokenizer,
            callbacks=callbacks,
        )
        trainer.train(resume_from_checkpoint=config["resume_from_checkpoint"] or None)
        trainer.save_model(str(output_dir))
        tokenizer.save_pretrained(str(output_dir))
        return {
            "status": "trained_qlora_sft",
            "output": str(output_dir),
            "backend_used": backend_used,
            "kd_mode": config["kd_mode"],
        }
    if config["method"] == "dpo":
        from trl import DPOConfig, DPOTrainer  # type: ignore

        dpo_dataset = Dataset.from_list(
            [
                {
                    "prompt": str(row.get("prompt") or ""),
                    "chosen": str(row.get("chosen") or ""),
                    "rejected": str(row.get("rejected") or ""),
                }
                for row in rows
                if row.get("prompt") and row.get("chosen") and row.get("rejected")
            ]
        )
        dpo_args = DPOConfig(**common_args, beta=0.1)
        trainer = DPOTrainer(
            model=model,
            args=dpo_args,
            train_dataset=dpo_dataset,
            processing_class=tokenizer,
        )
        trainer.train()
        trainer.save_model(str(output_dir))
        return {
            "status": "trained_dpo",
            "output": str(output_dir),
            "backend_used": backend_used,
        }
    if config["method"] == "grpo":
        from trl import GRPOConfig, GRPOTrainer  # type: ignore

        grpo_dataset = Dataset.from_list(
            [
                {
                    "prompt": str(row.get("prompt") or ""),
                    "verifiable_reward": float(
                        row.get("verifiable_reward", row.get("reward", 0.0)) or 0.0
                    ),
                }
                for row in rows
                if row.get("prompt")
                and any(
                    key in row and row[key] is not None
                    for key in ("verifiable_reward", "reward", "verifiable", "tests")
                )
            ]
        )
        grpo_args = GRPOConfig(**common_args, beta=0.0)
        trainer = GRPOTrainer(
            model=model,
            args=grpo_args,
            train_dataset=grpo_dataset,
            processing_class=tokenizer,
            reward_funcs=_verifiable_reward,
        )
        trainer.train()
        trainer.save_model(str(output_dir))
        return {
            "status": "trained_grpo",
            "output": str(output_dir),
            "backend_used": backend_used,
        }
    raise ValueError(f"Unsupported GPU training method: {config['method']}")


def run_training(
    dataset_path: str | Path,
    base_model_id: str,
    output_dir: str | Path,
    *,
    method: str = "qlora_sft",
    backend: str = "auto",
    kd_mode: str = "hard",
    kd_temperature: float = 1.0,
    neftune_alpha: float = 0.0,
    resume_from_checkpoint: str = "",
    early_stopping_patience: int = 2,
    merge_and_export: str = "adapter",
    quantization: str = "",
    use_colab_oauth: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    hardware = detect_hardware()
    config = build_training_config(
        method=method,
        hardware=hardware,
        kd_mode=kd_mode,
        kd_temperature=kd_temperature,
        neftune_alpha=neftune_alpha,
        resume_from_checkpoint=resume_from_checkpoint,
        early_stopping_patience=early_stopping_patience,
        merge_and_export=merge_and_export,
        quantization=quantization,
    )
    rows = _load_jsonl(dataset_path)
    dataset_info = validate_dataset_for_method(rows, config["method"])
    if config["kd_mode"] == "topk_kl" and config["method"] in {"qlora_sft", "dpo", "grpo"}:
        logprobs_rows = sum(1 for row in rows if row.get("topk_logprobs"))
        if logprobs_rows == 0:
            raise ValueError(
                "kd_mode=topk_kl requires cached teacher top-k logprobs in the dataset"
            )
        config["logprobs_rows"] = logprobs_rows
    clean_backend = str(backend).strip().lower()
    if clean_backend == "auto":
        if config["method"] == "classic_ml":
            clean_backend = "classic_ml"
        elif hardware["unsloth_available"]:
            clean_backend = "unsloth"
        elif hardware["transformers_available"] and hardware["peft_available"]:
            clean_backend = "transformers"
        else:
            clean_backend = "unavailable"
    config["backend"] = clean_backend
    config["hardware"] = hardware
    output = Path(output_dir)
    if dry_run:
        return {
            "status": "planned",
            "dataset_rows": dataset_info["usable_rows"],
            "config": config,
            "colab_oauth": colab_oauth_config(use_oauth=use_colab_oauth),
        }
    if config["method"] == "classic_ml":
        result = _train_classic_ml(rows, output)
        result["config"] = config
        return result
    if clean_backend == "kaggle":
        paths = write_kaggle_notebook(output, config=config)
        return {
            "status": "kaggle_notebook_generated",
            "notebook": str(paths["notebook"]),
            "metadata": str(paths["metadata"]),
            "config": config,
        }
    if clean_backend == "colab":
        oauth = colab_oauth_config(use_oauth=use_colab_oauth)
        if not oauth["enabled"] or not oauth["token_present"]:
            raise RuntimeError(
                "Colab backend requires opt-in OAuth (--colab-oauth) and COLAB_OAUTH_TOKEN"
            )
        return {
            "status": "colab_oauth_adapter_ready",
            "oauth": oauth,
            "mcp_url": COLAB_MCP_URL,
            "config": config,
        }
    if not hardware["cuda_available"]:
        raise RuntimeError(
            "CUDA GPU not detected. QLoRA/DPO/GRPO need a GPU (Colab/Kaggle/local). "
            "Use --dry-run, --backend kaggle, or --method classic_ml on CPU."
        )
    if clean_backend == "unsloth" and not hardware["unsloth_available"]:
        clean_backend = "transformers"
    result = _run_hf_training(rows, config, base_model_id=base_model_id, output_dir=output)
    weights_candidates = [
        path
        for path in output.rglob("*")
        if path.is_file() and path.suffix.lower() in {".bin", ".safetensors", ".pt"}
    ]
    if weights_candidates:
        weights_sha = "sha256:" + sha256_directory(output, suffixes=(".bin", ".safetensors", ".pt"))
        dataset_sha = "sha256:" + sha256_file(dataset_path)
        manifest = build_adapter_manifest(
            model_id=output.name or "tier2-slm",
            base_model_id=base_model_id,
            method=config["method"],
            dataset_sha256=dataset_sha,
            adapter_weights_sha256=weights_sha,
            calibration_temp=1.0,
            kd_mode=config["kd_mode"],
            training_hardware=str(hardware.get("gpu_name") or hardware.get("device")),
            training_duration_sec=float(result.get("duration_sec", 0.0) or 0.0),
            merged_export=config["merge_and_export"],
            quantization=config["quantization"],
            extra={"base_model_revision": os.environ.get("AEGIS_BASE_MODEL_REVISION", "main")},
        )
        (output / "adapter_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        if config["merge_and_export"] != "adapter":
            script_dir = str(ROOT / "scripts")
            if script_dir not in sys.path:
                sys.path.insert(0, script_dir)
            from export_student_artifact import merge_and_export

            merge_and_export(
                output,
                output / "exported",
                mode=config["merge_and_export"],
                quantization=config["quantization"],
                base_model_id=base_model_id,
            )
        result["manifest"] = manifest
    result["config"] = config
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Optional AegisTrust Tier 1/Tier 2 training worker."
    )
    parser.add_argument("--dataset", required=True, help="Training JSONL")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-Coder-3B-Instruct")
    parser.add_argument("--output-dir", default="student_artifact")
    parser.add_argument("--method", default="qlora_sft", choices=list(DEFAULT_METHODS))
    parser.add_argument(
        "--backend",
        default="auto",
        choices=["auto", "unsloth", "transformers", "classic_ml", "colab", "kaggle"],
    )
    parser.add_argument("--kd-mode", default="hard", choices=["hard", "topk_kl"])
    parser.add_argument("--kd-temperature", type=float, default=1.0)
    parser.add_argument("--neftune-alpha", type=float, default=0.0)
    parser.add_argument("--resume-from-checkpoint", default="")
    parser.add_argument("--early-stopping-patience", type=int, default=2)
    parser.add_argument("--merge-and-export", default="adapter")
    parser.add_argument("--quantization", default="")
    parser.add_argument("--colab-oauth", action="store_true")
    parser.add_argument("--write-kaggle-notebook", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--detect-hardware", action="store_true")
    args = parser.parse_args(argv)
    if args.detect_hardware:
        print(json.dumps(detect_hardware(), indent=2, sort_keys=True))
        return 0
    try:
        if args.write_kaggle_notebook:
            config = build_training_config(method=args.method)
            paths = write_kaggle_notebook(args.output_dir, config=config)
            print(json.dumps({k: str(v) for k, v in paths.items()}, sort_keys=True))
            return 0
        policy = load_evo_policy()
        result = run_training(
            args.dataset,
            args.base_model,
            args.output_dir,
            method=args.method,
            backend=args.backend,
            kd_mode=args.kd_mode,
            kd_temperature=args.kd_temperature,
            neftune_alpha=args.neftune_alpha,
            resume_from_checkpoint=args.resume_from_checkpoint,
            early_stopping_patience=args.early_stopping_patience,
            merge_and_export=args.merge_and_export,
            quantization=args.quantization,
            use_colab_oauth=args.colab_oauth,
            dry_run=args.dry_run,
        )
        result["distillation_method_default"] = policy.get("distillation", {}).get(
            "method_default", "qlora_sft"
        )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"Training worker error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
