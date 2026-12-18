#!/usr/bin/env python3
"""Calibrate and export a student artifact manifest (CPU-only).

Fits a scalar validation temperature from confidence/label pairs, supports an
optional merge/export hook (``adapter`` | ``merged`` | ``gguf`` with an optional
quantization preset), and writes ``adapter_manifest.json`` with a deterministic
``model_fingerprint``. Actual weight merging requires the optional ``[train]`` extra.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aegis_trust.evolution import (  # noqa: E402
    build_adapter_manifest,
    compute_model_fingerprint,
    fit_temperature,
    sha256_file,
    validate_adapter_manifest,
)


def _as_label_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    return str(value).strip().lower() in {"1", "true", "yes", "y", "correct", "accepted"}


def calibrate_from_validation(path: str | Path) -> float:
    rows = [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    confidences: list[float] = []
    labels: list[bool] = []
    for row in rows:
        confidence = row.get("confidence", row.get("probability", row.get("score")))
        label = row.get("correct", row.get("accepted", row.get("label")))
        if confidence is None or label is None:
            continue
        confidences.append(float(confidence))
        labels.append(_as_label_bool(label))
    return fit_temperature(confidences, labels)


def write_adapter_manifest(
    out_dir: str | Path,
    *,
    model_id: str,
    base_model_id: str,
    method: str = "qlora_sft",
    dataset_sha256: str,
    adapter_weights_sha256: str,
    calibration_temp: float = 1.0,
    kd_mode: str = "hard",
    hyperparams_hash: str = "",
    training_hardware: str = "CPU",
    training_duration_sec: float = 0.0,
    merged_export: str = "adapter",
    quantization: str = "",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    manifest = build_adapter_manifest(
        model_id=model_id,
        base_model_id=base_model_id,
        method=method,
        dataset_sha256=dataset_sha256,
        adapter_weights_sha256=adapter_weights_sha256,
        calibration_temp=calibration_temp,
        kd_mode=kd_mode,
        hyperparams_hash=hyperparams_hash,
        training_hardware=training_hardware,
        training_duration_sec=training_duration_sec,
        merged_export=merged_export,
        quantization=quantization,
        extra=extra,
    )
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    (target / "adapter_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def merge_and_export(
    adapter_dir: str | Path,
    out_dir: str | Path,
    *,
    mode: str = "adapter",
    quantization: str = "",
    base_model_id: str = "",
) -> dict[str, Any]:
    """Copies/merges a trained adapter when the optional GPU stack is available."""
    clean_mode = str(mode).strip().lower()
    if clean_mode not in {"adapter", "merged", "gguf"}:
        raise ValueError("merge mode must be adapter, merged, or gguf")
    source = Path(adapter_dir)
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    manifest_path = source / "adapter_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"adapter_manifest.json not found in {source}; run calibration/manifest export first"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if clean_mode == "adapter":
        for item in source.iterdir():
            if item.is_file():
                (target / item.name).write_bytes(item.read_bytes())
        manifest["merged_export"] = "adapter"
        manifest["quantization"] = quantization
        validate_adapter_manifest(manifest)
        (target / "adapter_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return manifest
    try:
        import peft  # type: ignore  # noqa: F401
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "Weight merge/export requires optional training packages. "
            "Install with: pip install 'aegis-trust[train]'"
        ) from exc
    if not base_model_id:
        base_model_id = str(manifest.get("base_model_id") or "")
    if not base_model_id:
        raise ValueError("base_model_id is required for merged/gguf export")
    if clean_mode == "gguf":
        raise RuntimeError(
            "GGUF conversion requires llama.cpp convert tools; export merged first "
            "and run conversion in the optional GPU/worker environment."
        )
    # Real merge is intentionally only attempted when transformers+peft are installed.
    from peft import PeftModel  # type: ignore
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

    revision = os.environ.get("AEGIS_BASE_MODEL_REVISION", "main")
    tokenizer = AutoTokenizer.from_pretrained(base_model_id, revision=revision)
    base = AutoModelForCausalLM.from_pretrained(base_model_id, revision=revision)
    merged = PeftModel.from_pretrained(base, str(source), revision=revision).merge_and_unload()
    merged.save_pretrained(target)
    tokenizer.save_pretrained(target)
    manifest["merged_export"] = "merged"
    manifest["quantization"] = quantization
    validate_adapter_manifest(manifest)
    (target / "adapter_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Calibrate/export student artifact manifest.")
    parser.add_argument("--adapter-dir", default="", help="Adapter directory to export/copy")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--model-id", default="tier2-slm")
    parser.add_argument("--base-model-id", default="")
    parser.add_argument("--method", default="qlora_sft")
    parser.add_argument("--dataset-sha256", default="")
    parser.add_argument("--weights-file", default="", help="Adapter weights file to hash")
    parser.add_argument("--weights-sha256", default="")
    parser.add_argument("--validation-jsonl", default="", help="Validation predictions JSONL")
    parser.add_argument("--calibration-temp", type=float, default=1.0)
    parser.add_argument("--kd-mode", default="hard")
    parser.add_argument("--hyperparams-hash", default="")
    parser.add_argument("--hardware", default="CPU")
    parser.add_argument("--duration-sec", type=float, default=0.0)
    parser.add_argument("--merge-and-export", default="adapter")
    parser.add_argument("--quantization", default="")
    args = parser.parse_args(argv)
    try:
        temp = (
            calibrate_from_validation(args.validation_jsonl)
            if args.validation_jsonl
            else args.calibration_temp
        )
        if args.adapter_dir:
            manifest = merge_and_export(
                args.adapter_dir,
                args.out_dir,
                mode=args.merge_and_export,
                quantization=args.quantization,
                base_model_id=args.base_model_id,
            )
            if args.validation_jsonl and manifest:
                manifest["calibration_temp"] = temp
                manifest["model_fingerprint"] = compute_model_fingerprint(
                    manifest["base_model_id"],
                    manifest["dataset_sha256"],
                    manifest["adapter_weights_sha256"],
                )
                validate_adapter_manifest(manifest)
                (Path(args.out_dir) / "adapter_manifest.json").write_text(
                    json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
        else:
            weights_sha = (
                "sha256:" + sha256_file(args.weights_file)
                if args.weights_file
                else args.weights_sha256
            )
            dataset_sha = (
                "sha256:" + sha256_file(args.dataset_sha256)
                if args.dataset_sha256 and Path(args.dataset_sha256).is_file()
                else args.dataset_sha256
            )
            manifest = write_adapter_manifest(
                args.out_dir,
                model_id=args.model_id,
                base_model_id=args.base_model_id,
                method=args.method,
                dataset_sha256=dataset_sha,
                adapter_weights_sha256=weights_sha,
                calibration_temp=temp,
                kd_mode=args.kd_mode,
                hyperparams_hash=args.hyperparams_hash,
                training_hardware=args.hardware,
                training_duration_sec=args.duration_sec,
                merged_export=args.merge_and_export,
                quantization=args.quantization,
            )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Artifact export error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(manifest, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
