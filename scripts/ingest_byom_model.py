#!/usr/bin/env python3
"""BYOM contract for externally full-fine-tuned checkpoints (axolotl / DeepSpeed).

Computes or validates the same ``adapter_manifest.json`` fingerprint contract as
in-house adapters so BYOM checkpoints pass the same benchmark and promotion gate.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aegis_trust.evolution import (  # noqa: E402
    build_adapter_manifest,
    sha256_file,
    validate_adapter_manifest,
)


def ingest_byom_model(
    out_dir: str | Path,
    *,
    model_id: str,
    base_model_id: str,
    dataset_sha256: str,
    checkpoint_path: str | Path | None = None,
    endpoint_url: str = "",
    endpoint_digest: str = "",
    calibration_temp: float = 1.0,
    hyperparams_hash: str = "",
    training_hardware: str = "external_byom_cluster",
    training_duration_sec: float = 0.0,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    weights_sha = ""
    source: dict[str, Any] = {"kind": "byom_full_ft"}
    if checkpoint_path is not None:
        checkpoint = Path(checkpoint_path)
        if not checkpoint.exists():
            raise FileNotFoundError(f"BYOM checkpoint not found: {checkpoint}")
        if checkpoint.is_file():
            weights_sha = "sha256:" + sha256_file(checkpoint)
        else:
            files = sorted(p for p in checkpoint.rglob("*") if p.is_file())
            if not files:
                raise ValueError(f"BYOM checkpoint directory is empty: {checkpoint}")
            import hashlib

            digest = hashlib.sha256()
            for file_path in files:
                digest.update(file_path.relative_to(checkpoint).as_posix().encode("utf-8"))
                digest.update(b"\x00")
                digest.update(sha256_file(file_path).encode("ascii"))
            weights_sha = "sha256:" + digest.hexdigest()
        source["checkpoint_path"] = str(checkpoint)
    elif endpoint_url and endpoint_digest:
        weights_sha = endpoint_digest
        source["endpoint_url"] = endpoint_url
    else:
        raise ValueError(
            "Provide checkpoint_path or both endpoint_url and endpoint_digest for BYOM"
        )
    manifest_extra = dict(extra or {})
    manifest_extra["byom_source"] = source
    manifest = build_adapter_manifest(
        model_id=model_id,
        base_model_id=base_model_id,
        method="byom_full_ft",
        dataset_sha256=dataset_sha256,
        adapter_weights_sha256=weights_sha,
        calibration_temp=calibration_temp,
        hyperparams_hash=hyperparams_hash,
        training_hardware=training_hardware,
        training_duration_sec=training_duration_sec,
        merged_export="byom",
        extra=manifest_extra,
    )
    validate_adapter_manifest(manifest)
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    (target / "adapter_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingest BYOM full fine-tuned checkpoint.")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--base-model-id", required=True)
    parser.add_argument("--dataset-sha256", required=True)
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--endpoint-url", default="")
    parser.add_argument("--endpoint-digest", default="")
    parser.add_argument("--calibration-temp", type=float, default=1.0)
    parser.add_argument("--hyperparams-hash", default="")
    parser.add_argument("--hardware", default="external_byom_cluster")
    parser.add_argument("--duration-sec", type=float, default=0.0)
    args = parser.parse_args(argv)
    try:
        manifest = ingest_byom_model(
            args.out_dir,
            model_id=args.model_id,
            base_model_id=args.base_model_id,
            dataset_sha256=args.dataset_sha256,
            checkpoint_path=args.checkpoint or None,
            endpoint_url=args.endpoint_url,
            endpoint_digest=args.endpoint_digest,
            calibration_temp=args.calibration_temp,
            hyperparams_hash=args.hyperparams_hash,
            training_hardware=args.hardware,
            training_duration_sec=args.duration_sec,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"BYOM ingest error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(manifest, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
