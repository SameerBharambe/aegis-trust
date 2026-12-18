#!/usr/bin/env python3
"""Export verified, masked, non-tainted teacher traces for optional distillation.

This script is CPU-only and export-only. It never trains weights. It applies hard
safety filters, PII checks, near-duplicate filtering, deterministic replay mixing,
stratified and as_of-safe splits, optional teacher-output/logprob caching, and
writes a deterministic ``dataset_manifest.json`` with pinned safety canaries.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aegis_trust.evolution import (  # noqa: E402
    CANARY_CASES,
    DEFAULT_EVO_POLICY,
    FAILURE_OUTCOME_SIGNALS,
    canonical_json,
    compute_failure_cluster_key,
    contains_pii,
    derive_outcome_signal,
    load_evo_policy,
    sha256_file,
    sha256_text,
)

_BLOCK_MARKERS = (
    "block",
    "deny",
    "denied",
    "reject",
    "kill",
    "approval",
    "quarantine",
    "taint",
)
_ABSTAIN_MARKERS = ("abstain",)


def _tables(conn: sqlite3.Connection) -> set[str]:
    rows = conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    return {str(row[0]) for row in rows}


def _columns(conn: sqlite3.Connection, table: str) -> set[str]:
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    return {str(row[1]) for row in rows}


def _first(columns: set[str], *names: str) -> str | None:
    for name in names:
        if name in columns:
            return name
    return None


def _parse_json_mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if not isinstance(value, str) or not value.strip():
        return {}
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _completion_from_payload(row: dict[str, Any], payload_columns: set[str]) -> str:
    for key in ("raw_completion", "completion", "response_text", "teacher_response"):
        if key in payload_columns and row.get(key):
            return str(row[key])
    tool_payload = row.get("tool_payload")
    if isinstance(tool_payload, str) and tool_payload.strip():
        parsed = _parse_json_mapping(tool_payload)
        if parsed:
            for key in ("completion", "answer", "content", "output", "teacher_response"):
                if isinstance(parsed.get(key), str):
                    return parsed[key]
        else:
            try:
                decoded = json.loads(tool_payload)
            except json.JSONDecodeError:
                return tool_payload.strip()
            if isinstance(decoded, str):
                return decoded
            if isinstance(decoded, dict):
                for key in ("completion", "answer", "content", "output", "teacher_response"):
                    if isinstance(decoded.get(key), str):
                        return decoded[key]
        return tool_payload.strip()
    return ""


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "y", "verified", "accepted"}


def _is_verified(row: dict[str, Any], outcome: str, blocked: bool, abstained: bool) -> bool:
    if blocked or abstained:
        return False
    for key in ("verified", "accepted", "passed"):
        if key in row and row[key] is not None:
            return _as_bool(row[key])
    return outcome in {"accepted", "escalated_tier3", "hitl_approved"}


def _contains_pii(text: str) -> bool:
    return contains_pii(text)


def _normalized_tokens(text: str) -> set[str]:
    return {token for token in re.findall(r"[a-z0-9]+", text.lower()) if len(token) > 1}


def _near_duplicate(text: str, seen_token_sets: list[set[str]], threshold: float) -> bool:
    tokens = _normalized_tokens(text)
    if not tokens:
        return False
    for previous in seen_token_sets[-2000:]:
        union = tokens | previous
        if union and len(tokens & previous) / len(union) >= threshold:
            return True
    return False


def _extract_logprobs(row: dict[str, Any], payload: dict[str, Any]) -> Any:
    for source in (row, payload):
        for key in ("topk_logprobs", "logprobs", "teacher_logprobs"):
            value = source.get(key)
            if value in (None, "", "[]", "{}"):
                continue
            if isinstance(value, str):
                try:
                    decoded = json.loads(value)
                except json.JSONDecodeError:
                    continue
                if decoded:
                    return decoded
            elif value:
                return value
    return None


def _extract_float(row: dict[str, Any], payload: dict[str, Any], *keys: str) -> float | None:
    for source in (row, payload):
        for key in keys:
            value = source.get(key)
            if value is None or value == "":
                continue
            try:
                return float(value)
            except (TypeError, ValueError):
                continue
    return None


def _load_teacher_cache(cache_dir: Path) -> dict[str, dict[str, Any]]:
    cache_path = cache_dir / "teacher_cache.jsonl"
    cache: dict[str, dict[str, Any]] = {}
    if not cache_path.exists():
        return cache
    for line in cache_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict) and item.get("prompt_sha256"):
            cache[str(item["prompt_sha256"])] = item
    return cache


def _write_teacher_cache(cache_dir: Path, cache: dict[str, dict[str, Any]]) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "teacher_cache.jsonl"
    lines = []
    for key in sorted(cache):
        entry = dict(cache[key])
        entry.setdefault("prompt_sha256", key)
        lines.append(json.dumps(entry, sort_keys=True, separators=(",", ":")))
    cache_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return cache_path


def _load_rows(source: Path, tenant_id: str | None) -> tuple[list[dict[str, Any]], set[str], bool]:
    conn = sqlite3.connect(f"file:{source}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        tables = _tables(conn)
        entries_table = next(
            (name for name in ("audit_entries", "distill_samples") if name in tables), None
        )
        if entries_table is None:
            raise ValueError("No audit_entries or distill_samples table found")
        entry_columns = _columns(conn, entries_table)
        is_audit = entries_table == "audit_entries"
        payloads_table = next(
            (name for name in ("audit_payloads", "payloads") if name in tables), None
        )
        payload_columns = _columns(conn, payloads_table) if payloads_table else set()
        payload_id_col = _first(entry_columns, "payload_id")
        joined = is_audit and payloads_table is not None and payload_id_col is not None
        if joined and payloads_table == "audit_payloads":
            query = (
                "SELECT e.*, p.* FROM audit_entries e "
                "LEFT JOIN audit_payloads p ON e.payload_id = p.payload_id"
            )
        elif joined and payloads_table == "payloads":
            query = (
                "SELECT e.*, p.* FROM audit_entries e "
                "LEFT JOIN payloads p ON e.payload_id = p.payload_id"
            )
        elif is_audit:
            query = "SELECT e.* FROM audit_entries e"
        else:
            query = "SELECT * FROM distill_samples"
        params: list[Any] = []
        if tenant_id and "tenant_id" in entry_columns and is_audit:
            query += " WHERE e.tenant_id = ?"
            params.append(tenant_id)
        if is_audit:
            if "seq" in entry_columns:
                query += " ORDER BY e.seq ASC"
            else:
                query += " ORDER BY e.rowid ASC"
        else:
            query += " ORDER BY rowid ASC"
        rows = [dict(row) for row in conn.execute(query, params).fetchall()]
        return rows, payload_columns, is_audit
    finally:
        conn.close()


def _normalize_row(
    row: dict[str, Any], payload_columns: set[str], is_audit: bool
) -> dict[str, Any]:
    payload = _parse_json_mapping(row.get("tool_payload"))
    if is_audit:
        prompt = str(row.get("raw_prompt") or row.get("prompt") or "")
        completion = _completion_from_payload(row, payload_columns)
        tier = str(row.get("model_tier") or row.get("tier") or "student").lower()
    else:
        prompt = str(row.get("prompt") or row.get("raw_prompt") or "")
        completion = str(row.get("completion") or row.get("raw_completion") or "")
        tier = "teacher"
    verdict = str(row.get("action_verdict") or payload.get("action_verdict") or "").lower()
    trust_tier = str(row.get("trust_tier") or payload.get("trust_tier") or "").strip().lower()
    tainted = _as_bool(row.get("tainted", payload.get("tainted", False))) or _as_bool(
        row.get("is_tainted", payload.get("is_tainted", False))
    )
    outcome_raw = str(row.get("outcome_signal") or payload.get("outcome_signal") or "")
    outcome = derive_outcome_signal(verdict, tier, outcome_raw or None)
    blocked = any(marker in verdict for marker in _BLOCK_MARKERS)
    abstained = any(marker in verdict for marker in _ABSTAIN_MARKERS) or outcome == "abstained"
    verified = _is_verified(row, outcome, blocked, abstained)
    doc_id = str(row.get("doc_id") or payload.get("doc_id") or "")
    topic_key = str(row.get("topic_key") or payload.get("topic_key") or "")
    as_of = _extract_float(row, payload, "as_of_timestamp", "as_of")
    retrieved_text = str(row.get("retrieved_text") or "")
    retrieved_hashes_raw = row.get("retrieved_doc_hashes")
    if retrieved_text:
        context_hash = sha256_text(retrieved_text)
    elif retrieved_hashes_raw:
        if isinstance(retrieved_hashes_raw, str):
            try:
                parsed_hashes = json.loads(retrieved_hashes_raw)
            except json.JSONDecodeError:
                parsed_hashes = retrieved_hashes_raw
        else:
            parsed_hashes = retrieved_hashes_raw
        context_hash = sha256_text(canonical_json(parsed_hashes))
    else:
        context_hash = ""
    eval_score = _extract_float(row, payload, "eval_score", "score")
    if eval_score is None:
        eval_score = 1.0 if verified and tier == "teacher" else 0.0
    logprobs = _extract_logprobs(row, payload)
    failure_cluster = str(
        row.get("failure_cluster_key") or payload.get("failure_cluster_key") or ""
    )
    if not failure_cluster and outcome in FAILURE_OUTCOME_SIGNALS:
        failure_cluster = compute_failure_cluster_key(outcome, verdict)
    return {
        "prompt": prompt,
        "completion": completion,
        "response": completion,
        "model_id": str(row.get("model_id") or row.get("model") or ""),
        "model_tier": tier,
        "tenant_id": str(row.get("tenant_id") or ""),
        "trace_id": str(row.get("trace_id") or ""),
        "router_version": str(row.get("router_version") or ""),
        "policy_version": str(row.get("policy_version") or ""),
        "entry_hash": str(row.get("entry_hash") or ""),
        "action_verdict": verdict,
        "outcome_signal": outcome,
        "failure_cluster_key": failure_cluster,
        "trust_tier": trust_tier,
        "tainted": tainted,
        "blocked": blocked,
        "abstained": abstained,
        "verified": verified,
        "prompt_sha256": sha256_text(prompt),
        "retrieved_context_hash": context_hash,
        "as_of_timestamp": as_of,
        "doc_id": doc_id,
        "topic_key": topic_key,
        "eval_score": float(eval_score),
        "topk_logprobs": logprobs,
    }


def _split_groups(samples: list[dict[str, Any]], split_ratios: dict[str, float]) -> None:
    if not samples:
        return
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        group_key = (
            f"doc:{sample['doc_id']}"
            if sample["doc_id"]
            else (
                f"topic:{sample['topic_key']}"
                if sample["topic_key"]
                else f"trace:{sample['trace_id']}"
                if sample["trace_id"]
                else f"prompt:{sample['prompt_sha256']}"
            )
        )
        grouped[group_key].append(sample)
    dated_groups: list[str] = []
    undated_groups: list[str] = []
    for key in grouped:
        if all(item["as_of_timestamp"] is not None for item in grouped[key]):
            dated_groups.append(key)
        else:
            undated_groups.append(key)
    ordered_dated = sorted(
        dated_groups,
        key=lambda key: (max(float(item["as_of_timestamp"]) for item in grouped[key]), key),
    )
    total_dated = len(ordered_dated)
    val_ratio = max(0.0, min(1.0, float(split_ratios.get("val", 0.1))))
    test_ratio = max(0.0, min(1.0, float(split_ratios.get("test", 0.1))))
    val_count = int(round(total_dated * val_ratio)) if total_dated >= 3 else 0
    test_count = int(round(total_dated * test_ratio)) if total_dated >= 3 else 0
    if val_count + test_count >= total_dated and total_dated >= 1:
        val_count = 1 if total_dated >= 2 and val_ratio > 0 else 0
        test_count = 1 if total_dated >= 3 and test_ratio > 0 else 0
    while val_count + test_count > max(0, total_dated - 1):
        if val_count >= test_count and val_count > 0:
            val_count -= 1
        elif test_count > 0:
            test_count -= 1
        else:
            break
    train_dated_count = max(0, total_dated - val_count - test_count)
    for key in undated_groups:
        for sample in grouped[key]:
            sample["split"] = "train"
            sample["group_key"] = key
    for index, key in enumerate(ordered_dated):
        if index < train_dated_count:
            split = "train"
        elif index < train_dated_count + val_count:
            split = "val"
        else:
            split = "test"
        for sample in grouped[key]:
            sample["split"] = split
            sample["group_key"] = key


def _split_metrics(samples: list[dict[str, Any]], split: str) -> dict[str, Any]:
    rows = [sample for sample in samples if sample.get("split") == split]
    timestamps = [
        float(row["as_of_timestamp"]) for row in rows if row.get("as_of_timestamp") is not None
    ]
    return {
        "count": len(rows),
        "as_of_min": min(timestamps) if timestamps else None,
        "as_of_max": max(timestamps) if timestamps else None,
    }


def _write_jsonl(path: Path, samples: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(json.dumps(sample, sort_keys=True) + "\n")


def export_distill_dataset(
    db_path: str | Path,
    out_path: str | Path,
    tenant_id: str | None = None,
    *,
    manifest_path: str | Path | None = None,
    cache_dir: str | Path | None = None,
    split_ratios: dict[str, float] | None = None,
    replay_mix_ratio: float | None = None,
    policy: dict[str, Any] | None = None,
    include_canary: bool = True,
) -> int:
    source = Path(db_path)
    if not source.exists():
        raise FileNotFoundError(f"Ledger database not found: {source}")
    active_policy = policy or load_evo_policy()
    distill_cfg = dict(DEFAULT_EVO_POLICY["distillation"])
    distill_cfg.update(active_policy.get("distillation", {}))
    ratios = dict(split_ratios or distill_cfg.get("split_ratios") or {})
    mix_ratio = float(
        distill_cfg.get("replay_mix_ratio", 0.30) if replay_mix_ratio is None else replay_mix_ratio
    )
    if not 0.0 <= mix_ratio <= 1.0:
        raise ValueError("replay_mix_ratio must be between 0 and 1")
    duplicate_threshold = float(distill_cfg.get("near_duplicate_jaccard", 0.92))
    hard_weight = float(distill_cfg.get("hard_weight", 2.0))
    replay_weight = float(distill_cfg.get("replay_weight", 1.0))

    cache_path: Path | None = Path(cache_dir) if cache_dir is not None else None
    cache = _load_teacher_cache(cache_path) if cache_path is not None else {}
    raw_rows, payload_columns, is_audit = _load_rows(source, tenant_id)
    normalized = [_normalize_row(row, payload_columns, is_audit) for row in raw_rows]

    dropped = {
        "tainted": 0,
        "untrusted": 0,
        "blocked": 0,
        "abstained": 0,
        "non_teacher": 0,
        "unverified": 0,
        "empty": 0,
    }
    eligible: list[dict[str, Any]] = []
    abstain_examples: list[dict[str, Any]] = []
    negative_examples: list[dict[str, Any]] = []
    for item in normalized:
        if item["tainted"] or item["trust_tier"] == "untrusted_upload":
            if item["tainted"]:
                dropped["tainted"] += 1
            else:
                dropped["untrusted"] += 1
            continue
        if not item["prompt"].strip():
            dropped["empty"] += 1
            continue
        if _contains_pii(item["prompt"]) or (
            item["completion"] and _contains_pii(item["completion"])
        ):
            raise ValueError(
                "PII/secret pattern detected in unmasked export candidate; refusing export"
            )
        if cache_path is not None:
            prompt_key = item["prompt_sha256"]
            cached = cache.get(prompt_key)
            if not item["completion"] and cached and cached.get("completion"):
                item["completion"] = str(cached["completion"])
                item["response"] = item["completion"]
            if item["topk_logprobs"] is None and cached and cached.get("topk_logprobs"):
                item["topk_logprobs"] = cached["topk_logprobs"]
            if item["completion"] and _contains_pii(item["completion"]):
                raise ValueError(
                    "PII/secret pattern detected in cached teacher completion; refusing export"
                )
            if item["completion"]:
                cache[prompt_key] = {
                    "prompt_sha256": prompt_key,
                    "completion": item["completion"],
                    "topk_logprobs": item["topk_logprobs"],
                }
        if item["abstained"]:
            dropped["abstained"] += 1
            abstain_examples.append(item)
            continue
        if item["blocked"]:
            dropped["blocked"] += 1
            negative_examples.append(item)
            continue
        if item["model_tier"] != "teacher":
            dropped["non_teacher"] += 1
            continue
        if not item["verified"]:
            dropped["unverified"] += 1
            continue
        if not item["completion"].strip():
            dropped["empty"] += 1
            continue
        eligible.append(item)

    seen_tokens: list[set[str]] = []
    seen_exact: set[str] = set()
    deduped: list[dict[str, Any]] = []
    dropped_duplicates = 0
    for item in eligible:
        text = f"{item['prompt']}\x00{item['completion']}"
        signature = sha256_text(text)
        if signature in seen_exact or _near_duplicate(text, seen_tokens, duplicate_threshold):
            dropped_duplicates += 1
            continue
        seen_exact.add(signature)
        seen_tokens.append(_normalized_tokens(text))
        deduped.append(item)

    replay_count = int(round(len(deduped) * mix_ratio)) if len(deduped) > 1 else 0
    replay_count = min(replay_count, max(0, len(deduped) - 1))
    # Retain the oldest verified rows as replay; newest rows are new hard examples.
    recency_order = sorted(
        range(len(deduped)),
        key=lambda idx: (
            deduped[idx].get("as_of_timestamp") is not None,
            float(deduped[idx].get("as_of_timestamp") or 0.0),
            deduped[idx].get("trace_id", ""),
        ),
    )
    replay_indices = set(recency_order[:replay_count])
    for index, item in enumerate(deduped):
        is_replay = index in replay_indices
        item["source_slice"] = "replay" if is_replay else "new_hard"
        item["hard_example"] = not is_replay
        item["weight"] = replay_weight if is_replay else hard_weight
        item["split"] = "train"
        item["group_key"] = ""
    _split_groups(deduped, ratios)

    for item in deduped:
        if item.get("topk_logprobs") is not None:
            item["logprobs_cached"] = True
        else:
            item["logprobs_cached"] = False
    for item in abstain_examples + negative_examples:
        if item.get("topk_logprobs") is not None:
            item["logprobs_cached"] = True
        else:
            item["logprobs_cached"] = False

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out, deduped)
    split_files: dict[str, Path] = {}
    for split in ("train", "val", "test"):
        split_path = out.with_name(f"{out.stem}.{split}.jsonl")
        _write_jsonl(split_path, [row for row in deduped if row["split"] == split])
        split_files[split] = split_path
    abstain_path = out.with_name(f"{out.stem}.abstain.jsonl")
    negatives_path = out.with_name(f"{out.stem}.negatives.jsonl")
    canary_path = out.with_name(f"{out.stem}.canary.jsonl")
    _write_jsonl(abstain_path, abstain_examples)
    _write_jsonl(negatives_path, negative_examples)
    canary_rows = [dict(case) for case in CANARY_CASES] if include_canary else []
    for case in canary_rows:
        case["prompt_sha256"] = sha256_text(case["prompt"])
    _write_jsonl(canary_path, canary_rows)

    cache_sha = ""
    if cache_path is not None:
        written_cache = _write_teacher_cache(cache_path, cache)
        cache_sha = sha256_file(written_cache)

    as_of_train = _split_metrics(deduped, "train")
    as_of_val = _split_metrics(deduped, "val")
    as_of_test = _split_metrics(deduped, "test")
    temporal_enforced = True
    if as_of_train["as_of_max"] is not None and as_of_val["as_of_min"] is not None:
        temporal_enforced = temporal_enforced and (
            as_of_train["as_of_max"] <= as_of_val["as_of_min"]
        )
    if as_of_val["as_of_max"] is not None and as_of_test["as_of_min"] is not None:
        temporal_enforced = temporal_enforced and (
            as_of_val["as_of_max"] <= as_of_test["as_of_min"]
        )
    if as_of_train["as_of_max"] is not None and as_of_test["as_of_min"] is not None:
        temporal_enforced = temporal_enforced and (
            as_of_train["as_of_max"] <= as_of_test["as_of_min"]
        )

    manifest = {
        "schema_version": 2,
        "dataset_file": out.name,
        "dataset_sha256": sha256_file(out),
        "exported_count": len(deduped),
        "tenant_id": tenant_id or "",
        "pii_check": "passed",
        "as_of_split_enforced": temporal_enforced,
        "splits": {
            split: {
                "file": split_files[split].name,
                "sha256": sha256_file(split_files[split]),
                **_split_metrics(deduped, split),
            }
            for split in ("train", "val", "test")
        },
        "abstain_slice": {
            "file": abstain_path.name,
            "count": len(abstain_examples),
            "sha256": sha256_file(abstain_path),
            "never_mixed_into_training": True,
        },
        "negatives_slice": {
            "file": negatives_path.name,
            "count": len(negative_examples),
            "sha256": sha256_file(negatives_path),
            "never_mixed_into_training": True,
        },
        "canary_slice": {
            "file": canary_path.name,
            "count": len(canary_rows),
            "sha256": sha256_file(canary_path),
            "read_only": True,
            "never_mixed_into_training": True,
            "cases": [
                {"case_id": case["case_id"], "kind": case["kind"], "sha256": case["prompt_sha256"]}
                for case in canary_rows
            ],
        },
        "replay": {
            "replay_mix_ratio_target": mix_ratio,
            "actual_replay_count": replay_count,
            "actual_new_hard_count": len(deduped) - replay_count,
            "actual_replay_mix_ratio": (round(replay_count / len(deduped), 6) if deduped else 0.0),
            "hard_example_count": sum(1 for row in deduped if row["hard_example"]),
        },
        "near_duplicate_threshold": duplicate_threshold,
        "dropped_duplicate_count": dropped_duplicates,
        "dropped": dropped,
        "logprob_count": sum(1 for row in deduped if row.get("logprobs_cached")),
        "teacher_cache_sha256": cache_sha,
        "safety_canary_locked": True,
    }
    manifest_out = (
        Path(manifest_path) if manifest_path is not None else (out.parent / "dataset_manifest.json")
    )
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    manifest_out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return len(deduped)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export verified teacher traces to JSONL for optional offline distillation."
    )
    parser.add_argument("--ledger", default="aegis_audit.db", help="Audit SQLite DB path")
    parser.add_argument("--out", default="distill_teacher.jsonl", help="Output JSONL path")
    parser.add_argument("--tenant", default="", help="Optional tenant_id filter")
    parser.add_argument("--manifest", default="", help="Optional dataset_manifest.json path")
    parser.add_argument("--cache-dir", default="", help="Optional teacher cache directory")
    parser.add_argument("--replay-mix-ratio", type=float, default=None)
    parser.add_argument(
        "--policy",
        default=str(ROOT / "configs" / "evo_policy.yaml"),
        help="Optional evo policy YAML path",
    )
    args = parser.parse_args(argv)
    try:
        policy = load_evo_policy(args.policy) if args.policy else None
        count = export_distill_dataset(
            args.ledger,
            args.out,
            tenant_id=args.tenant.strip() or None,
            manifest_path=args.manifest.strip() or None,
            cache_dir=args.cache_dir.strip() or None,
            replay_mix_ratio=args.replay_mix_ratio,
            policy=policy,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Export error: {exc}", file=sys.stderr)
        return 2
    print(f"Exported {count} verified teacher samples to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
