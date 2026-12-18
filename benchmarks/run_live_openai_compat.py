"""Live free-API benchmark for AegisTrust: real streaming latency, deterministic tests & LLM judge.

Any OpenAI-compatible endpoint works. Examples:
    python benchmarks/run_live_openai_compat.py --provider groq --json-out live_groq.json
    python benchmarks/run_live_openai_compat.py --provider gemini --json-out live_gemini.json
    python benchmarks/run_live_openai_compat.py --provider openrouter --json-out live_openrouter.json
    python benchmarks/run_live_openai_compat.py --provider custom \
        --base-url http://127.0.0.1:11434 \
        --student-model qwen2.5:3b --teacher-model qwen2.5:14b \
        --api-key-env OLLAMA_API_KEY --json-out live_ollama.json

Use --api-key-env to read a key from any environment variable name. Local Ollama does not
need a key. If no key or endpoint is configured, the script logs that live numbers remain
pending and exits without blocking. The script measures raw student, raw teacher, and the
Radix-Cascade gateway on the same tasks, with a position-swapped LLM judge.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(BENCH_DIR))

from live_bench_tasks import (  # noqa: E402
    TASKS,
    BenchmarkAnswer,
    BenchTask,
    build_prompt,
    deterministic_check,
    parse_answer,
)
from live_bench_transport import CallTracker  # noqa: E402

from aegis_trust.eval_judge import (  # noqa: E402
    OpenAICompatibleJudge,
    position_swapped_judge,
)
from aegis_trust.gateway import (  # noqa: E402
    PROVIDER_PRESETS,
    OpenAICompatibleBackend,
    RadixPrefixRouter,
    SpeculativeCascadeExecutor,
    WorkerState,
    resolve_provider_api_key,
)


@dataclass(frozen=True)
class EndpointConfig:
    provider: str
    base_url: str
    api_key: str
    api_key_env: str
    student_model: str
    teacher_model: str
    min_interval_sec: float
    free_tier: bool
    notes: str

    def public_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("api_key", None)
        return data


@dataclass(frozen=True)
class JudgeConfig:
    provider: str
    base_url: str
    api_key: str
    api_key_env: str
    model: str
    min_interval_sec: float
    free_tier: bool
    notes: str

    def public_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("api_key", None)
        return data


class MissingProviderConfigError(ValueError):
    """Raised when a live provider key or endpoint is not configured."""


def _resolve_common(
    provider_name: str,
    base_url_override: str,
    min_interval_override: float,
    require_key: bool,
    api_key_env_override: str = "",
) -> tuple[str, str, str, float]:
    preset = PROVIDER_PRESETS[provider_name]
    override = base_url_override.strip()
    base_url = override or preset.base_url
    if provider_name == "custom" and not base_url:
        base_url = os.environ.get("AEGIS_BASE_URL", "").strip()
    if "{account_id}" in base_url:
        account_id = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
        if not account_id:
            raise MissingProviderConfigError(
                "CLOUDFLARE_ACCOUNT_ID is required for the cloudflare provider"
            )
        base_url = base_url.format(account_id=account_id)
    env_override = api_key_env_override.strip()
    api_key_env = env_override or preset.api_key_env
    api_key = os.environ.get(api_key_env, "").strip()
    if not api_key and not env_override:
        api_key = resolve_provider_api_key(
            preset, allow_aegis_key=(provider_name == "custom" or bool(override))
        )
    if not api_key and env_override:
        api_key = os.environ.get("AEGIS_API_KEY", "").strip()
        if api_key:
            api_key_env = "AEGIS_API_KEY"
    if not base_url:
        raise MissingProviderConfigError(
            f"Missing base URL for {provider_name}: pass --base-url or set AEGIS_BASE_URL"
        )
    if require_key and (preset.api_key_required or bool(env_override)) and not api_key:
        raise MissingProviderConfigError(
            f"Missing API key for {provider_name}: set {api_key_env} "
            "(or AEGIS_API_KEY for custom endpoints)"
        )
    min_interval = preset.min_interval_sec if min_interval_override < 0 else min_interval_override
    return base_url, api_key, api_key_env, min_interval


def resolve_configs(
    args: argparse.Namespace, require_key: bool = True
) -> tuple[EndpointConfig, JudgeConfig]:
    gen_base, gen_key, gen_env, gen_interval = _resolve_common(
        args.provider,
        args.base_url,
        args.min_interval,
        require_key,
        getattr(args, "api_key_env", ""),
    )
    gen_preset = PROVIDER_PRESETS[args.provider]
    gen_cfg = EndpointConfig(
        provider=args.provider,
        base_url=gen_base,
        api_key=gen_key,
        api_key_env=gen_env,
        student_model=(
            args.student_model
            or os.environ.get("AEGIS_STUDENT_MODEL", "").strip()
            or gen_preset.student_model
        ),
        teacher_model=(
            args.teacher_model
            or os.environ.get("AEGIS_TEACHER_MODEL", "").strip()
            or gen_preset.teacher_model
        ),
        min_interval_sec=gen_interval,
        free_tier=gen_preset.free_tier,
        notes=gen_preset.notes,
    )

    judge_provider = args.judge_provider.strip() or args.provider
    judge_preset = PROVIDER_PRESETS[judge_provider]
    judge_base_override = args.judge_base_url.strip()
    if (
        judge_provider == args.provider
        and not judge_base_override
        and not getattr(args, "judge_api_key_env", "").strip()
    ):
        judge_base = gen_cfg.base_url
        judge_key = gen_cfg.api_key
        judge_env = gen_cfg.api_key_env
        judge_interval = gen_cfg.min_interval_sec
        judge_free = gen_cfg.free_tier
    else:
        judge_base, judge_key, judge_env, judge_interval = _resolve_common(
            judge_provider,
            judge_base_override,
            args.min_interval,
            require_key,
            getattr(args, "judge_api_key_env", ""),
        )
        judge_free = judge_preset.free_tier
    judge_model = (
        args.judge_model.strip()
        or os.environ.get("AEGIS_JUDGE_MODEL", "").strip()
        or judge_preset.judge_model
    )
    judge_cfg = JudgeConfig(
        provider=judge_provider,
        base_url=judge_base,
        api_key=judge_key,
        api_key_env=judge_env,
        model=judge_model,
        min_interval_sec=judge_interval,
        free_tier=judge_free,
        notes=judge_preset.notes,
    )
    return gen_cfg, judge_cfg


@dataclass
class RunRow:
    mode: str
    task_id: str
    repeat: int
    requested_model: str
    returned_model: str
    content: str
    answer: str
    schema_valid: bool
    deterministic_pass: bool
    router_confidence: float
    confidence_source: str
    ttft_ms: float
    tpot_ms: float
    total_ms: float
    prompt_tokens: int
    completion_tokens: int
    escalated: bool
    cache_hit: bool
    streaming: bool
    judge_score: float | None = None
    judge_winner_vs_teacher: str = ""
    error: str = ""


def _row_from_response(
    mode: str,
    task: BenchTask,
    repeat: int,
    requested_model: str,
    response: Any,
    escalated: bool,
    cache_hit: bool,
) -> RunRow:
    answer, schema_valid, _ = parse_answer(response.content)
    passed = deterministic_check(task, answer)
    return RunRow(
        mode=mode,
        task_id=task.task_id,
        repeat=repeat,
        requested_model=requested_model,
        returned_model=response.model,
        content=response.content,
        answer=answer,
        schema_valid=schema_valid,
        deterministic_pass=passed,
        router_confidence=round(float(response.mean_logprob_confidence), 4),
        confidence_source=getattr(response, "confidence_source", "unknown"),
        ttft_ms=round(float(response.ttft_ms), 3),
        tpot_ms=round(float(response.tpot_ms), 3),
        total_ms=round(float(response.total_ms), 3),
        prompt_tokens=int(response.prompt_tokens),
        completion_tokens=int(response.completion_tokens),
        escalated=escalated,
        cache_hit=cache_hit,
        streaming=bool(getattr(response, "streaming", False)),
    )


def _error_row(
    mode: str, task: BenchTask, repeat: int, requested_model: str, exc: Exception
) -> RunRow:
    return RunRow(
        mode=mode,
        task_id=task.task_id,
        repeat=repeat,
        requested_model=requested_model,
        returned_model="",
        content="",
        answer="",
        schema_valid=False,
        deterministic_pass=False,
        router_confidence=0.0,
        confidence_source="error",
        ttft_ms=0.0,
        tpot_ms=0.0,
        total_ms=0.0,
        prompt_tokens=0,
        completion_tokens=0,
        escalated=False,
        cache_hit=False,
        streaming=False,
        error=f"{type(exc).__name__}: {exc}",
    )


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    return round(float(np.percentile(values, q)), 2)


def _winner_label(winner: str) -> str:
    if winner == "A":
        return "student"
    if winner == "B":
        return "teacher"
    return "tie"


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for mode in ("student", "teacher", "cascade"):
        mode_rows = [r for r in rows if r["mode"] == mode]
        ok_rows = [r for r in mode_rows if not r["error"]]
        n_ok = len(ok_rows)
        ttfts = [r["ttft_ms"] for r in ok_rows]
        totals = [r["total_ms"] for r in ok_rows]
        tpots = [r["tpot_ms"] for r in ok_rows]
        judge_scores = [r["judge_score"] for r in ok_rows if r["judge_score"] is not None]
        e2e_tps = [
            r["completion_tokens"] / (r["total_ms"] / 1000.0)
            for r in ok_rows
            if r["total_ms"] > 0 and r["completion_tokens"] > 0
        ]
        decode_tps = [1000.0 / r["tpot_ms"] for r in ok_rows if r["tpot_ms"] > 0]
        gen_calls = sum(2 if (r["mode"] == "cascade" and r["escalated"]) else 1 for r in mode_rows)
        summary[mode] = {
            "requests": len(mode_rows),
            "ok": n_ok,
            "errors": len(mode_rows) - n_ok,
            "schema_valid_rate": round(sum(r["schema_valid"] for r in ok_rows) / max(1, n_ok), 4),
            "deterministic_pass_rate": round(
                sum(r["deterministic_pass"] for r in ok_rows) / max(1, n_ok), 4
            ),
            "mean_judge_score": round(sum(judge_scores) / len(judge_scores), 4)
            if judge_scores
            else None,
            "mean_ttft_ms": round(float(np.mean(ttfts)), 2) if ttfts else 0.0,
            "p50_ttft_ms": _percentile(ttfts, 50),
            "p95_ttft_ms": _percentile(ttfts, 95),
            "p50_total_ms": _percentile(totals, 50),
            "p95_total_ms": _percentile(totals, 95),
            "p50_tpot_ms": _percentile(tpots, 50),
            "mean_e2e_tps": round(sum(e2e_tps) / len(e2e_tps), 2) if e2e_tps else None,
            "mean_decode_tps": round(sum(decode_tps) / len(decode_tps), 2) if decode_tps else None,
            "escalation_rate": round(sum(r["escalated"] for r in ok_rows) / max(1, n_ok), 4),
            "cache_hit_rate": round(sum(r["cache_hit"] for r in ok_rows) / max(1, n_ok), 4),
            "streaming_rate": round(sum(r["streaming"] for r in ok_rows) / max(1, n_ok), 4),
            "estimated_generation_calls": gen_calls,
            "mean_prompt_tokens": round(sum(r["prompt_tokens"] for r in ok_rows) / max(1, n_ok), 1),
            "mean_completion_tokens": round(
                sum(r["completion_tokens"] for r in ok_rows) / max(1, n_ok), 1
            ),
            "returned_models": sorted(
                {r["returned_model"] for r in ok_rows if r["returned_model"]}
            ),
        }
    return summary


def run_benchmark(
    gen_cfg: EndpointConfig,
    judge_cfg: JudgeConfig,
    tasks: tuple[BenchTask, ...] = TASKS,
    repeat: int = 1,
    max_tokens: int = 2048,
    timeout_sec: float = 60.0,
    max_retries: int = 3,
    verbose: bool = True,
) -> dict[str, Any]:
    router = RadixPrefixRouter(block_size=8)
    router.register_worker(WorkerState("student-api", gen_cfg.base_url, tier="student"))
    router.register_worker(WorkerState("teacher-api", gen_cfg.base_url, tier="teacher"))
    backend = OpenAICompatibleBackend(
        api_key=gen_cfg.api_key,
        timeout_sec=timeout_sec,
        max_tokens=max_tokens,
    )
    cascade = SpeculativeCascadeExecutor(
        router=router,
        backend=backend,
        student_model=gen_cfg.student_model,
        teacher_model=gen_cfg.teacher_model,
    )
    judge = OpenAICompatibleJudge(
        judge_cfg.base_url,
        judge_cfg.model,
        api_key=judge_cfg.api_key,
        timeout_sec=timeout_sec,
        max_tokens=max(512, min(max_tokens, 1024)),
    )
    tracker = CallTracker(max_retries=max_retries)
    gen_key = f"gen:{gen_cfg.base_url}"
    judge_key = f"judge:{judge_cfg.base_url}"
    schema_json = BenchmarkAnswer.model_json_schema()

    rows_out: list[RunRow] = []
    judge_pairs: list[dict[str, Any]] = []
    judge_errors: list[dict[str, str]] = []
    pair_cache: dict[tuple[str, str, str], dict[str, Any]] = {}

    def student_call(prompt: str) -> Any:
        return tracker.call(
            gen_key,
            gen_cfg.min_interval_sec,
            lambda: backend.generate(
                endpoint=gen_cfg.base_url,
                model=gen_cfg.student_model,
                prompt=prompt,
                cache_hit=False,
                schema_json=schema_json,
            ),
        )

    def teacher_call(prompt: str) -> Any:
        return tracker.call(
            gen_key,
            gen_cfg.min_interval_sec,
            lambda: backend.generate(
                endpoint=gen_cfg.base_url,
                model=gen_cfg.teacher_model,
                prompt=prompt,
                cache_hit=False,
                schema_json=schema_json,
            ),
        )

    def cascade_call(prompt: str) -> Any:
        return tracker.call(
            gen_key,
            gen_cfg.min_interval_sec,
            lambda: cascade.run(prompt, schema_cls=BenchmarkAnswer),
        )

    def judge_pair_scorer(prompt: str, candidate_a: str, candidate_b: str, context: str) -> Any:
        return tracker.call(
            judge_key,
            judge_cfg.min_interval_sec,
            lambda: judge.score_pair(prompt, candidate_a, candidate_b, context=context),
        )

    def get_judge_pair(task: BenchTask, student: RunRow, teacher: RunRow) -> dict[str, Any] | None:
        cache_key = (
            task.task_id,
            hashlib.sha256(student.answer.encode("utf-8")).hexdigest()[:16],
            hashlib.sha256(teacher.answer.encode("utf-8")).hexdigest()[:16],
        )
        if cache_key in pair_cache:
            return pair_cache[cache_key]
        try:
            result = position_swapped_judge(
                task.question,
                student.answer,
                teacher.answer,
                lambda p, a, b: judge_pair_scorer(p, a, b, task.context),
            )
        except Exception as exc:
            err = {
                "task_id": task.task_id,
                "error": f"{type(exc).__name__}: {exc}",
            }
            judge_errors.append(err)
            if verbose:
                print(f"[judge error] task={task.task_id}: {err['error']}")
            return None
        pair = {
            "task_id": task.task_id,
            "judge_model": judge_cfg.model,
            "score_student": result.score_a,
            "score_teacher": result.score_b,
            "winner": result.winner,
            "position_consistent": result.position_consistent,
            "length_penalty_applied": result.length_penalty_applied,
        }
        pair_cache[cache_key] = pair
        judge_pairs.append(pair)
        return pair

    for repeat_idx in range(1, repeat + 1):
        for task in tasks:
            prompt = build_prompt(task)
            task_rows: dict[str, RunRow] = {}

            try:
                student_resp = student_call(prompt)
                row = _row_from_response(
                    "student",
                    task,
                    repeat_idx,
                    gen_cfg.student_model,
                    student_resp,
                    escalated=False,
                    cache_hit=False,
                )
            except Exception as exc:
                row = _error_row("student", task, repeat_idx, gen_cfg.student_model, exc)
            rows_out.append(row)
            task_rows["student"] = row

            try:
                teacher_resp = teacher_call(prompt)
                row = _row_from_response(
                    "teacher",
                    task,
                    repeat_idx,
                    gen_cfg.teacher_model,
                    teacher_resp,
                    escalated=False,
                    cache_hit=False,
                )
            except Exception as exc:
                row = _error_row("teacher", task, repeat_idx, gen_cfg.teacher_model, exc)
            rows_out.append(row)
            task_rows["teacher"] = row

            try:
                cascade_res = cascade_call(prompt)
                row = _row_from_response(
                    "cascade",
                    task,
                    repeat_idx,
                    gen_cfg.student_model,
                    cascade_res.response,
                    escalated=bool(cascade_res.escalated),
                    cache_hit=bool(cascade_res.cache_hit),
                )
            except Exception as exc:
                row = _error_row("cascade", task, repeat_idx, gen_cfg.student_model, exc)
            rows_out.append(row)
            task_rows["cascade"] = row

            student_row = task_rows["student"]
            teacher_row = task_rows["teacher"]
            cascade_row = task_rows["cascade"]

            pair = None
            if not student_row.error and not teacher_row.error:
                pair = get_judge_pair(task, student_row, teacher_row)
            if pair is not None:
                student_row.judge_score = pair["score_student"]
                teacher_row.judge_score = pair["score_teacher"]
                student_row.judge_winner_vs_teacher = _winner_label(pair["winner"])
                teacher_row.judge_winner_vs_teacher = _winner_label(pair["winner"])
                winner_label = _winner_label(pair["winner"])
                if not cascade_row.error:
                    same_student = cascade_row.answer.strip() == student_row.answer.strip()
                    same_teacher = cascade_row.answer.strip() == teacher_row.answer.strip()
                    if same_student and same_teacher:
                        cascade_row.judge_score = round(
                            0.5 * (pair["score_student"] + pair["score_teacher"]), 4
                        )
                        cascade_row.judge_winner_vs_teacher = winner_label
                    elif same_student:
                        cascade_row.judge_score = pair["score_student"]
                        cascade_row.judge_winner_vs_teacher = winner_label
                    elif same_teacher:
                        cascade_row.judge_score = pair["score_teacher"]
                        cascade_row.judge_winner_vs_teacher = winner_label
                    else:
                        extra = get_judge_pair(task, cascade_row, teacher_row)
                        if extra is not None:
                            cascade_row.judge_score = extra["score_student"]
                            cascade_row.judge_winner_vs_teacher = _winner_label(extra["winner"])

            if verbose:
                parts = []
                for mode in ("student", "teacher", "cascade"):
                    r = task_rows[mode]
                    if r.error:
                        parts.append(f"{mode}=ERR")
                    else:
                        mark = "PASS" if r.deterministic_pass else "FAIL"
                        esc = " esc" if r.escalated else ""
                        parts.append(f"{mode}={mark}{esc} {r.total_ms:.0f}ms")
                print(f"[r{repeat_idx} {task.task_id}] " + " | ".join(parts))

    rows = [asdict(r) for r in rows_out]
    summary = summarize_rows(rows)

    decisive = 0
    agreements = 0
    consistency: list[bool] = [bool(p["position_consistent"]) for p in judge_pairs]
    calibration_rows: list[dict[str, Any]] = []
    seen_tasks: set[str] = set()
    for r in rows:
        if r["repeat"] != 1 or r["task_id"] in seen_tasks:
            continue
        task_id = r["task_id"]
        student_rows = [
            x for x in rows if x["task_id"] == task_id and x["mode"] == "student" and not x["error"]
        ]
        teacher_rows = [
            x for x in rows if x["task_id"] == task_id and x["mode"] == "teacher" and not x["error"]
        ]
        if not student_rows or not teacher_rows:
            continue
        seen_tasks.add(task_id)
        s_row, t_row = student_rows[0], teacher_rows[0]
        if s_row["deterministic_pass"] == t_row["deterministic_pass"]:
            continue
        decisive += 1
        expected = "student" if s_row["deterministic_pass"] else "teacher"
        observed = s_row["judge_winner_vs_teacher"] or "unknown"
        agreed = observed == expected
        if agreed:
            agreements += 1
        calibration_rows.append(
            {
                "task_id": task_id,
                "expected_from_tests": expected,
                "judge_winner": observed,
                "agreement": agreed,
            }
        )

    judge_calls_est = 2 * len(judge_pairs)
    generation_calls_est = sum(v["estimated_generation_calls"] for v in summary.values())
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark": "aegis-trust-live-free-api-benchmark",
        "version": "2.0",
        "configuration": {
            "generation": gen_cfg.public_dict(),
            "judge": judge_cfg.public_dict(),
            "tasks": [task.task_id for task in tasks],
            "repeat": repeat,
            "max_tokens": max_tokens,
            "timeout_sec": timeout_sec,
            "max_retries": max_retries,
        },
        "methodology": [
            "Same prompts run through raw student, raw teacher, and Radix-Cascade gateway.",
            "TTFT/TPOT come from real SSE streams when the provider supports streaming.",
            "Coding tasks are checked by sandboxed pytest; text tasks use fact checks.",
            "LLM judge runs both (student, teacher) and (teacher, student) orders.",
            "Judge from a different model family/provider is recommended for independence.",
        ],
        "summary": summary,
        "judge": {
            "provider": judge_cfg.provider,
            "model": judge_cfg.model,
            "pairs_evaluated": len(judge_pairs),
            "position_consistency_rate": round(sum(consistency) / len(consistency), 4)
            if consistency
            else None,
            "decisive_tasks": decisive,
            "agreements_with_tests": agreements,
            "agreement_rate": round(agreements / decisive, 4) if decisive else None,
            "calibration_scope": (
                "Smoke check only: agreement_rate is not statistically meaningful with fewer "
                "than 30 decisive tasks. Report decisive_tasks (n) with every agreement rate."
            ),
            "calibration": calibration_rows,
            "errors": judge_errors,
        },
        "api_usage": {
            "http_attempts": tracker.http_attempts,
            "final_errors": tracker.final_errors,
            "estimated_generation_calls": generation_calls_est,
            "judge_pairs": len(judge_pairs),
            "estimated_judge_calls": judge_calls_est,
        },
        "rows": rows,
        "judge_pairs": judge_pairs,
        "caveats": [
            "Free tiers change often; check provider consoles for daily quotas and data terms.",
            "Four tasks are a smoke benchmark, not a full model evaluation.",
            "Judge agreement is a smoke check (n = decisive_tasks); it is not calibration.",
            "Network latency from this machine is included; provider-side GPU latency is not isolated.",
            "Self-preference bias is possible when the judge and candidate come from the same family.",
            "Free-tier paid-equivalent cost is $0; quota consumption and latency are the real budgets.",
        ],
    }
    return report


def print_report(report: dict[str, Any]) -> None:
    cfg = report["configuration"]
    gen = cfg["generation"]
    judge = cfg["judge"]
    print("\n=== AegisTrust Live Free-API Benchmark ===")
    print(
        f"Generation: provider={gen['provider']} | student={gen['student_model']} | "
        f"teacher={gen['teacher_model']}"
    )
    print(
        f"Judge: provider={judge['provider']} | model={judge['model']} | "
        f"pairs={report['judge']['pairs_evaluated']}"
    )
    print(
        f"Tasks: {len(cfg['tasks'])} x repeat {cfg['repeat']} | "
        f"free_tier={gen['free_tier']} | notes={gen['notes']}"
    )
    print(
        "\nMode       OK/Req  Schema  DetPass  Judge   TTFT p50/p95 ms   Total p50/p95 ms  Esc    Cache"
    )
    for mode in ("student", "teacher", "cascade"):
        s = report["summary"][mode]
        judge_score = "n/a" if s["mean_judge_score"] is None else f"{s['mean_judge_score']:.3f}"
        print(
            f"{mode:<10} {s['ok']}/{s['requests']:<5} {s['schema_valid_rate']:.2f}    "
            f"{s['deterministic_pass_rate']:.2f}     {judge_score:<6}  "
            f"{s['p50_ttft_ms']:>6.0f}/{s['p95_ttft_ms']:<6.0f}    "
            f"{s['p50_total_ms']:>6.0f}/{s['p95_total_ms']:<6.0f}   "
            f"{s['escalation_rate']:.2f}   {s['cache_hit_rate']:.2f}"
        )
    j = report["judge"]
    consistency = j["position_consistency_rate"]
    agreement = j["agreement_rate"]
    print(
        f"\nJudge position consistency: "
        f"{'n/a' if consistency is None else f'{consistency:.2%}'} | "
        f"test agreement (smoke, n={j['decisive_tasks']}): "
        f"{'n/a' if agreement is None else f'{agreement:.2%}'} "
        f"({j['agreements_with_tests']}/{j['decisive_tasks']} decisive tasks)"
    )
    usage = report["api_usage"]
    print(
        f"API usage: http_attempts={usage['http_attempts']} | "
        f"generation_calls~{usage['estimated_generation_calls']} | "
        f"judge_calls~{usage['estimated_judge_calls']} | final_errors={usage['final_errors']}"
    )
    print("Free-tier caveat: quota and latency matter more than token price (which is $0).")


def _select_tasks(task_arg: str) -> tuple[BenchTask, ...]:
    if not task_arg.strip():
        return TASKS
    wanted = [t.strip() for t in task_arg.split(",") if t.strip()]
    by_id = {t.task_id: t for t in TASKS}
    unknown = [t for t in wanted if t not in by_id]
    if unknown:
        raise ValueError(f"Unknown tasks: {unknown}. Available: {sorted(by_id)}")
    return tuple(by_id[t] for t in wanted)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run AegisTrust live benchmark on free OpenAI-compatible APIs with an LLM judge."
    )
    parser.add_argument("--provider", choices=sorted(PROVIDER_PRESETS), default="groq")
    parser.add_argument("--base-url", default="", help="Any OpenAI-compatible base URL")
    parser.add_argument(
        "--api-key-env",
        default="",
        help="Environment variable name that holds the provider API key (e.g. GEMINI_API_KEY)",
    )
    parser.add_argument("--student-model", default="")
    parser.add_argument("--teacher-model", default="")
    parser.add_argument("--judge-provider", default="")
    parser.add_argument("--judge-base-url", default="")
    parser.add_argument(
        "--judge-api-key-env",
        default="",
        help="Optional separate environment variable name for the judge API key",
    )
    parser.add_argument("--judge-model", default="")
    parser.add_argument("--tasks", default="", help="Comma-separated task IDs; default: all")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument(
        "--min-interval",
        type=float,
        default=-1.0,
        help="Seconds between calls per provider (default: provider preset; 0 disables).",
    )
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--json-out", default="")
    parser.add_argument("--list-providers", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def _print_providers() -> None:
    print("Provider presets (verified 2026-12-17; check consoles for current limits):")
    for name, preset in PROVIDER_PRESETS.items():
        envs = ", ".join((preset.api_key_env, *preset.extra_env))
        print(
            f"- {name}: env=[{envs}] base={preset.base_url or '(set AEGIS_BASE_URL)'}\n"
            f"  student={preset.student_model} teacher={preset.teacher_model} "
            f"judge={preset.judge_model} free_tier={preset.free_tier}\n"
            f"  override key env with --api-key-env NAME; override URL with --base-url URL\n"
            f"  {preset.notes}"
        )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.list_providers:
        _print_providers()
        return
    if args.repeat < 1:
        print("--repeat must be >= 1", file=sys.stderr)
        sys.exit(2)
    try:
        tasks = _select_tasks(args.tasks)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(2)
    try:
        gen_cfg, judge_cfg = resolve_configs(args, require_key=not args.dry_run)
    except MissingProviderConfigError as exc:
        if args.dry_run:
            gen_cfg, judge_cfg = resolve_configs(args, require_key=False)
            print(f"Dry-run note: {exc}")
        else:
            print(
                f"Live benchmark numbers remain pending: {exc}. "
                "Pass --base-url for a local endpoint (for example Ollama) or set a "
                "provider key with --api-key-env."
            )
            return
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        sys.exit(2)

    if args.dry_run:
        print("Dry run (no API calls):")
        print(
            f"  generation: provider={gen_cfg.provider} base={gen_cfg.base_url} "
            f"student={gen_cfg.student_model} teacher={gen_cfg.teacher_model}"
        )
        print(
            f"  judge: provider={judge_cfg.provider} base={judge_cfg.base_url} "
            f"model={judge_cfg.model}"
        )
        print(
            f"  tasks={[t.task_id for t in tasks]} repeat={args.repeat} "
            f"estimated_calls~{len(tasks) * args.repeat * 6}"
        )
        print(f"  free_tier={gen_cfg.free_tier} min_interval={gen_cfg.min_interval_sec}s")
        return

    report = run_benchmark(
        gen_cfg=gen_cfg,
        judge_cfg=judge_cfg,
        tasks=tasks,
        repeat=args.repeat,
        max_tokens=args.max_tokens,
        timeout_sec=args.timeout,
        max_retries=args.max_retries,
    )
    print_report(report)
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"JSON report: {out_path}")

    if sum(s["ok"] for s in report["summary"].values()) == 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
