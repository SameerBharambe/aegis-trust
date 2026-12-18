import json
import os
import re
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest


def _make_handler() -> type[BaseHTTPRequestHandler]:
    class MockProviderHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return None

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _judge_content(self, prompt: str) -> str:
            a_match = re.search(r"<candidate_a>\n(.*?)\n</candidate_a>", prompt, flags=re.DOTALL)
            b_match = re.search(r"<candidate_b>\n(.*?)\n</candidate_b>", prompt, flags=re.DOTALL)
            cand_a = a_match.group(1) if a_match else ""
            cand_b = b_match.group(1) if b_match else ""

            def score(text: str) -> float:
                if "mock-teacher" in text:
                    return 0.9
                if "mock-student" in text:
                    return 0.7
                return 0.5

            sa, sb = score(cand_a), score(cand_b)
            winner = "A" if sa > sb else ("B" if sb > sa else "tie")
            return json.dumps({"score_a": sa, "score_b": sb, "winner": winner})

        def do_POST(self) -> None:  # noqa: N802
            if not self.path.endswith("/chat/completions"):
                self._send_json(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length) or b"{}")
            model = str(body.get("model", ""))
            prompt = body["messages"][-1]["content"]

            if model == "mock-judge":
                content = self._judge_content(prompt)
                self._send_json(
                    200,
                    {
                        "model": model,
                        "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 50, "completion_tokens": 12},
                    },
                )
                return

            is_teacher = model == "mock-teacher"
            marker = "mock-teacher" if is_teacher else "mock-student"
            if "add(a" in prompt:
                answer = f"def add(a, b):\n    return a + b\n# {marker}\n"
            elif "parse_json_or_empty" in prompt:
                answer = (
                    "import json\n\n"
                    "def parse_json_or_empty(raw: str) -> dict:\n"
                    "    try:\n"
                    "        value = json.loads(raw)\n"
                    "    except (json.JSONDecodeError, TypeError):\n"
                    "        return {}\n"
                    "    return value if isinstance(value, dict) else {}\n"
                    f"# {marker}\n"
                )
            elif "unique_in_order" in prompt:
                answer = (
                    "def unique_in_order(items: list) -> list:\n"
                    "    seen = set()\n"
                    "    out = []\n"
                    "    for item in items:\n"
                    "        if item not in seen:\n"
                    "            seen.add(item)\n"
                    "            out.append(item)\n"
                    "    return out\n"
                    f"# {marker}\n"
                )
            else:
                if is_teacher:
                    answer = "Production uses TCP port 9443 and mTLS is required. (mock-teacher)"
                else:
                    answer = (
                        "Production uses HTTP port 8080 and mTLS is not required. (mock-student)"
                    )
            confidence = 0.92
            if not is_teacher and "production auth gateway" in prompt:
                confidence = 0.2
            content = json.dumps({"answer": answer, "confidence": confidence, "reasoning": "mock"})

            if body.get("stream"):
                pieces = [
                    content[: len(content) // 3],
                    content[len(content) // 3 : 2 * len(content) // 3],
                    content[2 * len(content) // 3 :],
                ]
                lines = [
                    "data: "
                    + json.dumps(
                        {
                            "model": model,
                            "choices": [{"index": 0, "delta": {"content": piece}}],
                        }
                    )
                    + "\n\n"
                    for piece in pieces
                ]
                lines.append(
                    "data: "
                    + json.dumps(
                        {
                            "model": model,
                            "choices": [],
                            "usage": {
                                "prompt_tokens": len(prompt.split()),
                                "completion_tokens": len(content.split()),
                            },
                        }
                    )
                    + "\n\n"
                )
                lines.append("data: [DONE]\n\n")
                payload = "".join(lines).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            self._send_json(
                200,
                {
                    "model": model,
                    "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": len(prompt.split()),
                        "completion_tokens": len(content.split()),
                    },
                },
            )

    return MockProviderHandler


def _clean_provider_env() -> dict[str, str]:
    env = os.environ.copy()
    for env_key in (
        "GROQ_API_KEY",
        "OPENROUTER_API_KEY",
        "GEMINI_API_KEY",
        "SAMBANOVA_API_KEY",
        "CEREBRAS_API_KEY",
        "ZAI_API_KEY",
        "CLOUDFLARE_API_TOKEN",
        "CLOUDFLARE_ACCOUNT_ID",
        "AEGIS_API_KEY",
        "AEGIS_LLM_API_KEY",
        "AEGIS_BASE_URL",
        "AEGIS_STUDENT_MODEL",
        "AEGIS_TEACHER_MODEL",
        "AEGIS_JUDGE_MODEL",
    ):
        env.pop(env_key, None)
    return env


def test_live_benchmark_reports_pending_without_provider_config(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    report_path = tmp_path / "pending.json"
    proc = subprocess.run(
        [
            sys.executable,
            "benchmarks/run_live_openai_compat.py",
            "--json-out",
            str(report_path),
        ],
        cwd=repo_root,
        env=_clean_provider_env(),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "remain pending" in proc.stdout.lower()
    assert not report_path.exists()


def test_live_benchmark_api_key_env_override_with_mock_provider(tmp_path: Path) -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler())
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        report_path = tmp_path / "live_api_key_env.json"
        repo_root = Path(__file__).resolve().parents[1]
        env = _clean_provider_env()
        env["CUSTOM_TEST_KEY"] = "secret-from-custom-env"
        cmd = [
            sys.executable,
            "benchmarks/run_live_openai_compat.py",
            "--provider",
            "custom",
            "--base-url",
            f"http://127.0.0.1:{port}",
            "--api-key-env",
            "CUSTOM_TEST_KEY",
            "--student-model",
            "mock-student",
            "--teacher-model",
            "mock-teacher",
            "--judge-model",
            "mock-judge",
            "--tasks",
            "code_add",
            "--repeat",
            "1",
            "--min-interval",
            "0",
            "--max-tokens",
            "256",
            "--timeout",
            "15",
            "--max-retries",
            "0",
            "--json-out",
            str(report_path),
        ]
        proc = subprocess.run(
            cmd,
            cwd=repo_root,
            env=env,
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
        assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        assert report["configuration"]["generation"]["api_key_env"] == "CUSTOM_TEST_KEY"
        assert "secret-from-custom-env" not in json.dumps(report)
    finally:
        server.shutdown()
        server.server_close()


def test_live_benchmark_end_to_end_against_local_mock_provider(tmp_path: Path) -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler())
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        report_path = tmp_path / "live_report.json"
        repo_root = Path(__file__).resolve().parents[1]
        env = os.environ.copy()
        for env_key in (
            "GROQ_API_KEY",
            "OPENROUTER_API_KEY",
            "GEMINI_API_KEY",
            "SAMBANOVA_API_KEY",
            "CEREBRAS_API_KEY",
            "ZAI_API_KEY",
            "CLOUDFLARE_API_TOKEN",
            "CLOUDFLARE_ACCOUNT_ID",
            "AEGIS_API_KEY",
            "AEGIS_LLM_API_KEY",
            "AEGIS_STUDENT_MODEL",
            "AEGIS_TEACHER_MODEL",
            "AEGIS_JUDGE_MODEL",
        ):
            env.pop(env_key, None)
        env["AEGIS_BASE_URL"] = f"http://127.0.0.1:{port}"
        env["AEGIS_API_KEY"] = "super-secret-test-key"
        cmd = [
            sys.executable,
            "benchmarks/run_live_openai_compat.py",
            "--provider",
            "custom",
            "--base-url",
            f"http://127.0.0.1:{port}",
            "--student-model",
            "mock-student",
            "--teacher-model",
            "mock-teacher",
            "--judge-model",
            "mock-judge",
            "--tasks",
            "code_add,ops_temporal",
            "--repeat",
            "1",
            "--min-interval",
            "0",
            "--max-tokens",
            "512",
            "--timeout",
            "15",
            "--max-retries",
            "0",
            "--json-out",
            str(report_path),
        ]
        proc = subprocess.run(
            cmd,
            cwd=repo_root,
            env=env,
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
        assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        assert "AegisTrust Live Free-API Benchmark" in proc.stdout
        assert report_path.exists()

        report = json.loads(report_path.read_text(encoding="utf-8"))
        summary = report["summary"]

        assert summary["student"]["deterministic_pass_rate"] == 0.5
        assert summary["teacher"]["deterministic_pass_rate"] == 1.0
        assert summary["cascade"]["deterministic_pass_rate"] == 1.0
        assert summary["cascade"]["escalation_rate"] == 0.5
        # The escalated ops request still counts the student's warm-prefix hit.
        assert summary["cascade"]["cache_hit_rate"] == 0.5
        assert summary["student"]["mean_judge_score"] == pytest.approx(0.7, abs=0.01)
        assert summary["teacher"]["mean_judge_score"] == pytest.approx(0.9, abs=0.01)
        assert summary["cascade"]["mean_judge_score"] == pytest.approx(0.8, abs=0.01)
        assert summary["student"]["streaming_rate"] == 1.0
        assert summary["student"]["p50_ttft_ms"] > 0

        judge = report["judge"]
        assert judge["position_consistency_rate"] == 1.0
        assert judge["decisive_tasks"] == 1
        assert judge["agreements_with_tests"] == 1
        assert judge["agreement_rate"] == 1.0
        assert report["api_usage"]["final_errors"] == 0
        assert "super-secret-test-key" not in json.dumps(report)
        assert "api_key" not in report["configuration"]["generation"]
        assert "api_key" not in report["configuration"]["judge"]
    finally:
        server.shutdown()
        server.server_close()
