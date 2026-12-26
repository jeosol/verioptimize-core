# Deterministic Equivalence + Speedup Verifier
import json
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from verioptimize.sandbox.ast_guard import validate_candidate_ast

CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL)

@dataclass
class VerificationResult:
    valid_syntax: bool
    passed_tests: bool
    speedup_ratio: float
    reason: str

def extract_python_code(completion: str) -> str:
    match = CODE_BLOCK_RE.search(completion)
    return match.group(1).strip() if match else completion.strip()

def verify_and_benchmark(
    completion: str,
    func_name: str,
    test_harness: str,
    baseline_ms: float,
    repeats: int = 15,
    timeout_sec: float = 4.0,
) -> VerificationResult:
    code = extract_python_code(completion)
    ok, reason = validate_candidate_ast(code, func_name)
    if not ok:
        return VerificationResult(False, False, 0.0, reason)

    driver = f"""
import json, statistics, time

{code}

{test_harness}

def _run():
    # Warmup + functional correctness check
    run_tests({func_name})
    timings = []
    for _ in range({repeats}):
        t0 = time.perf_counter()
        run_tests({func_name})
        timings.append((time.perf_counter() - t0) * 1000.0)
    print(json.dumps({{"passed": True, "median_ms": statistics.median(timings)}}))

if __name__ == "__main__":
    _run()
"""
    with tempfile.TemporaryDirectory() as tmpdir:
        script_path = Path(tmpdir) / "candidate.py"
        script_path.write_text(driver, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script_path)],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                cwd=tmpdir,
            )
        except subprocess.TimeoutExpired:
            return VerificationResult(True, False, 0.0, "TimeoutExpired")

        if proc.returncode != 0:
            return VerificationResult(True, False, 0.0, f"RuntimeError: {proc.stderr[-200:]}")

        try:
            last_line = proc.stdout.strip().splitlines()[-1]
            payload = json.loads(last_line)
            median_ms = max(float(payload["median_ms"]), 1e-4)
            speedup = baseline_ms / median_ms
            return VerificationResult(True, True, speedup, "PASS")
        except Exception as e:
            return VerificationResult(True, False, 0.0, f"ParseError: {e}")
