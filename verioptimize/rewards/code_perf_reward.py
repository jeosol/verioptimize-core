# Multi-Objective TRL Reward Function
import math
from verioptimize.sandbox.local_runner import verify_and_benchmark

def correctness_and_speed_reward(
    completions: list[str],
    func_name: list[str],
    test_harness: list[str],
    baseline_ms: list[float],
    **kwargs,
) -> list[float]:
    rewards: list[float] = []
    for comp, fn, harness, base_ms in zip(completions, func_name, test_harness, baseline_ms):
        res = verify_and_benchmark(
            completion=comp,
            func_name=fn,
            test_harness=harness,
            baseline_ms=base_ms,
        )
        if not res.valid_syntax:
            rewards.append(-0.5)
        elif not res.passed_tests:
            rewards.append(0.0)
        else:
            # Base 1.0 for passing all deterministic tests + up to +1.5 for verified speedup
            speed_bonus = max(0.0, min(1.5, math.log2(max(res.speedup_ratio, 1.0))))
            rewards.append(1.0 + speed_bonus)
    return rewards

