# Auto-Calibrate baseline_ms on local machine
import json
import statistics
import time
from pathlib import Path

RAW_TASKS = [
    {
        "task_id": "opt_001_two_sum_pairs",
        "func_name": "count_target_pairs",
        "slow_code": """def count_target_pairs(nums: list[int], target: int) -> int:
    count = 0
    n = len(nums)
    for i in range(n):
        for j in range(i + 1, n):
            if nums[i] + nums[j] == target:
                count += 1
    return count""",
        "test_harness": """def run_tests(fn):
    assert fn([1, 2, 3, 4, 3], 6) == 2
    assert fn([1, 1, 1, 1], 2) == 6
    assert fn([], 5) == 0
    assert fn([-3, 0, 3, 6, -6], 0) == 2
    arr = list(range(450))
    assert fn(arr, 449) == 225""",
    },
    {
        "task_id": "opt_002_subarray_range_sum",
        "func_name": "range_sum_queries",
        "slow_code": """def range_sum_queries(arr: list[int], queries: list[tuple[int, int]]) -> list[int]:
    results = []
    for left, right in queries:
        total = 0
        for idx in range(left, right + 1):
            total += arr[idx]
        results.append(total)
    return results""",
        "test_harness": """def run_tests(fn):
    assert fn([1, 2, 3, 4], [(0, 2), (1, 3), (2, 2)]) == [6, 9, 3]
    assert fn([-5, 10, -3], [(0, 2)]) == [2]
    arr = list(range(600))
    qs = [(i, 599 - i) for i in range(250)]
    res = fn(arr, qs)
    assert len(res) == 250 and res[0] == 179700""",
    },
    {
        "task_id": "opt_003_common_elements",
        "func_name": "ordered_intersection",
        "slow_code": """def ordered_intersection(a: list[int], b: list[int]) -> list[int]:
    out = []
    for x in a:
        if x in b and x not in out:
            out.append(x)
    return out""",
        "test_harness": """def run_tests(fn):
    assert fn([4, 2, 2, 8, 1], [2, 8, 9]) == [2, 8]
    assert fn([], [1, 2]) == []
    assert fn([1, 2], []) == []
    a = list(range(1200)) + list(range(600))
    b = list(range(400, 1600))
    assert fn(a, b) == list(range(400, 1200))""",
    },
    {
        "task_id": "opt_004_string_builder",
        "func_name": "build_csv_report",
        "slow_code": """def build_csv_report(records: list[dict]) -> str:
    report = "id,score,flag\\n"
    for r in records:
        flag = "HIGH" if r["score"] >= 80 else "LOW"
        report = report + str(r["id"]) + "," + str(r["score"]) + "," + flag + "\\n"
    return report""",
        "test_harness": """def run_tests(fn):
    sample = [{"id": 1, "score": 85}, {"id": 2, "score": 40}]
    assert fn(sample) == "id,score,flag\\n1,85,HIGH\\n2,40,LOW\\n"
    assert fn([]) == "id,score,flag\\n"
    big = [{"id": i, "score": i % 100} for i in range(4000)]
    out = fn(big)
    assert out.startswith("id,score,flag\\n0,0,LOW\\n") and out.endswith("3999,99,HIGH\\n")""",
    },
    {
        "task_id": "opt_005_first_unique_char",
        "func_name": "first_non_repeating_index",
        "slow_code": """def first_non_repeating_index(s: str) -> int:
    for i in range(len(s)):
        found_dup = False
        for j in range(len(s)):
            if i != j and s[i] == s[j]:
                found_dup = True
                break
        if not found_dup:
            return i
    return -1""",
        "test_harness": """def run_tests(fn):
    assert fn("leetcode") == 0
    assert fn("loveleetcode") == 2
    assert fn("aabb") == -1
    assert fn("") == -1
    s = ("abcdefghij" * 250) + "Z" + ("abcdefghij" * 250)
    assert fn(s) == 2500""",
    },
    {
        "task_id": "opt_006_sliding_window_max_sum",
        "func_name": "max_window_sum",
        "slow_code": """def max_window_sum(nums: list[int], k: int) -> int:
    if k <= 0 or k > len(nums):
        return 0
    best = None
    for i in range(len(nums) - k + 1):
        curr = sum(nums[i : i + k])
        if best is None or curr > best:
            best = curr
    return best""",
        "test_harness": """def run_tests(fn):
    assert fn([2, 1, 5, 1, 3, 2], 3) == 9
    assert fn([-4, -2, -1, -5], 2) == -3
    assert fn([1, 2], 5) == 0
    arr = [i % 17 - 8 for i in range(3000)]
    assert fn(arr, 400) == 36""",
    },
    {
        "task_id": "opt_007_anagram_grouping",
        "func_name": "group_anagrams_sorted",
        "slow_code": """def group_anagrams_sorted(words: list[str]) -> list[list[str]]:
    used = [False] * len(words)
    groups = []
    for i in range(len(words)):
        if used[i]:
            continue
        group = [words[i]]
        used[i] = True
        sig_i = sorted(words[i])
        for j in range(i + 1, len(words)):
            if not used[j] and sorted(words[j]) == sig_i:
                group.append(words[j])
                used[j] = True
        groups.append(sorted(group))
    return sorted(groups)""",
        "test_harness": """def run_tests(fn):
    assert fn(["eat", "tea", "tan", "ate", "nat", "bat"]) == [["ate", "eat", "tea"], ["bat"], ["nat", "tan"]]
    assert fn([]) == []
    words = ["abc", "bca", "cab", "xyz", "zyx", "qwe"] * 120
    res = fn(words)
    assert len(res) == 3 and len(res[0]) == 360""",
    },
    {
        "task_id": "opt_008_matrix_diagonal_trace",
        "func_name": "sum_main_and_anti_diagonals",
        "slow_code": """def sum_main_and_anti_diagonals(mat: list[list[int]]) -> int:
    n = len(mat)
    total = 0
    for r in range(n):
        for c in range(n):
            if r == c or r + c == n - 1:
                total += mat[r][c]
    return total""",
        "test_harness": """def run_tests(fn):
    assert fn([[1, 2, 3], [4, 5, 6], [7, 8, 9]]) == 25
    assert fn([[5]]) == 5
    assert fn([]) == 0
    n = 350
    m = [[1] * n for _ in range(n)]
    assert fn(m) == 2 * n""",
    },
    {
        "task_id": "opt_009_missing_numbers",
        "func_name": "find_missing_in_range",
        "slow_code": """def find_missing_in_range(nums: list[int], upper: int) -> list[int]:
    missing = []
    for candidate in range(1, upper + 1):
        if candidate not in nums:
            missing.append(candidate)
    return missing""",
        "test_harness": """def run_tests(fn):
    assert fn([4, 3, 2, 7, 8, 2, 3, 1], 8) == [5, 6]
    assert fn([], 3) == [1, 2, 3]
    nums = [i for i in range(1, 2501) if i % 7 != 0]
    assert fn(nums, 2500) == [i for i in range(7, 2501, 7)]""",
    },
    {
        "task_id": "opt_010_longest_consecutive_seq",
        "func_name": "longest_consecutive_length",
        "slow_code": """def longest_consecutive_length(nums: list[int]) -> int:
    if not nums:
        return 0
    best = 1
    for x in nums:
        curr = x
        streak = 1
        while (curr + 1) in nums:
            curr += 1
            streak += 1
        if streak > best:
            best = streak
    return best""",
        "test_harness": """def run_tests(fn):
    assert fn([100, 4, 200, 1, 3, 2]) == 4
    assert fn([]) == 0
    assert fn([7, 7, 7]) == 1
    arr = list(range(900, 0, -1))
    assert fn(arr) == 900""",
    },
]

def calibrate_task(task: dict, repeats: int = 15) -> float:
    ns: dict = {}
    exec(task["slow_code"] + "\n" + task["test_harness"], ns) # add the function and run_tests
    fn = ns[task["func_name"]]  # retrieve the function object
    run_tests = ns["run_tests"] # retrieve the test function
    run_tests(fn)  # Warmup
    timings = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        run_tests(fn)
        timings.append((time.perf_counter() - t0) * 1000.0)
    return round(statistics.median(timings), 4)

def main():
    out_path = Path("data/sample_tasks.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for task in RAW_TASKS:
            baseline_ms = calibrate_task(task)
            record = {**task, "baseline_ms": baseline_ms}
            f.write(json.dumps(record) + "\n")
            print(f"Calibrated {task['task_id']}: {baseline_ms:.3f} ms")

if __name__ == "__main__":
    main()
