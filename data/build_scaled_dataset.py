import json
import random
import statistics
import time
from pathlib import Path

def make_hash_join_task(idx: int, rng: random.Random) -> dict:
    key_col = rng.choice(["user_id", "account_id", "sku", "device_id", "order_id"])
    val_col = rng.choice(["amount", "latency_ms", "score", "bytes_tx", "quantity"])
    n_left = rng.randint(1400, 2200)
    n_right = rng.randint(1400, 2200)
    fn_name = f"aggregate_matching_{key_col}_{idx}"
    slow_code = f"""def {fn_name}(left_rows: list[dict], right_rows: list[dict]) -> dict:
    totals = {{}}
    for l in left_rows:
        k = l["{key_col}"]
        matched_sum = 0
        found = False
        for r in right_rows:
            if r["{key_col}"] == k:
                matched_sum += r["{val_col}"]
                found = True
        if found:
            totals[k] = totals.get(k, 0) + l["{val_col}"] + matched_sum
    return totals"""
    test_harness = f"""def run_tests(fn):
    l_small = [{{"{key_col}": "A", "{val_col}": 10}}, {{"{key_col}": "B", "{val_col}": 5}}, {{"{key_col}": "A", "{val_col}": 3}}]
    r_small = [{{"{key_col}": "A", "{val_col}": 2}}, {{"{key_col}": "C", "{val_col}": 9}}]
    assert fn(l_small, r_small) == {{"A": 17}}
    assert fn([], r_small) == {{}}
    assert fn(l_small, []) == {{}}
    l_big = [{{"{key_col}": f"K{{i % 350}}", "{val_col}": (i * 7) % 50}} for i in range({n_left})]
    r_big = [{{"{key_col}": f"K{{(i * 3) % 400}}", "{val_col}": (i * 11) % 40}} for i in range({n_right})]
    out = fn(l_big, r_big)
    assert out["K0"] == sum(x["{val_col}"] for x in l_big if x["{key_col}"] == "K0") + (
        sum(1 for x in l_big if x["{key_col}"] == "K0") * sum(y["{val_col}"] for y in r_big if y["{key_col}"] == "K0")
    )
    assert "K399" not in out"""
    return {"task_id": f"train_or_val_{idx:03d}_hash_join", "category": "hash_join", "func_name": fn_name, "slow_code": slow_code, "test_harness": test_harness}

def make_prefix_query_task(idx: int, rng: random.Random) -> dict:
    thresh = rng.randint(10, 40)
    n_arr = rng.randint(1500, 2400)
    n_q = rng.randint(700, 1100)
    fn_name = f"count_above_threshold_ranges_{idx}"
    slow_code = f"""def {fn_name}(values: list[int], windows: list[tuple[int, int]]) -> list[int]:
    ans = []
    for start, end in windows:
        cnt = 0
        for i in range(start, end + 1):
            if values[i] >= {thresh}:
                cnt += 1
        ans.append(cnt)
    return ans"""
    test_harness = f"""def run_tests(fn):
    vals = [{thresh - 1}, {thresh}, {thresh + 5}, {thresh - 10}, {thresh}]
    assert fn(vals, [(0, 4), (1, 2), (0, 0)]) == [3, 2, 0]
    arr = [(i * 13) % 60 for i in range({n_arr})]
    qs = [(i % 400, {n_arr - 1} - (i % 400)) for i in range({n_q})]
    res = fn(arr, qs)
    expected_0 = sum(1 for x in arr[qs[0][0]:qs[0][1]+1] if x >= {thresh})
    assert len(res) == {n_q} and res[0] == expected_0"""
    return {"task_id": f"train_or_val_{idx:03d}_prefix_sum", "category": "prefix_sum", "func_name": fn_name, "slow_code": slow_code, "test_harness": test_harness}

def make_sqlite_query_task(idx: int, rng: random.Random) -> dict:
    min_status = rng.choice([400, 500])
    n_rows = rng.randint(3500, 5500)
    fn_name = f"summarize_error_endpoints_{idx}"
    slow_code = f"""import sqlite3

def {fn_name}(events: list[tuple[str, int, float]]) -> list[tuple[str, int, float]]:
    conn = sqlite3.connect(":memory:")
    cur = conn.cursor()
    cur.execute("CREATE TABLE logs (endpoint TEXT, status INT, latency REAL)")
    cur.executemany("INSERT INTO logs VALUES (?, ?, ?)", events)
    cur.execute("SELECT DISTINCT endpoint FROM logs")
    endpoints = [row[0] for row in cur.fetchall()]
    out = []
    for ep in endpoints:
        cur.execute(
            "SELECT COUNT(*), AVG(latency) FROM logs WHERE endpoint = ? AND status >= {min_status}",
            (ep,),
        )
        cnt, avg_lat = cur.fetchone()
        if cnt and cnt > 0:
            out.append((ep, cnt, round(avg_lat, 4)))
    conn.close()
    return sorted(out)"""
    test_harness = f"""def run_tests(fn):
    sample = [
        ("/api/v1/pay", 500, 120.0),
        ("/api/v1/pay", 200, 15.0),
        ("/api/v1/pay", 502, 180.0),
        ("/api/v1/health", 200, 2.0),
    ]
    assert fn(sample) == [("/api/v1/pay", 2, 150.0)]
    assert fn([]) == []
    big = [(f"/svc/route_{{i % 85}}", 500 if i % 4 == 0 else 200, float((i % 90) + 10)) for i in range({n_rows})]
    res = fn(big)
    assert len(res) == 85 and res[0][0] == "/svc/route_0" """
    return {"task_id": f"train_or_val_{idx:03d}_sqlite_agg", "category": "sqlite_query", "func_name": fn_name, "slow_code": slow_code, "test_harness": test_harness}

def make_dedup_window_task(idx: int, rng: random.Random) -> dict:
    n_items = rng.randint(2500, 4000)
    fn_name = f"latest_unique_events_{idx}"
    slow_code = f"""def {fn_name}(stream: list[tuple[str, int]]) -> list[tuple[str, int]]:
    # Keep only the LAST occurrence of each event_id while preserving order of last appearance
    result = []
    for i, (eid, ts) in enumerate(stream):
        seen_later = False
        for j in range(i + 1, len(stream)):
            if stream[j][0] == eid:
                seen_later = True
                break
        if not seen_later:
            result.append((eid, ts))
    return result"""
    test_harness = f"""def run_tests(fn):
    assert fn([("a", 1), ("b", 2), ("a", 3), ("c", 4), ("b", 5)]) == [("a", 3), ("c", 4), ("b", 5)]
    assert fn([]) == []
    big = [(f"ev_{{i % 450}}", i) for i in range({n_items})]
    out = fn(big)
    assert len(out) == 450 and out[-1] == (f"ev_{{({n_items}-1) % 450}}", {n_items}-1)"""
    return {"task_id": f"train_or_val_{idx:03d}_dedup_stream", "category": "stream_dedup", "func_name": fn_name, "slow_code": slow_code, "test_harness": test_harness}

def make_numeric_pairwise_task(idx: int, rng: random.Random) -> dict:
    n_pts = rng.randint(500, 750)
    fn_name = f"sum_squared_deviations_{idx}"
    slow_code = f"""def {fn_name}(xs: list[float]) -> float:
    # Compute sum_{{i < j}} (xs[i] - xs[j])^2
    n = len(xs)
    total = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            diff = xs[i] - xs[j]
            total += diff * diff
    return round(total, 6)"""
    test_harness = f"""def run_tests(fn):
    assert abs(fn([1.0, 2.0, 4.0]) - 14.0) < 1e-5
    assert fn([]) == 0.0
    assert fn([5.5]) == 0.0
    arr = [float((i % 25) - 12) * 0.5 for i in range({n_pts})]
    val = fn(arr)
    mean = sum(arr) / len(arr)
    expected = round(len(arr) * sum((x - mean) ** 2 for x in arr), 6)
    assert abs(val - expected) < 1e-3"""
    return {"task_id": f"train_or_val_{idx:03d}_algebraic_opt", "category": "numeric_algebra", "func_name": fn_name, "slow_code": slow_code, "test_harness": test_harness}

GENERATORS = [
    make_hash_join_task,
    make_prefix_query_task,
    make_sqlite_query_task,
    make_dedup_window_task,
    make_numeric_pairwise_task,
]

def calibrate_task(task: dict, repeats: int = 10) -> float:
    ns: dict = {}
    exec(task["slow_code"] + "\n" + task["test_harness"], ns)
    fn = ns[task["func_name"]]
    run_tests = ns["run_tests"]
    run_tests(fn)
    timings = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        run_tests(fn)
        timings.append((time.perf_counter() - t0) * 1000.0)
    return round(statistics.median(timings), 4)

def build_split(split_name: str, count: int, seed: int, out_path: Path):
    rng = random.Random(seed)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for i in range(count):
            gen_fn = GENERATORS[i % len(GENERATORS)]
            task = gen_fn(i, rng)
            task["task_id"] = task["task_id"].replace("train_or_val", split_name)
            task["baseline_ms"] = calibrate_task(task)
            f.write(json.dumps(task) + "\n")
            if (i + 1) % 25 == 0:
                print(f"[{split_name}] Calibrated {i + 1}/{count} tasks...")

def main():
    build_split("train", count=100, seed=42, out_path=Path("data/train_100.jsonl"))
    build_split("val", count=25, seed=999, out_path=Path("data/val_25.jsonl"))
    print("Done! Generated data/train_100.jsonl and data/val_25.jsonl.")

if __name__ == "__main__":
    main()
