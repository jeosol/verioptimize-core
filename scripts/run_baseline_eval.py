# Step 0 Pre-RL Benchmark + Plotter
import argparse
import json
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from verioptimize.telemetry.metrics_callback import VeriOptimizeTelemetryCallback

MODEL_ID = "Qwen/Qwen2.5-Coder-7B-Instruct"

SYSTEM_PROMPT = (
    "You are a systems performance engineer. Optimize the given Python function "
    "for algorithmic complexity and execution speed while preserving exact output "
    "equivalence across all edge cases. Return ONLY a single ```python code block."
)

def load_raw_tasks(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def generate_plots(log_path: str, out_dir: str = "outputs/plots"):
    import matplotlib.pyplot as plt

    rows = [json.loads(line) for line in Path(log_path).read_text().splitlines() if line.strip()]
    steps = [r["step"] for r in rows]
    pass1 = [r["pass_at_1"] for r in rows]
    passk_key = next(k for k in rows[0].keys() if k.startswith("pass_at_") and k != "pass_at_1")
    passk = [r[passk_key] for r in rows]
    speedup = [r["median_speedup"] for r in rows]
    entropy = [r["mean_token_entropy"] for r in rows]
    kl = [r["kl"] if r["kl"] is not None else 0.0 for r in rows]

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    axes[0].plot(steps, pass1, marker="o", label="pass@1")
    axes[0].plot(steps, passk, marker="s", label=passk_key)
    axes[0].set_title("Functional Equivalence (Pass@k)")
    axes[0].set_xlabel("GRPO Step")
    axes[0].set_ylim(0, 1.05)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(steps, speedup, marker="o", color="tab:green")
    axes[1].axhline(1.0, linestyle="--", color="gray", label="Baseline (1.0x)")
    axes[1].set_title("Median Verified Speedup")
    axes[1].set_xlabel("GRPO Step")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(steps, entropy, marker="o", color="tab:purple", label="Token Entropy")
    ax2_twin = axes[2].twinx()
    ax2_twin.plot(steps, kl, marker="^", linestyle="--", color="tab:red", label="KL Divergence")
    axes[2].set_title("Collapse Guardrails (Entropy & KL)")
    axes[2].set_xlabel("GRPO Step")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    out_file = Path(out_dir) / "grpo_telemetry_curves.png"
    plt.savefig(out_file, dpi=180)
    print(f"Saved telemetry plot to {out_file}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", default="data/sample_tasks.jsonl")
    parser.add_argument("--log", default="outputs/telemetry.jsonl")
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    if args.plot_only:
        generate_plots(args.log)
        return

    tasks = load_raw_tasks(args.tasks)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="auto",
    )

    callback = VeriOptimizeTelemetryCallback(
        eval_tasks=tasks,
        tokenizer=tokenizer,
        system_prompt=SYSTEM_PROMPT,
        log_path=args.log,
        num_samples=args.samples,
        eval_every_steps=5,
    )
    step0_metrics = callback.evaluate_model(model, step=0)
    with Path(args.log).open("w", encoding="utf-8") as f:
        f.write(json.dumps(step0_metrics) + "\n")
    print("Baseline Step 0 Metrics:", json.dumps(step0_metrics, indent=2))

if __name__ == "__main__":
    main()

