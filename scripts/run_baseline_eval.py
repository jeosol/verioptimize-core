# Step 0 Pre-RL Benchmark + Plotter
import argparse
import json
from pathlib import Path
import torch
from peft import PeftModel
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

def print_comparison_table(log_path: str):
    rows = [json.loads(line) for line in Path(log_path).read_text().splitlines() if line.strip()]
    if not rows:
        return
    passk_key = next((k for k in rows[0].keys() if k.startswith("pass_at_") and k != "pass_at_1"), "pass_at_8")
    print("\n=== VeriOptimize Evaluation Summary ===")
    header = f"{'Step':>6} | {'Label':<16} | {'pass@1':>7} | {passk_key:>7} | {'Syntax':>7} | {'Med Speedup':>11} | {'Entropy':>8}"
    print(header)
    print("-" * len(header))
    for r in rows:
        label = r.get("label", "base" if r["step"] == 0 else f"ckpt-{r['step']}")
        print(
            f"{r['step']:>6} | {label:<16} | "
            f"{r['pass_at_1']:>7.3f} | {r[passk_key]:>7.3f} | "
            f"{r['syntax_valid_rate']:>7.3f} | {r['median_speedup']:>10.2f}x | "
            f"{r['mean_token_entropy']:>8.4f}"
        )
    print()

def generate_plots(log_path: str, out_dir: str = "outputs/plots"):
    import matplotlib.pyplot as plt

    rows = [json.loads(line) for line in Path(log_path).read_text().splitlines() if line.strip()]
    if len(rows) < 2:
        print("Need at least 2 logged steps in telemetry.jsonl to render progression curves.")
        return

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
    parser.add_argument("--adapter-path", default=None, help="Path to saved LoRA checkpoint directory")
    parser.add_argument("--step", type=int, default=0, help="Step number to record in telemetry log")
    parser.add_argument("--label", default=None, help="Human-readable label (e.g. step0-base, step150-grpo)")
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--append", action="store_true", help="Append to existing telemetry.jsonl instead of overwriting")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    if args.plot_only:
        print_comparison_table(args.log)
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

    if args.adapter_path:
        print(f"Loading LoRA adapter from {args.adapter_path}...")
        model = PeftModel.from_pretrained(model, args.adapter_path)
        model = model.merge_and_unload()

    callback = VeriOptimizeTelemetryCallback(
        eval_tasks=tasks,
        tokenizer=tokenizer,
        system_prompt=SYSTEM_PROMPT,
        log_path=args.log,
        num_samples=args.samples,
    )
    metrics = callback.evaluate_model(model, step=args.step)
    metrics["label"] = args.label or ("step0-base" if args.step == 0 else f"step{args.step}-grpo")

    log_file = Path(args.log)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if args.append else "w"
    with log_file.open(mode, encoding="utf-8") as f:
        f.write(json.dumps(metrics) + "\n")

    print("Evaluation Metrics:", json.dumps(metrics, indent=2))
    print_comparison_table(args.log)

if __name__ == "__main__":
    main()
