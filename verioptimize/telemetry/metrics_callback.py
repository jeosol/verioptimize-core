# Pass@k, Speedup, KL & Entropy Logger
import json
import math
import statistics
from pathlib import Path
import torch
from transformers import TrainerCallback
from verioptimize.sandbox.local_runner import verify_and_benchmark

def estimate_pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased Chen et al. (2021) estimator for pass@k given n samples and c passes."""
    if n - c < k:
        return 1.0
    return 1.0 - math.prod(1.0 - k / i for i in range(n - c + 1, n + 1))

class VeriOptimizeTelemetryCallback(TrainerCallback):
    def __init__(
        self,
        eval_tasks: list[dict],
        tokenizer,
        system_prompt: str,
        log_path: str = "outputs/telemetry.jsonl",
        eval_every_steps: int = 10,
        num_samples: int = 8,
        temperature: float = 0.8,
        max_new_tokens: int = 768,
    ):
        self.eval_tasks = eval_tasks
        self.tokenizer = tokenizer
        self.system_prompt = system_prompt
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.eval_every_steps = eval_every_steps
        self.num_samples = num_samples
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.latest_train_metrics: dict = {}

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            self.latest_train_metrics.update(logs)

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if state.global_step == 0 or state.global_step % self.eval_every_steps != 0:
            return
        if model is None:
            return
        metrics = self.evaluate_model(model, step=state.global_step)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(metrics) + "\n")
        print(
            f"[Step {state.global_step}] "
            f"pass@1={metrics['pass_at_1']:.3f} | "
            f"pass@{self.num_samples}={metrics[f'pass_at_{self.num_samples}']:.3f} | "
            f"median_speedup={metrics['median_speedup']:.2f}x | "
            f"kl={metrics.get('kl', float('nan')):.4f} | "
            f"entropy={metrics['mean_token_entropy']:.4f}"
        )

    @torch.no_grad()
    def evaluate_model(self, model, step: int) -> dict:
        was_training = model.training
        model.eval()
        device = next(model.parameters()).device

        pass1_scores: list[float] = []
        passk_scores: list[float] = []
        passing_speedups: list[float] = []
        token_entropies: list[float] = []
        valid_syntax_count = 0
        total_samples = 0

        for task in self.eval_tasks:
            messages = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": f"Optimize `{task['func_name']}`:\n```python\n{task['slow_code']}\n```"},
            ]
            prompt_text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self.tokenizer(prompt_text, return_tensors="pt").to(device)
            prompt_len = inputs["input_ids"].shape[1]

            gen_out = model.generate(
                **inputs,
                do_sample=True,
                temperature=self.temperature,
                top_p=0.95,
                num_return_sequences=self.num_samples,
                max_new_tokens=self.max_new_tokens,
                pad_token_id=self.tokenizer.pad_token_id,
                return_dict_in_generate=True,
                output_scores=True,
            )

            # Compute average token-level Shannon entropy across generated steps
            #if gen_out.scores:
            #    step_entropies = []
            #    for logits in gen_out.scores:
            #        probs = torch.softmax(logits.float(), dim=-1)
            #        log_probs = torch.log_softmax(logits.float(), dim=-1)
            #        ent = -(probs * log_probs).sum(dim=-1).mean().item()
            #        step_entropies.append(ent)
            #    token_entropies.append(statistics.mean(step_entropies))

            if gen_out.scores:
                step_entropies = []
                for logits in gen_out.scores:
                    logits_f32 = logits.float()
                    probs = torch.softmax(logits_f32, dim=-1)
                    log_probs = torch.log_softmax(logits_f32, dim=-1)
                    # Avoid 0.0 * (-inf) = NaN for tokens masked out by top_p
                    p_log_p = torch.where(probs > 0, probs * log_probs, torch.zeros_like(probs))
                    ent = -p_log_p.sum(dim=-1).mean().item()
                    step_entropies.append(ent)
                token_entropies.append(statistics.mean(step_entropies))


            passed_in_group = 0
            for seq in gen_out.sequences:
                completion = self.tokenizer.decode(seq[prompt_len:], skip_special_tokens=True)
                res = verify_and_benchmark(
                    completion=completion,
                    func_name=task["func_name"],
                    test_harness=task["test_harness"],
                    baseline_ms=float(task["baseline_ms"]),
                )
                total_samples += 1
                if res.valid_syntax:
                    valid_syntax_count += 1
                if res.passed_tests:
                    passed_in_group += 1
                    passing_speedups.append(res.speedup_ratio)

            pass1_scores.append(estimate_pass_at_k(self.num_samples, passed_in_group, 1))
            passk_scores.append(estimate_pass_at_k(self.num_samples, passed_in_group, self.num_samples))

        if was_training:
            model.train()

        return {
            "step": step,
            "pass_at_1": round(statistics.mean(pass1_scores), 4),
            f"pass_at_{self.num_samples}": round(statistics.mean(passk_scores), 4),
            "syntax_valid_rate": round(valid_syntax_count / max(total_samples, 1), 4),
            "median_speedup": round(statistics.median(passing_speedups), 4) if passing_speedups else 0.0,
            "p90_speedup": round(sorted(passing_speedups)[int(0.9 * (len(passing_speedups) - 1))], 4)
            if passing_speedups else 0.0,
            "mean_token_entropy": round(statistics.mean(token_entropies), 4) if token_entropies else 0.0,
            "kl": self.latest_train_metrics.get("kl"),
            "train_reward": self.latest_train_metrics.get("reward"),
        }
