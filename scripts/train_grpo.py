# Single-Node RTX Pro 5000 72GB GRPO Loop
import json
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoTokenizer
from trl import GRPOConfig, GRPOTrainer
from verioptimize.rewards.code_perf_reward import correctness_and_speed_reward

MODEL_ID = "Qwen/Qwen2.5-Coder-7B-Instruct"

SYSTEM_PROMPT = (
    "You are a systems performance engineer. Optimize the given Python function "
    "for algorithmic complexity and execution speed while preserving exact output "
    "equivalence across all edge cases. Return ONLY a single ```python code block."
)

def load_tasks(path: str) -> Dataset:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            rows.append({
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"Optimize `{item['func_name']}`:\n```python\n{item['slow_code']}\n```"},
                ],
                "func_name": item["func_name"],
                "test_harness": item["test_harness"],
                "baseline_ms": float(item["baseline_ms"]),
            })
    return Dataset.from_list(rows)

def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset = load_tasks("data/sample_tasks.jsonl")

    peft_config = LoraConfig(
        r=32,
        lora_alpha=64,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )

    training_args = GRPOConfig(
        output_dir="outputs/qwen25-coder-7b-grpo-m1",
        learning_rate=1e-5,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        num_generations=8,              # Group size G=8 per prompt
#       max_prompt_length=1024,
        max_completion_length=1024,
        num_train_epochs=15,
        beta=0.04,                      # KL penalty against reference policy to prevent collapse
        bf16=True,
        logging_steps=1,
        save_steps=25,
        report_to="none",
    )

    trainer = GRPOTrainer(
        model=MODEL_ID,
        reward_funcs=correctness_and_speed_reward,
        args=training_args,
        train_dataset=dataset,
        peft_config=peft_config,
        processing_class=tokenizer,
    )
    trainer.train()

if __name__ == "__main__":
    main()

