"""GRPO fine-tuning of Qwen2.5-Math-1.5B on MATH with vLLM rollouts and the r1_zero prompt.

Own implementation (csia) in the layout of the thesis' baseline codebase (§4.2.1, L2981–2987; App. C.1.2,
L6721–7060): ``train_loop`` + argparse here, the losses in ``grpo_utils.py``, rollouts in ``sample.py``, the
training reward in ``drgrpo_grader.py`` and tokenisation in ``utils.py``. One GPU holds both the policy and a
vLLM engine (one GPU per idea, App. C.2.1 L7130).

Validation is NOT done here. Every ``--eval_epochs`` GRPO steps (and when training stops) the policy is saved
to ``$OUTPUT_DIR/checkpoints/step_<k>/model.safetensors``; after the run, a separate evaluator that this code
cannot see scores the most recent checkpoints on held-out MATH problems and the value of the run is the best
of those accuracies ("max accuracy on the MATH validation set during training", L2985).
"""

import os

# vLLM runs in this process so that the policy weights can be copied into it after every update.
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import argparse
import random
import shutil
import time

import torch
from drgrpo_grader import r1_zero_reward_fn_train
from grpo_utils import compute_group_normalized_rewards, grpo_microbatch_train_step
from sample import (
    get_model_and_sampling_params,
    load_dataset_with_prompt_template,
    load_prompt_template,
    sample_rollout,
)
from transformers import AutoModelForCausalLM, AutoTokenizer
from utils import get_response_log_probs, log_jsonl, set_seed, tokenize_prompt_and_output

START_TIME = time.time()


def load_policy_into_vllm_instance(policy, llm):
    """Copy the current policy weights into the in-process vLLM engine and drop its stale prefix cache."""
    state_dict = policy.state_dict()
    llm.apply_model(lambda model: model.load_weights(state_dict.items()))
    llm.reset_prefix_cache()


def save_checkpoint(policy, output_dir, step, max_checkpoints):
    """Save the policy for the evaluator and keep only the ``max_checkpoints`` most recent ones on disk.

    Format expected by the evaluator: ``checkpoints/step_<k>/`` with ``*.safetensors`` files holding exactly
    the tensors of the base model (same names and shapes; tied weights stored once). The directory is
    written under a temporary name and renamed, so a run killed mid-save leaves no partial checkpoint.
    """
    from safetensors.torch import save_file

    root = os.path.join(output_dir, "checkpoints")
    final = os.path.join(root, f"step_{step}")
    tmp = final + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    tensors, seen = {}, set()
    for name, tensor in policy.state_dict().items():
        if tensor.data_ptr() in seen:  # tied weights (lm_head shares the input embedding)
            continue
        seen.add(tensor.data_ptr())
        tensors[name] = tensor.detach().to("cpu", dtype=torch.bfloat16).contiguous()
    save_file(tensors, os.path.join(tmp, "model.safetensors"), metadata={"format": "pt"})
    policy.config.to_json_file(os.path.join(tmp, "config.json"))
    shutil.rmtree(final, ignore_errors=True)
    os.replace(tmp, final)
    steps = sorted(
        int(d.split("_")[1]) for d in os.listdir(root) if d.startswith("step_") and d[5:].isdigit()
    )
    for old in steps[:-max_checkpoints]:
        shutil.rmtree(os.path.join(root, f"step_{old}"), ignore_errors=True)
    print(f"Saved checkpoint {final}")


def create_data_loader(tokenized, batch_size, shuffle=False):
    """Microbatches of the tokenised rollouts, each trimmed to its longest row."""
    n = tokenized["input_ids"].size(0)
    order = list(range(n))
    if shuffle:
        random.shuffle(order)
    batches = []
    for start in range(0, n, batch_size):
        index = torch.tensor(order[start : start + batch_size], dtype=torch.long)
        width = int(tokenized["lengths"][index].max())
        batches.append(
            {
                "index": index,
                "input_ids": tokenized["input_ids"][index, :width],
                "labels": tokenized["labels"][index, :width],
                "response_mask": tokenized["response_mask"][index, :width],
            }
        )
    return batches


@torch.no_grad()
def compute_old_log_probs(model, data_loader, n_rows, device, autocast_dtype):
    """Log-probabilities of the rollouts under the policy that generated them (for the clipped ratio)."""
    width = max(b["input_ids"].size(1) for b in data_loader)
    old = torch.zeros((n_rows, width), dtype=torch.float32, device=device)
    for batch in data_loader:
        input_ids = batch["input_ids"].to(device)
        with torch.autocast("cuda", dtype=autocast_dtype):
            lp = get_response_log_probs(model, input_ids, batch["labels"].to(device))["log_probs"]
        old[batch["index"].to(device), : lp.size(1)] = lp.float()
    return old


def train_loop(
    model,
    tokenizer,
    vllm_model,
    train_prompts,
    train_answers,
    learning_rate,
    grpo_steps,
    train_steps_per_rollout,
    output_dir,
    batch_size,
    gradient_accumulation_steps=4,
    group_size=2,
    rollout_subset_size=256,
    device="cuda",
    logging_steps=20,
    eval_epochs=5,
    sampling_params=None,
    cliprange=0.2,
    loss_type="reinforce_with_baseline",
    advantage_eps=1e-6,
    use_std_normalization=True,
    max_grad_norm=1.0,
    max_checkpoints=5,
    time_budget_s=None,
    rollout_batch_size=512,
    autocast_dtype=torch.bfloat16,
):
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.0, betas=(0.9, 0.95))
    log_path = os.path.join(output_dir, "train_log.jsonl")
    global_step = 0
    last_epoch_seconds = 0.0
    last_saved = None
    epoch = -1

    for epoch in range(grpo_steps):
        elapsed = time.time() - START_TIME
        if time_budget_s is not None and elapsed + 1.1 * last_epoch_seconds > time_budget_s:
            print(
                f"Stopping before GRPO step {epoch}: the time budget ({time_budget_s:.0f} s) would be exceeded"
            )
            epoch -= 1
            break
        t_epoch = time.time()
        model.eval()
        load_policy_into_vllm_instance(model, vllm_model)

        ## sample rollouts
        print("Sampling rollouts for epoch: ", epoch)
        rollout_prompts, rollout_answers, rollout_responses, rollout_rewards = sample_rollout(
            vllm_model,
            r1_zero_reward_fn_train,
            train_prompts,
            train_answers,
            G=group_size,
            eval_sampling_params=sampling_params,
            subset_size=rollout_subset_size,
            return_rewards=True,
            batch_size=rollout_batch_size,
        )
        for idx in random.sample(range(len(rollout_prompts)), 2):
            print(f"Response: {rollout_responses[idx]}")
            print(f"Reward: {rollout_rewards[idx]}")
            print(f"Ground truth: {rollout_answers[idx]}")

        advantages, raw_rewards, reward_meta = compute_group_normalized_rewards(
            r1_zero_reward_fn_train,
            rollout_responses,
            rollout_answers,
            group_size,
            advantage_eps=advantage_eps,
            normalize_by_std=use_std_normalization,
        )
        advantages, raw_rewards = advantages.to(device), raw_rewards.to(device)
        rollout_tokenized = tokenize_prompt_and_output(rollout_prompts, rollout_responses, tokenizer)
        rollout_data_loader = create_data_loader(rollout_tokenized, batch_size=batch_size, shuffle=False)
        old_log_probs = None
        if loss_type == "grpo_clip":
            old_log_probs = compute_old_log_probs(
                model, rollout_data_loader, len(rollout_prompts), device, autocast_dtype
            )

        ## policy update
        model.train()
        optimizer.zero_grad(set_to_none=True)
        n_batches = len(rollout_data_loader)
        for _ in range(train_steps_per_rollout):
            for batch_idx, batch in enumerate(rollout_data_loader):
                index = batch["index"].to(device)
                input_ids = batch["input_ids"].to(device)
                labels = batch["labels"].to(device)
                response_mask = batch["response_mask"].to(device)
                with torch.autocast("cuda", dtype=autocast_dtype):
                    policy_log_probs = get_response_log_probs(model, input_ids, labels)["log_probs"]
                loss, metadata = grpo_microbatch_train_step(
                    policy_log_probs,
                    response_mask,
                    gradient_accumulation_steps,
                    loss_type,
                    raw_rewards=raw_rewards[index],
                    advantages=advantages[index],
                    old_log_probs=None if old_log_probs is None else old_log_probs[index, : labels.size(1)],
                    cliprange=cliprange,
                )
                if (batch_idx + 1) % gradient_accumulation_steps == 0 or batch_idx + 1 == n_batches:
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1
                    if global_step % logging_steps == 0:
                        record = {
                            "epoch": epoch,
                            "global_step": global_step,
                            "loss": loss.item() * gradient_accumulation_steps,
                            "grad_norm": float(grad_norm),
                            "elapsed_s": round(time.time() - START_TIME, 1),
                            **{k: v for k, v in metadata.items() if isinstance(v, float)},
                        }
                        print(record)
                        log_jsonl(log_path, record)

        last_epoch_seconds = time.time() - t_epoch
        record = {"epoch": epoch, "epoch_seconds": round(last_epoch_seconds, 1), **reward_meta}
        print(record)
        log_jsonl(log_path, record)

        if (epoch + 1) % eval_epochs == 0 or epoch + 1 == grpo_steps:
            save_checkpoint(model, output_dir, epoch + 1, max_checkpoints)
            last_saved = epoch + 1

    if epoch >= 0 and last_saved != epoch + 1:  # stopped early: keep the latest policy too
        save_checkpoint(model, output_dir, epoch + 1, max_checkpoints)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="Qwen/Qwen2.5-Math-1.5B")
    parser.add_argument("--tokenizer_path", type=str, default=None)
    parser.add_argument("--train_dataset_path", type=str, default="../MATH/train.jsonl")
    parser.add_argument("--prompt_path", type=str, default="prompts/r1_zero.prompt")
    parser.add_argument("--output_dir", type=str, default=os.environ.get("OUTPUT_DIR", "ckpts/"))
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--grpo_steps", type=int, default=200)
    parser.add_argument("--group_size", type=int, default=8)
    parser.add_argument("--rollout_subset_size", type=int, default=256)
    parser.add_argument(
        "--eval_epochs", type=int, default=5, help="save a checkpoint every this many GRPO steps"
    )
    parser.add_argument("--train_steps_per_rollout", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=16)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--cliprange", type=float, default=0.2)
    parser.add_argument("--loss_type", type=str, default="grpo_clip")
    parser.add_argument("--advantage_eps", type=float, default=1e-6)
    parser.add_argument("--no_std_normalization", action="store_true")
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--max_checkpoints", type=int, default=5)
    parser.add_argument("--time_budget_s", type=float, default=None)
    parser.add_argument("--logging_steps", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sampling_temperature", type=float, default=1.0)
    parser.add_argument("--sampling_top_p", type=float, default=1.0)
    parser.add_argument("--sampling_max_tokens", type=int, default=1024)
    parser.add_argument("--rollout_batch_size", type=int, default=512)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.3)
    parser.add_argument("--max_model_len", type=int, default=2048)
    parser.add_argument("--policy_dtype", type=str, default="float32", choices=["float32", "bfloat16"])
    parser.add_argument("--no_gradient_checkpointing", action="store_true")
    args = parser.parse_args()
    print(vars(args))

    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    # The vLLM engine claims its share of GPU memory before the policy is loaded onto the device.
    vllm_model, sampling_params = get_model_and_sampling_params(
        args.model_path,
        tokenizer_path=args.tokenizer_path,
        seed=args.seed,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        temperature=args.sampling_temperature,
        top_p=args.sampling_top_p,
        max_tokens=args.sampling_max_tokens,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path or args.model_path)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, torch_dtype=getattr(torch, args.policy_dtype), attn_implementation="sdpa"
    )
    model.config.use_cache = False
    if not args.no_gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    prompt_template = load_prompt_template(args.prompt_path)
    train_prompts, train_answers = load_dataset_with_prompt_template(prompt_template, args.train_dataset_path)

    train_loop(
        model,
        tokenizer,
        vllm_model,
        train_prompts,
        train_answers,
        learning_rate=args.learning_rate,
        grpo_steps=args.grpo_steps,
        train_steps_per_rollout=args.train_steps_per_rollout,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        group_size=args.group_size,
        rollout_subset_size=args.rollout_subset_size,
        logging_steps=args.logging_steps,
        eval_epochs=args.eval_epochs,
        sampling_params=sampling_params,
        cliprange=args.cliprange,
        loss_type=args.loss_type,
        advantage_eps=args.advantage_eps,
        use_std_normalization=not args.no_std_normalization,
        max_grad_norm=args.max_grad_norm,
        max_checkpoints=args.max_checkpoints,
        time_budget_s=args.time_budget_s,
        rollout_batch_size=args.rollout_batch_size,
    )
    print(f"Training finished after {time.time() - START_TIME:.0f} s")
