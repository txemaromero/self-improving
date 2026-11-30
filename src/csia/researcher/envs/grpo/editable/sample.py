"""Prompting, data loading and vLLM rollouts for GRPO.

Own implementation (csia) in the layout of the thesis' baseline codebase (App. C.1.2, L6474–6611): rollouts
are sampled with vLLM, the prompt is the r1_zero template in ``prompts/r1_zero.prompt``, the MATH data are
JSONL files with ``problem`` and ``answer`` fields, and the policy is Qwen2.5-Math-1.5B.
"""

import json
import random

from vllm import LLM, SamplingParams


def load_prompt_template(prompt_path="prompts/r1_zero.prompt"):
    with open(prompt_path, encoding="utf-8") as f:
        return f.read()


def get_model_and_sampling_params(
    model_path,
    tokenizer_path=None,
    seed=42,
    gpu_memory_utilization=0.3,
    max_model_len=2048,
    temperature=1.0,
    top_p=1.0,
    max_tokens=1024,
):
    """vLLM engine on the training GPU plus the rollout sampling parameters.

    The engine is created before the policy is moved to the GPU and takes ``gpu_memory_utilization`` of the
    device; it stops generation at ``</answer>`` (the end of the r1_zero format).
    """
    llm = LLM(
        model=model_path,
        tokenizer=tokenizer_path or model_path,
        dtype="bfloat16",
        seed=seed,
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
        enable_prefix_caching=True,
    )
    sampling_params = SamplingParams(
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        stop=["</answer>"],
        include_stop_str_in_output=True,
    )
    return llm, sampling_params


def load_dataset_with_prompt_template(prompt_template, dataset_path):
    with open(dataset_path, encoding="utf-8") as f:
        dataset = [json.loads(line) for line in f if line.strip()]
    print(f"Loaded {len(dataset)} examples from {dataset_path}")
    prompts = [prompt_template.format(question=example["problem"]) for example in dataset]
    answers = [example["answer"] for example in dataset]
    return prompts, answers


def sample_rollout(
    vllm_model,
    reward_fn,
    prompts,
    answers,
    G,
    eval_sampling_params,
    subset_size=None,
    return_rewards=False,
    batch_size=64,
):
    """Sample ``G`` responses for each of ``subset_size`` random prompts (all prompts when None).

    Responses are grouped: the G samples of a prompt are consecutive, as ``compute_group_normalized_rewards``
    expects.
    """
    if subset_size is not None:
        indices = random.sample(range(len(prompts)), subset_size)
        prompts = [prompts[i] for i in indices]
        answers = [answers[i] for i in indices]

    batched_prompts = []
    batched_answers = []
    for prompt, answer in zip(prompts, answers):
        batched_prompts.extend([prompt] * G)
        batched_answers.extend([answer] * G)

    all_outputs = []
    for i in range(0, len(batched_prompts), batch_size):
        batch_prompts = batched_prompts[i : i + batch_size]
        all_outputs.extend(vllm_model.generate(batch_prompts, eval_sampling_params, use_tqdm=False))

    batched_responses = []
    batched_rewards = []
    for output, answer in zip(all_outputs, batched_answers):
        response = output.outputs[0].text
        batched_responses.append(response)
        batched_rewards.append(reward_fn(response, answer)["reward"])
    total = sum(batched_rewards)
    print(
        f"Accuracy of sampled rollouts: {total}/{len(batched_prompts)} = {100 * total / len(batched_prompts):.2f}%"
    )

    if return_rewards:
        return batched_prompts, batched_answers, batched_responses, batched_rewards
    return batched_prompts, batched_answers, batched_responses
