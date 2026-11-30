"""GRPO building blocks: group-normalised rewards and policy-gradient losses.

Own implementation (csia) in the layout of the thesis' baseline codebase: ``compute_group_normalized_rewards``,
``compute_grpo_clip_loss`` and ``grpo_microbatch_train_step`` live in ``grpo_utils.py`` (App. C.1.1–C.1.2,
L6038–6040, L6725), and ``--loss_type`` selects between ``grpo_clip`` and ``reinforce_with_baseline``
(L7048–7062).
GRPO itself is Shao et al. (2024) (thesis §4.2.1, L2981).
"""

import torch

LOSS_TYPES = ("no_baseline", "reinforce_with_baseline", "grpo_clip")


def compute_group_normalized_rewards(
    reward_fn,
    rollout_responses,
    repeated_ground_truths,
    group_size,
    advantage_eps=1e-6,
    normalize_by_std=True,
):
    """Score each response and normalise rewards within its group of ``group_size`` samples.

    Responses must be ordered so that consecutive blocks of ``group_size`` share a prompt (as produced by
    ``sample.sample_rollout``). Returns ``(advantages, raw_rewards, metadata)`` with 1-D tensors of length
    ``len(rollout_responses)``: advantage = (r - group mean), divided by (group std + eps) when
    ``normalize_by_std``.
    """
    if len(rollout_responses) % group_size:
        raise ValueError(f"{len(rollout_responses)} responses are not a multiple of group_size={group_size}")
    raw = torch.tensor(
        [float(reward_fn(r, g)["reward"]) for r, g in zip(rollout_responses, repeated_ground_truths)],
        dtype=torch.float32,
    )
    grouped = raw.view(-1, group_size)
    mean = grouped.mean(dim=1, keepdim=True)
    advantages = grouped - mean
    if normalize_by_std:
        advantages = advantages / (grouped.std(dim=1, keepdim=True) + advantage_eps)
    metadata = {
        "reward_mean": raw.mean().item(),
        "reward_std": raw.std().item() if raw.numel() > 1 else 0.0,
        "reward_max": raw.max().item(),
        "reward_min": raw.min().item(),
        "frac_groups_constant": (grouped.std(dim=1) == 0).float().mean().item(),
    }
    return advantages.reshape(-1), raw, metadata


def compute_naive_policy_gradient_loss(raw_rewards_or_advantages, policy_log_probs):
    """Per-token REINFORCE loss ``-A * log pi`` (A broadcast over the sequence)."""
    return -raw_rewards_or_advantages.reshape(-1, 1).to(policy_log_probs.dtype) * policy_log_probs


def compute_grpo_clip_loss(advantages, policy_log_probs, old_log_probs, cliprange):
    """Per-token clipped surrogate loss ``-min(ratio * A, clip(ratio, 1-eps, 1+eps) * A)``."""
    adv = advantages.reshape(-1, 1).to(policy_log_probs.dtype)
    ratio = torch.exp(policy_log_probs - old_log_probs)
    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - cliprange, 1.0 + cliprange) * adv
    loss = -torch.min(surr1, surr2)
    metadata = {"clipped": (surr2 < surr1).detach(), "ratio": ratio.detach()}
    return loss, metadata


def compute_policy_gradient_loss(
    policy_log_probs,
    loss_type,
    raw_rewards=None,
    advantages=None,
    old_log_probs=None,
    cliprange=None,
):
    if loss_type == "no_baseline":
        return compute_naive_policy_gradient_loss(raw_rewards, policy_log_probs), {}
    if loss_type == "reinforce_with_baseline":
        return compute_naive_policy_gradient_loss(advantages, policy_log_probs), {}
    if loss_type == "grpo_clip":
        return compute_grpo_clip_loss(advantages, policy_log_probs, old_log_probs, cliprange)
    raise ValueError(f"unknown loss_type {loss_type!r}; expected one of {LOSS_TYPES}")


def masked_mean(tensor, mask, dim=None):
    mask = mask.to(tensor.dtype)
    if dim is None:
        return (tensor * mask).sum() / mask.sum().clamp_min(1.0)
    return (tensor * mask).sum(dim=dim) / mask.sum(dim=dim).clamp_min(1.0)


def grpo_microbatch_train_step(
    policy_log_probs,
    response_mask,
    gradient_accumulation_steps,
    loss_type,
    raw_rewards=None,
    advantages=None,
    old_log_probs=None,
    cliprange=None,
):
    """Loss of one microbatch (mean over response tokens of each sequence, then over sequences), scaled for
    gradient accumulation; calls ``backward()`` and returns ``(loss, metadata)``."""
    per_token, metadata = compute_policy_gradient_loss(
        policy_log_probs, loss_type, raw_rewards, advantages, old_log_probs, cliprange
    )
    loss = masked_mean(per_token, response_mask, dim=-1).mean() / gradient_accumulation_steps
    loss.backward()
    if "clipped" in metadata:
        metadata["clip_fraction"] = masked_mean(metadata.pop("clipped").float(), response_mask).item()
        metadata.pop("ratio", None)
    return loss.detach(), metadata
