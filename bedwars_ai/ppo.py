"""Self-contained PPO: rollout storage with GAE, and the clipped surrogate update.

Kept independent of the env/capture/controller modules so it can be unit
tested with synthetic trajectories and reused for both live training and
any future simulated environment.
"""

import numpy as np
import torch
import torch.nn.functional as F


class RolloutBuffer:
    def __init__(self, size: int, obs_shape: tuple[int, ...], device: torch.device):
        self.obs = np.zeros((size, *obs_shape), dtype=np.float32)
        self.actions = np.zeros(size, dtype=np.int64)
        self.log_probs = np.zeros(size, dtype=np.float32)
        self.values = np.zeros(size, dtype=np.float32)
        self.rewards = np.zeros(size, dtype=np.float32)
        self.dones = np.zeros(size, dtype=np.float32)
        self.size = size
        self.device = device
        self.ptr = 0

    def add(self, obs, action, log_prob, value, reward, done) -> None:
        i = self.ptr
        self.obs[i] = obs
        self.actions[i] = action
        self.log_probs[i] = log_prob
        self.values[i] = value
        self.rewards[i] = reward
        self.dones[i] = done
        self.ptr += 1

    def full(self) -> bool:
        return self.ptr >= self.size

    def reset(self) -> None:
        self.ptr = 0

    def compute_returns_and_advantages(self, last_value: float, gamma: float, gae_lambda: float):
        advantages = np.zeros(self.size, dtype=np.float32)
        last_gae = 0.0
        for t in reversed(range(self.size)):
            next_value = last_value if t == self.size - 1 else self.values[t + 1]
            next_non_terminal = 1.0 - self.dones[t]
            delta = self.rewards[t] + gamma * next_value * next_non_terminal - self.values[t]
            last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
            advantages[t] = last_gae
        returns = advantages + self.values
        return advantages, returns

    def get_tensors(self, last_value: float, gamma: float, gae_lambda: float):
        advantages, returns = self.compute_returns_and_advantages(last_value, gamma, gae_lambda)
        return (
            torch.as_tensor(self.obs, device=self.device),
            torch.as_tensor(self.actions, device=self.device),
            torch.as_tensor(self.log_probs, device=self.device),
            torch.as_tensor(self.values, device=self.device),
            torch.as_tensor(advantages, device=self.device),
            torch.as_tensor(returns, device=self.device),
        )


def ppo_update(
    policy,
    optimizer,
    batch,
    *,
    clip_range: float,
    value_coef: float,
    entropy_coef: float,
    max_grad_norm: float,
    update_epochs: int,
    minibatch_size: int,
) -> dict[str, float]:
    obs, actions, old_log_probs, _old_values, advantages, returns = batch
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    n = obs.shape[0]

    stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}
    n_updates = 0
    for _ in range(update_epochs):
        perm = torch.randperm(n)
        for start in range(0, n, minibatch_size):
            idx = perm[start : start + minibatch_size]
            log_probs, entropy, values = policy.evaluate_actions(obs[idx], actions[idx])

            ratio = torch.exp(log_probs - old_log_probs[idx])
            adv = advantages[idx]
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1 - clip_range, 1 + clip_range) * adv
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = F.mse_loss(values, returns[idx])
            entropy_loss = -entropy.mean()
            loss = policy_loss + value_coef * value_loss + entropy_coef * entropy_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm)
            optimizer.step()

            stats["policy_loss"] += policy_loss.item()
            stats["value_loss"] += value_loss.item()
            stats["entropy"] += -entropy_loss.item()
            n_updates += 1

    return {k: v / max(n_updates, 1) for k, v in stats.items()}
