import numpy as np
import torch

from bedwars_ai.model import ActorCriticCNN
from bedwars_ai.ppo import RolloutBuffer, ppo_update


def test_gae_with_episode_boundary_matches_discounted_return():
    # gamma = lambda = 1 reduces GAE to (discounted return - value); with a
    # done flag at the last step there is no bootstrapping past the episode.
    buffer = RolloutBuffer(size=3, obs_shape=(1,), device=torch.device("cpu"))
    for reward, done in zip([1.0, 1.0, 1.0], [0, 0, 1]):
        buffer.add(obs=[0.0], action=0, log_prob=0.0, value=0.0, reward=reward, done=done)

    advantages, returns = buffer.compute_returns_and_advantages(last_value=5.0, gamma=1.0, gae_lambda=1.0)

    np.testing.assert_allclose(advantages, [3.0, 2.0, 1.0])
    np.testing.assert_allclose(returns, [3.0, 2.0, 1.0])


def test_rollout_buffer_fills_up():
    buffer = RolloutBuffer(size=2, obs_shape=(1,), device=torch.device("cpu"))
    assert not buffer.full()
    buffer.add(obs=[0.0], action=0, log_prob=0.0, value=0.0, reward=1.0, done=0)
    assert not buffer.full()
    buffer.add(obs=[0.0], action=0, log_prob=0.0, value=0.0, reward=1.0, done=0)
    assert buffer.full()
    buffer.reset()
    assert not buffer.full()


def test_ppo_update_changes_parameters_and_returns_finite_stats():
    torch.manual_seed(0)
    policy = ActorCriticCNN(in_channels=3, num_actions=4, frame_height=84, frame_width=84)
    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-3)

    n = 32
    obs = torch.randn(n, 3, 84, 84)
    actions = torch.randint(0, 4, (n,))
    with torch.no_grad():
        log_probs, _, values = policy.evaluate_actions(obs, actions)
    advantages = torch.randn(n)
    returns = values + advantages

    before = [p.clone() for p in policy.parameters()]
    stats = ppo_update(
        policy,
        optimizer,
        (obs, actions, log_probs, values, advantages, returns),
        clip_range=0.2,
        value_coef=0.5,
        entropy_coef=0.01,
        max_grad_norm=0.5,
        update_epochs=2,
        minibatch_size=8,
    )
    after = list(policy.parameters())

    assert any(not torch.equal(b, a) for b, a in zip(before, after))
    assert all(np.isfinite(v) for v in stats.values())
