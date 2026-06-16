import torch

from bedwars_ai.actions import NUM_ACTIONS
from bedwars_ai.model import ActorCriticCNN


def make_policy():
    return ActorCriticCNN(in_channels=12, num_actions=NUM_ACTIONS, frame_height=84, frame_width=84)


def test_forward_shapes():
    policy = make_policy()
    x = torch.zeros(3, 12, 84, 84)
    logits, value = policy(x)
    assert logits.shape == (3, NUM_ACTIONS)
    assert value.shape == (3,)


def test_act_returns_valid_action():
    policy = make_policy()
    x = torch.zeros(1, 12, 84, 84)
    action, log_prob, value = policy.act(x)
    assert 0 <= action.item() < NUM_ACTIONS
    assert log_prob.shape == (1,)
    assert value.shape == (1,)


def test_act_deterministic_matches_argmax():
    policy = make_policy()
    x = torch.randn(1, 12, 84, 84)
    logits, _ = policy(x)
    expected = torch.argmax(logits, dim=-1)
    action, _, _ = policy.act(x, deterministic=True)
    assert torch.equal(action, expected)


def test_evaluate_actions_shapes():
    policy = make_policy()
    x = torch.randn(5, 12, 84, 84)
    actions = torch.randint(0, NUM_ACTIONS, (5,))
    log_prob, entropy, value = policy.evaluate_actions(x, actions)
    assert log_prob.shape == (5,)
    assert entropy.shape == (5,)
    assert value.shape == (5,)
