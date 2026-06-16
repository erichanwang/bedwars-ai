# bedwars-ai

A trainable deep-RL pipeline for playing Minecraft Bedwars from raw screen
pixels. The agent is a CNN actor-critic, trained with:

1. **Behavioral cloning (supervised)** on recorded human demonstrations, to
   get a sane starting policy.
2. **PPO (reinforcement learning)** against a live match, with reward made
   of an automatic survival signal, automatic death-screen detection, and
   human-in-the-loop reward shaping (since Bedwars has no API for
   score/health).

## Install

```bash
pip install -r requirements.txt
```

`pynput` (keyboard/mouse control) and `mss` (screen capture) need a real
display, so they only work on your desktop, not in headless CI/sandboxes.

## Action space

`bedwars_ai/actions.py` defines 10 discrete actions: `NO_OP`, `FORWARD`,
`BACKWARD`, `LEFT`, `RIGHT`, `JUMP`, `ATTACK`, `PLACE_BLOCK`, `TURN_LEFT`,
`TURN_RIGHT`.

## Workflow

### 1. Record demonstrations

Play Bedwars normally while this records your screen + the action it infers
from your keyboard/mouse state each tick:

```bash
python scripts/record_demo.py --seconds 300 --out data/demos/ep001.npz
```

Repeat for several episodes/matches — more demos -> a better BC init.

### 2. Pretrain via behavioral cloning

```bash
python scripts/train_bc.py --demo-dir data/demos --out checkpoints/bc.pt
```

Trains the CNN to imitate your recorded actions (cross-entropy on the actor
head), and reports held-out validation accuracy per epoch.

### 3. Train with PPO against a live match

```bash
python scripts/train_rl.py --init checkpoints/bc.pt --updates 200
```

This opens a screen capture + keyboard/mouse control loop against whatever
Bedwars match is currently running, and runs real PPO updates (rollout
collection -> GAE -> clipped surrogate loss) on the live experience. Start a
match before running it.

Reward is composed of:
- a small constant per-step survival bonus,
- an automatic penalty + episode-end when a saved death-screen template
  matches the live frame (capture one yourself and pass
  `--death-template path/to/death.png`),
- live human shaping: press `+` / `-` while watching the agent play to add
  +1 / -1 reward at that moment.

Training metrics (episode reward, policy loss, value loss, entropy) are
logged to TensorBoard under `runs/`. Checkpoints are saved periodically to
`checkpoints/`.

### 4. Run the trained agent

```bash
python scripts/play.py --checkpoint checkpoints/ppo_update200.pt
```

Inference-only loop: captures the screen, runs the policy, executes the
chosen action, repeats at the configured FPS.

## Package layout

- `bedwars_ai/actions.py` — discrete action enum.
- `bedwars_ai/config.py` — capture/env/PPO/BC hyperparameters.
- `bedwars_ai/preprocessing.py` — frame resize/normalize + frame stacking.
- `bedwars_ai/model.py` — `ActorCriticCNN` (shared conv backbone, actor +
  critic heads).
- `bedwars_ai/capture.py` — `mss`-based screen grabber.
- `bedwars_ai/controller.py` — `pynput`-based keyboard/mouse executor.
- `bedwars_ai/reward.py` — pluggable reward components (survival, death
  detection, human-in-the-loop shaping) combined via `CompositeReward`.
- `bedwars_ai/env.py` — `gymnasium.Env` tying capture + control + reward
  together.
- `bedwars_ai/ppo.py` — rollout buffer with GAE, and the PPO clipped update.
- `bedwars_ai/dataset.py` — `Dataset` over recorded demos for BC.
- `scripts/` — CLI entry points for each step of the workflow above.

`capture.py` and `controller.py` are the only modules that touch real
hardware (`mss`/`pynput`); `env.py` and `ppo.py` depend only on small
structural interfaces (`bedwars_ai/interfaces.py`), so the whole training
loop is unit-testable with fakes — see `tests/`.

## Tests

```bash
pytest tests/
```

Covers preprocessing, the actor-critic model, the PPO math (including a
hand-checked GAE/episode-boundary case), the reward components, the demo
dataset, and the env's reset/step/truncation logic against fake capture and
control backends.
