# Autonomous Red-Team Agent for Penetration Testing in Simulated Networks

CS 5100: Foundations of AI, Fall 2026, Northeastern University

Team: Mayank Devangkumar Tamakuwala, Arun Daniel Kennedy, Hakim Badmus

## Overview

Penetration testers look for weaknesses in a network before real attackers find them, but the work
is slow and expensive, and there are not many people who can do it well. In this project we train
reinforcement learning agents to do the exploration part of that job in a simulated network. The
agent only sees what it has discovered so far, and it has to find a short path to the most valuable
hosts without making unnecessary noise.

We mainly wanted to know whether the reward alone can make an agent attack like a careful tester
instead of a brute-force one, so we compare three rewards. The sparse reward only gives the value of
each sensitive host the agent takes over. The default reward is PenGym's own, which is the same value
minus the cost of every action. The shaped reward adds a penalty to the default reward for redundant
actions, which reveal nothing new, and for noisy actions, which are failed exploits or privilege
escalations.

Both kinds of agents we train use Double DQN, written from scratch with PyTorch only for the network
math and no RL libraries. The per-network agents each learn one of six PenGym networks with 3 to 16
hosts, and they reach the goal in 5 to 12 actions where a random agent needs about 90 to 1,100. The
general agent is a single agent for many networks. Its host-wise Q-network gives every host the same
15 features and the same 12 action types, so the same weights work for any number of hosts. It trains
on PenGym scenarios together with networks from NASim's generator. With the shaped reward it reaches
the goal on 92% of networks it never saw in training, while with the default or sparse reward it
barely learns.

Everything runs in [PenGym](https://github.com/cyb3rlab/PenGym)'s simulation mode, which is built on
[NASim](https://github.com/Jjschwartz/NetworkAttackSimulator).

## Environment Setup

PenGym's simulation mode is pure Python, so you don't need Metasploit, nmap, KVM, or CyRIS. Those are
only used by PenGym's real cyber-range mode. We tested the setup with Python 3.12 on macOS.

### 1. Clone the repository with its submodule

PenGym is included as a git submodule in `external/PenGym`, so clone with `--recurse-submodules`.

```bash
git clone --recurse-submodules https://github.com/MayankTamakuwala/autonomous-red-team-agent.git
cd autonomous-red-team-agent
```

If you already cloned without it (`external/PenGym` is empty), run:

```bash
git submodule update --init
```

### 2. Create a virtual environment and install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

`pymetasploit3`, `python-nmap`, and `psutil` are in `requirements.txt` only because PenGym imports them at
startup. They are client libraries; nothing connects to Metasploit or nmap in simulation mode.

### 3. Verify the setup

Run a random agent on PenGym's `medium-multi-site` scenario:

```bash
python scripts/smoke_test.py
```

It should print the action and observation sizes, then one line per episode. A few other options:

```bash
python scripts/smoke_test.py --scenario tiny --episodes 20   # NASim built-in benchmark
python scripts/smoke_test.py --verbose                       # show every action PenGym takes
```

### 4. (Optional) Run PenGym's own deterministic demo

PenGym's `run.py` needs a config file whose `pengym_source` points at your local clone. Create a local copy
(ignored by git, since the path is machine-specific):

```bash
mkdir -p configs
sed "s|^pengym_source:.*|pengym_source: \"${PWD#/}/external/PenGym\"|" \
    external/PenGym/pengym/CONFIG.yml > configs/pengym_local.yml
```

PenGym builds this path by prepending `/`, so this demo assumes macOS or Linux. On Windows, use WSL for this
step (the smoke test above does not need a config file).

Then run it. The `-n -d` flags have to come before the config path. Otherwise PenGym ignores them and
tries to connect to a Metasploit server.

```bash
cd external/PenGym
python run.py -n -d ../../configs/pengym_local.yml
```

A successful run ends with `* NORMAL execution: 16 steps`.

## Code Style and Tests

All Python code is formatted with [black](https://black.readthedocs.io/) and linted with
[pylint](https://pylint.readthedocs.io/). Tests live in `tests/` and run with
[pytest](https://docs.pytest.org/). Settings live in `pyproject.toml`. A GitHub Action runs all three
on every push and pull request, and fails if any check does not pass.

Install the tools once:

```bash
pip install -r requirements-dev.txt
```

Before committing, run:

```bash
black .
pylint $(git ls-files '*.py')
pytest
```

`black .` rewrites files in place to the shared style. `pylint` reports issues you need to fix by hand.
`pytest` runs the tests (a few seconds, on NASim's tiny scenario).

## Demo GUI

`scripts/visualize.py` opens a window with two views, and Tab switches between them.

The attack replay draws the network as a radial map. The attacker sits in the center, each ring is
one more hop from the internet, and a subnet is an arc of hosts on its ring. An episode plays step by
step. Each action travels from the host it was launched from, and hosts change color as the agent
discovers them (cyan), gets a user shell (`$`, amber), and gets root (`#`, red). Gold rings mark
sensitive hosts and dashed magenta rings mark honeypots. The side panel shows the action, its result
and reward, the running total, the number of redundant and failed actions, and the trained agent's
top-scored next actions.

The training charts show total reward and steps per episode from a run's `episodes.csv`, with a
20-episode moving average. They are plotted against training steps, so curves from different runs
line up.

To try it, train a config and then open the GUI for the run it produced. Runs are named
`<config>_<dqn or ddqn>_<reward>_seed<N>`.

```bash
python scripts/train.py --config configs/tiny.yml
python scripts/visualize.py --run tiny_ddqn_default_seed0
```

This reads the run's settings from `results/tiny_ddqn_default_seed0/config.yml`, replays
`checkpoints/tiny_ddqn_default_seed0.pt` (or a random agent if there is no checkpoint), and charts
`results/tiny_ddqn_default_seed0/episodes.csv`. Some other ways to open it:

```bash
python scripts/visualize.py --run tiny_ddqn_default_seed2           # another seed
python scripts/visualize.py                                         # the most recent run
python scripts/visualize.py --run tiny_ddqn_default_seed0 --manual  # you choose the actions
python scripts/visualize.py --scenario external/PenGym/database/scenarios/small-honeypot.yml
python scripts/visualize.py --run tiny_ddqn_default_seed0 --save-charts tiny.png  # charts as image
```

In manual mode (press M, or start with `--manual`) you click a host and pick an action from its menu.
Backspace undoes the last action, and T lets the agent take over from the current state. Pressing M
during a replay takes control from the step on screen.

The other keys are Space to play or pause, the left and right arrows to step, Home and End to jump,
+ and − to change the speed, A to switch between the trained and the random agent, N for a new
episode, G to show the hidden ground truth on hover, and H to list all keys.

### Comparing runs

`scripts/compare_runs.py` puts the training curves of several runs on one chart and saves it as an
image. Runs that differ only by seed are averaged into one line, with a band showing the spread
across seeds. Besides reward and steps per episode, it also plots the share of actions that were
redundant or noisy. This command compares the three rewards on tiny-small and saves
`results/comparison_tiny-small.png`:

```bash
python scripts/compare_runs.py --config tiny-small --groups ddqn_default ddqn_sparse ddqn_shaped
```

## Reproducing Results

### Pretrained agents

You can check our results without training anything. The repository includes the trained
per-network Double DQN agents with 5 seeds each: the default reward on all six configs, and the sparse
and shaped rewards on the five configs of the reward comparison. It also includes the tuned general
agent with 3 seeds, trained on the small pool (`best_small_pool.yml`) and on the wider pool
(`wider_pool.yml`). The weights are in `checkpoints/`, and each run's settings and training log are in
`results/<run>/`. They load on any device (CPU, CUDA, or MPS).

```bash
python scripts/evaluate.py --config configs/tiny.yml                   # scores tiny_ddqn_default_seed0 ... seed4
python scripts/evaluate.py --config configs/tiny.yml --reward shaped    # scores tiny_ddqn_shaped_seed0 ... seed4
python scripts/compare_runs.py --config tiny --groups ddqn_default ddqn_sparse ddqn_shaped  # chart of all three
python scripts/visualize.py --run medium-multi-site_ddqn_default_seed0  # replays one in the GUI

# General agent on networks it never trained on (about 92% for wider_pool, 56% for best_small_pool)
python scripts/evaluate.py --config configs/wider_pool.yml --reward shaped --seeds 0,1,2 --networks held-out --episodes 5
python scripts/evaluate.py --config configs/best_small_pool.yml --reward shaped --seeds 0,1,2 --networks held-out --episodes 5
```

The run name tells you which experiment a file belongs to.

| Experiment | Run names | Weights |
|---|---|---|
| Random agent, PenGym's fixed attack paths | none | not needed, `python scripts/baseline.py` reruns them in seconds |
| Per-network agents, default reward | `<config>_ddqn_default_seed<N>` | included |
| Per-network agents, sparse or shaped reward | `<config>_ddqn_sparse_seed<N>`, `<config>_ddqn_shaped_seed<N>` | included for all configs except medium-multi-site |
| General agent (one agent for many networks) | `<pool config>_ddqn_<reward>_seed<N>`, e.g. `wider_pool_ddqn_shaped_seed0` | included for `wider_pool` and `best_small_pool`, shaped, seeds 0-2 |

If you train a run with the same name, its files are replaced.

### Per-network agents

`scripts/train.py` trains one agent per network. Train one seed or all five, then score them with
exploration turned off.

```bash
python scripts/train.py --config configs/tiny.yml                    # tiny_ddqn_default_seed0
python scripts/train.py --config configs/tiny.yml --seed 1 --reward shaped
python scripts/evaluate.py --config configs/tiny.yml                 # seeds 0-4; saves results/eval/
```

Training takes under a minute for tiny and longer for bigger networks (medium runs for 500,000
steps).

### Reward modes

The comparison of the sparse, default, and shaped rewards on five scenarios, with the commands to
rerun it, is in [doc/reward-modes.md](doc/reward-modes.md).

### General agent

`scripts/train_general.py` trains one agent for many networks. Each config sets the training pool, the
validation networks that pick the saved checkpoint, and the held-out networks. The held-out networks
are never used in training. They are medium-multi-site and the generated networks with seeds 1000 to
1049.

| Config | Training pool | What it shows |
|---|---|---|
| `configs/general_tiny.yml` | tiny only | the host-wise agent can learn one network (about 194) |
| `configs/general_small_pool.yml` | 5 scenarios + 20 generated networks | the starting point before tuning; add `--reward shaped`, `default`, or `sparse` to compare rewards |
| `configs/best_small_pool.yml` | same pool, tuned | shaped penalties of 20, hidden size 256, and `track_tried` give 10 of 10, but its validation networks are also training networks |
| `configs/wider_pool.yml` | 5 scenarios + 100 generated networks | the final agent, with separate validation networks, reaches 92% of held-out networks |

```bash
python scripts/train_general.py --config configs/wider_pool.yml --seed 0             # 1M steps
python scripts/evaluate.py --config configs/wider_pool.yml --reward shaped --seeds 0,1,2 \
    --networks held-out --episodes 1                                                  # unseen networks
python scripts/evaluate.py --config configs/wider_pool.yml --reward shaped --networks validation
```

To train the same setup with another reward, add `--reward sparse` or `--reward default`.

### Baselines

To compare the trained agents with something simple, `scripts/baseline.py` runs a random agent on
every scenario and replays PenGym's fixed attack paths on medium-multi-site.

```bash
python scripts/baseline.py                  # 30 episodes per scenario; saves results/baseline/baseline.csv
python scripts/baseline.py --episodes 100   # more episodes
```

## Code Organization

```
configs/                 training settings, one YAML file per experiment
  tiny.yml ...           per-network agents (scripts/train.py), one per network
  general_*.yml, best_small_pool.yml, wider_pool.yml
                         general agent (scripts/train_general.py): pool, validation, held-out
src/env/                 the environment around PenGym
  env_setup.py           make_env: builds a PenGym network with the wrappers below
  memory_wrapper.py      keeps everything the agent has discovered so far in the episode
  reward_wrapper.py      sparse, default, and shaped rewards; marks redundant and noisy actions
  common_view.py         gives every network the same 15 features and 12 action types per host
  generated.py           NASim generated networks, mapped onto the same names
  pool.py                picks a network for each episode of the general agent
  layout_guard.py        keeps several networks usable in one program
src/agent/               the learning agent, written from scratch
  q_network.py           Q-network for one network (whole observation in, one score per action)
  host_q_network.py      host-wise Q-network for any number of hosts
  dqn_agent.py           DQN / Double DQN agent: acts, learns, saves, and loads either network
  replay_buffer.py       replay buffer for one network
  host_replay_buffer.py  replay buffers for many networks of different sizes, sampled evenly
  schedules.py           epsilon schedule for exploration
  greedy.py              one test episode with no random moves
src/viz/                 pygame GUI: attack replay, training charts, run comparison
scripts/                 command-line entry points
  train.py               trains a per-network agent
  train_general.py       trains the general agent
  evaluate.py            scores trained agents with exploration off
  baseline.py            random agent and PenGym's fixed attack paths
  compare_runs.py        charts several runs together
  visualize.py           opens the GUI
  smoke_test.py          checks the setup with a random agent
tests/                   pytest tests (run in CI with black and pylint)
doc/                     notes on PenGym/NASim, the scenarios, and the reward-mode results
checkpoints/, results/   trained weights, settings, and training logs of the pretrained agents
external/PenGym          PenGym, as a git submodule
```

## References

1. cyb3rlab. PenGym: Pentesting training framework for reinforcement learning agents. https://github.com/cyb3rlab/PenGym
2. Nguyen, H. P. T., Hasegawa, K., Fukushima, K., & Beuran, R. (2025). PenGym: Realistic training environment for reinforcement learning pentesting agents. *Computers & Security*, 148, 104140. https://doi.org/10.1016/j.cose.2024.104140
3. Phuong, H., Nguyen, T., Chen, Z., Hasegawa, K., Fukushima, K., & Beuran, R. PenGym: Pentesting training framework for reinforcement learning agents. https://doi.org/10.5220/0012367300003648
4. Schwartz, J. (2022). Jjschwartz/NetworkAttackSimulator. GitHub. https://github.com/Jjschwartz/NetworkAttackSimulator
