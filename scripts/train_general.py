# pylint: disable=duplicate-code
"""Train the general (host-wise) DQN agent.

Usage:
    python scripts/train_general.py --config configs/general_tiny.yml
    python scripts/train_general.py --config configs/general_tiny.yml --seed 1

Run name: <config filename or --name>_<dqn or ddqn>_seed<N>, e.g. general_tiny_ddqn_seed0.

Unlike scripts/train.py, the agent sees the network through CommonView and uses HostQNetwork,
so the same agent can play networks of any size.

The checkpoint is picked by a test episode with epsilon = 0 (no random moves), played on a
separate copy of the network every eval_every episodes. Training episodes include random moves,
which can hide an agent that loops.

Writes:
    results/<run_name>/episodes.csv   one row per training episode
    results/<run_name>/tests.csv      one row per test episode
    results/<run_name>/config.yml     the exact settings used for this run
    checkpoints/<run_name>.pt         the Q-network with the best test episode
"""

import argparse
import contextlib
import csv
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
# Lets `python scripts/train_general.py` import from src/ (the repo root is not on the path)
sys.path.insert(0, str(REPO_ROOT))

# pylint: disable=wrong-import-position
from src.agent.dqn_agent import DQNAgent
from src.agent.greedy import greedy_episode
from src.agent.host_replay_buffer import HostReplayBuffer
from src.agent.schedules import linear_epsilon
from src.env.common_view import CommonView
from src.env.env_setup import make_env

# pylint: enable=wrong-import-position

# Used for any setting a config file leaves out. gamma and lr are the values that solved tiny
# on 10 of 10 seeds with this agent (see issue #25).
DEFAULTS = {
    "scenario": "external/PenGym/database/scenarios/tiny.yml",
    "seed": 0,
    "total_steps": 20_000,
    "max_episode_steps": 1000,
    "hidden_size": 64,
    "lr": 0.00025,
    "gamma": 0.9,
    "double_dqn": True,
    "batch_size": 32,
    "buffer_capacity": 50_000,
    "learning_starts": 1000,
    "train_every": 1,
    "target_update": 500,
    "eps_start": 1.0,
    "eps_end": 0.05,
    "eps_decay_steps": 10_000,
    "log_every": 20,
    "eval_every": 20,
    "device": "cpu",
}

EPISODE_COLUMNS = [
    "episode",
    "total_steps",
    "steps",
    "reward",
    "goal_reached",
    "epsilon",
    "mean_loss",
    "network",
]
TEST_COLUMNS = ["episode", "total_steps", "steps", "reward", "goal_reached"]


def load_config(path, seed_override=None, run_name_override=None):
    """Read a YAML config, fill in missing settings from DEFAULTS, and name the run."""
    with open(path, encoding="utf-8") as f:
        cfg = {**DEFAULTS, **(yaml.safe_load(f) or {})}
    if seed_override is not None:
        cfg["seed"] = seed_override
    name = run_name_override or Path(path).stem
    algorithm = "ddqn" if cfg["double_dqn"] else "dqn"
    cfg["run_name"] = f"{name}_{algorithm}_seed{cfg['seed']}"
    return cfg


def set_seeds(seed):
    """Seed Python (epsilon-greedy), NumPy (NASim), and PyTorch (network weights)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_env(scenario, seed):
    """A scenario file seen through CommonView, so the host-wise agent can play it."""
    return CommonView(make_env(scenario, seed=seed))


# pylint: disable-next=too-many-arguments
def run_episodes(cfg, env, test_env, agent, buffer, out):
    """Main loop: act, store, learn, log each episode, and test every eval_every episodes.

    out: dict with "episodes" and "tests" (csv writers), "devnull" (a file that discards
    PenGym's prints), and "checkpoint" (where the best network is saved).
    """
    network = Path(cfg["scenario"]).stem
    best_test = float("-inf")
    episode = 0
    obs, _ = env.reset(seed=cfg["seed"])
    ep_reward, ep_steps, ep_losses = 0.0, 0, []
    recent_rewards = []

    for step in range(1, cfg["total_steps"] + 1):
        # 1. Act, using only the actions this network has
        epsilon = linear_epsilon(step, cfg["eps_start"], cfg["eps_end"], cfg["eps_decay_steps"])
        action = agent.act(obs, epsilon, env.action_mask)
        with contextlib.redirect_stdout(out["devnull"]):
            next_obs, reward, done, truncated, _ = env.step(action)

        # 2. Store, with the network's action mask so learn() can leave out missing actions.
        #    Only `done` (goal reached) counts as an ending, not running out of steps.
        buffer.add(obs, action, reward, next_obs, done, env.action_mask)
        obs = next_obs
        ep_reward += reward
        ep_steps += 1

        # 3. Learn from a random batch once the buffer has enough experiences
        if len(buffer) >= cfg["learning_starts"] and step % cfg["train_every"] == 0:
            ep_losses.append(agent.learn(buffer.sample(cfg["batch_size"])))

        # 4. Refresh the target network
        if step % cfg["target_update"] == 0:
            agent.sync_target()

        if not (done or truncated or ep_steps >= cfg["max_episode_steps"]):
            continue

        # 5. Episode over: log it
        mean_loss = round(float(np.mean(ep_losses)), 4) if ep_losses else ""
        out["episodes"].writerow(
            [episode, step, ep_steps, ep_reward, bool(done), round(epsilon, 4), mean_loss, network]
        )
        recent_rewards.append(ep_reward)
        episode += 1

        if episode % cfg["log_every"] == 0:
            print(
                f"Episode {episode:>5} | step {step:>8} | epsilon {epsilon:.2f} | "
                f"mean reward (last {len(recent_rewards)}) {np.mean(recent_rewards):>8.1f}"
            )
            recent_rewards = []

        # 6. Test with no random moves, and keep the network with the best test episode
        if episode % cfg["eval_every"] == 0:
            test_reward, test_steps, test_goal = greedy_episode(
                agent, test_env, cfg["max_episode_steps"], seed=cfg["seed"]
            )
            out["tests"].writerow([episode, step, test_steps, test_reward, test_goal])
            if test_reward > best_test:
                best_test = test_reward
                agent.save(out["checkpoint"])
                print(f"  New best test: {test_reward:.1f} in {test_steps} steps, saved")

        obs, _ = env.reset(seed=cfg["seed"] + episode)
        ep_reward, ep_steps, ep_losses = 0.0, 0, []


def train(cfg):
    """Build everything from the config, train, and save results and the best network."""
    set_seeds(cfg["seed"])
    env = build_env(cfg["scenario"], cfg["seed"])
    test_env = build_env(cfg["scenario"], cfg["seed"])
    agent = DQNAgent(
        hidden_size=cfg["hidden_size"],
        lr=cfg["lr"],
        gamma=cfg["gamma"],
        double=cfg["double_dqn"],
        host_wise=True,
        device=cfg["device"],
    )
    buffer = HostReplayBuffer(cfg["buffer_capacity"])

    run_dir = REPO_ROOT / "results" / cfg["run_name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)

    checkpoint = REPO_ROOT / "checkpoints" / f"{cfg['run_name']}.pt"
    checkpoint.parent.mkdir(exist_ok=True)

    print(f"Training {cfg['run_name']} on {cfg['scenario']} for {cfg['total_steps']} steps")
    with (
        open(run_dir / "episodes.csv", "w", newline="", encoding="utf-8") as episodes_file,
        open(run_dir / "tests.csv", "w", newline="", encoding="utf-8") as tests_file,
        open(os.devnull, "w", encoding="utf-8") as devnull,
    ):
        out = {
            "episodes": csv.writer(episodes_file),
            "tests": csv.writer(tests_file),
            "devnull": devnull,
            "checkpoint": checkpoint,
        }
        out["episodes"].writerow(EPISODE_COLUMNS)
        out["tests"].writerow(TEST_COLUMNS)
        run_episodes(cfg, env, test_env, agent, buffer, out)

    print(f"Saved results to {run_dir} and best Q-network to {checkpoint}")


def main():
    """Parse arguments and train."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", required=True, help="Path to a YAML config in configs/")
    parser.add_argument("--seed", type=int, default=None, help="Override the config's seed")
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Run name (default: the config's filename). The algorithm and seed are added.",
    )
    args = parser.parse_args()
    train(load_config(args.config, args.seed, args.name))


if __name__ == "__main__":
    main()
