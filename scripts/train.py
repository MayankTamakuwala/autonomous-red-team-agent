"""Train a DQN agent on one scenario.

Usage:
    python scripts/train.py --config configs/tiny.yml                  # tiny_ddqn_default_seed0
    python scripts/train.py --config configs/tiny.yml --seed 1         # tiny_ddqn_default_seed1
    python scripts/train.py --config configs/tiny.yml --reward shaped  # tiny_ddqn_shaped_seed0
    python scripts/train.py --config configs/tiny.yml --name test      # test_ddqn_default_seed0

The run name is <config filename or --name>_<dqn or ddqn>_<reward mode>_seed<N>, so runs of
different algorithms or rewards never overwrite each other.

Writes:
    results/<run_name>/episodes.csv   one row per episode. "reward" is PenGym's reward, so runs
                                      of every reward mode compare on one scale; "train_reward"
                                      is the reward the agent learned from; "redundant" and
                                      "noisy" count those actions (see RewardWrapper)
    results/<run_name>/config.yml     the exact settings used for this run
    checkpoints/<run_name>.pt         the trained Q-network weights
"""

import argparse
import contextlib
import csv
import os
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
# Lets `python scripts/train.py` import from src/ (the repo root is not on the path otherwise)
sys.path.insert(0, str(REPO_ROOT))

# pylint: disable=wrong-import-position
from src.agent.dqn_agent import DQNAgent
from src.agent.replay_buffer import ReplayBuffer
from src.agent.schedules import linear_epsilon
from src.env.env_setup import make_env
from src.env.reward_wrapper import MODES, NOISY_PENALTY, REDUNDANT_PENALTY

# pylint: enable=wrong-import-position

# Used for any setting a config file leaves out
DEFAULTS = {
    "scenario": "tiny",
    "seed": 0,
    "total_steps": 20_000,
    "max_episode_steps": 1000,
    "hidden_size": 64,
    "lr": 1e-3,
    "gamma": 0.99,
    "batch_size": 32,
    "buffer_capacity": 50_000,
    "learning_starts": 1000,
    "train_every": 1,
    "target_update": 1000,
    "eps_start": 1.0,
    "eps_end": 0.05,
    "eps_decay_steps": 10_000,
    "log_every": 20,
    "double_dqn": False,
    "reward": "default",
    "redundant_penalty": REDUNDANT_PENALTY,
    "noisy_penalty": NOISY_PENALTY,
}

# One row per episode in episodes.csv
CSV_COLUMNS = [
    "episode",
    "total_steps",
    "steps",
    "reward",
    "train_reward",
    "redundant",
    "noisy",
    "goal_reached",
    "epsilon",
    "mean_loss",
]


@dataclass
class Episode:
    """Running totals for the episode being played."""

    reward: float = 0.0  # PenGym's reward
    train_reward: float = 0.0  # the reward of the run's mode, which the agent learns from
    steps: int = 0
    redundant: int = 0
    noisy: int = 0
    losses: list = field(default_factory=list)

    def csv_row(self, episode, total_steps, goal_reached, epsilon):
        """This episode's row in episodes.csv, in CSV_COLUMNS order."""
        mean_loss = round(float(np.mean(self.losses)), 4) if self.losses else ""
        return [
            episode,
            total_steps,
            self.steps,
            self.reward,
            self.train_reward,
            self.redundant,
            self.noisy,
            goal_reached,
            round(epsilon, 4),
            mean_loss,
        ]


def load_config(path, seed_override=None, run_name_override=None, reward_override=None):
    """Read a YAML config, fill in missing settings from DEFAULTS, and name the run."""
    with open(path, encoding="utf-8") as f:
        cfg = {**DEFAULTS, **(yaml.safe_load(f) or {})}
    if seed_override is not None:
        cfg["seed"] = seed_override
    if reward_override is not None:
        cfg["reward"] = reward_override
    name = run_name_override or Path(path).stem
    algorithm = "ddqn" if cfg["double_dqn"] else "dqn"
    cfg["run_name"] = f"{name}_{algorithm}_{cfg['reward']}_seed{cfg['seed']}"
    return cfg


def set_seeds(seed):
    """Seed Python (epsilon-greedy), NumPy (NASim), and PyTorch (network weights)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def checkpoint_score(train_rewards, steps):
    """How the checkpoint ranks a block of episodes: higher mean training reward first, then
    fewer mean steps on a tie.

    The tie-break is for sparse: every episode that reaches the goal earns the same reward
    however long it takes, so the mean reward hits its maximum during early, mostly random play.
    Without it, that untrained network would be the one saved.
    """
    return float(np.mean(train_rewards)), -float(np.mean(steps))


# pylint: disable-next=too-many-arguments
def run_episodes(cfg, env, agent, buffer, writer, devnull, checkpoint):
    """Main loop: act, store, learn, and write one CSV row per finished episode.

    Saves the Q-network to `checkpoint` whenever the last log_every episodes score better than
    any earlier block (see checkpoint_score), so the file always holds the best version by the
    reward the agent is learning from.
    """
    best_score = (float("-inf"), float("-inf"))
    episode = 0
    obs, _ = env.reset(seed=cfg["seed"])
    ep = Episode()
    recent_rewards, recent_train_rewards, recent_steps = [], [], []

    for step in range(1, cfg["total_steps"] + 1):
        # 1. Act: explore or exploit depending on how far into training we are
        epsilon = linear_epsilon(step, cfg["eps_start"], cfg["eps_end"], cfg["eps_decay_steps"])
        action = agent.act(obs, epsilon)
        with contextlib.redirect_stdout(devnull):  # PenGym prints a line per action
            next_obs, reward, done, truncated, info = env.step(action)

        # 2. Store: only `done` (goal reached) counts as an ending. Running out of steps is not,
        #    because that state still had future value; the episode was just cut off.
        buffer.add(obs, action, reward, next_obs, done)
        obs = next_obs
        ep.reward += info["original_reward"]
        ep.train_reward += reward
        ep.steps += 1
        ep.redundant += info["redundant"]
        ep.noisy += info["noisy"]

        # 3. Learn: once the buffer has enough experiences, update from a random batch
        if len(buffer) >= cfg["learning_starts"] and step % cfg["train_every"] == 0:
            ep.losses.append(agent.learn(buffer.sample(cfg["batch_size"])))

        # 4. Refresh the target network every target_update steps
        if step % cfg["target_update"] == 0:
            agent.sync_target()

        # 5. Episode over: log it and start a new one
        if done or truncated or ep.steps >= cfg["max_episode_steps"]:
            writer.writerow(ep.csv_row(episode, step, bool(done), epsilon))
            recent_rewards.append(ep.reward)
            recent_train_rewards.append(ep.train_reward)
            recent_steps.append(ep.steps)
            episode += 1

            if episode % cfg["log_every"] == 0:
                score = checkpoint_score(recent_train_rewards, recent_steps)
                print(
                    f"Episode {episode:>5} | step {step:>8} | epsilon {epsilon:.2f} | "
                    f"mean of last {len(recent_rewards)}: PenGym reward "
                    f"{np.mean(recent_rewards):>7.1f}, train reward {score[0]:>7.1f}"
                )
                # 6. Keep the best version of the network seen so far
                if score > best_score:
                    best_score = score
                    agent.save(checkpoint)
                    print(
                        f"  New best (train reward {score[0]:.1f}, {-score[1]:.1f} steps), "
                        "saved checkpoint"
                    )
                recent_rewards, recent_train_rewards, recent_steps = [], [], []

            obs, _ = env.reset(seed=cfg["seed"] + episode)
            ep = Episode()


def train(cfg):
    """Build everything from the config, train, and save results and the best network."""
    set_seeds(cfg["seed"])
    env = make_env(
        cfg["scenario"],
        seed=cfg["seed"],
        reward=cfg["reward"],
        redundant_penalty=cfg["redundant_penalty"],
        noisy_penalty=cfg["noisy_penalty"],
    )
    agent = DQNAgent(
        env.observation_space.shape[0],
        env.action_space.n,
        hidden_size=cfg["hidden_size"],
        lr=cfg["lr"],
        gamma=cfg["gamma"],
        double=cfg["double_dqn"],
    )
    buffer = ReplayBuffer(cfg["buffer_capacity"])

    run_dir = REPO_ROOT / "results" / cfg["run_name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)

    checkpoint = REPO_ROOT / "checkpoints" / f"{cfg['run_name']}.pt"
    checkpoint.parent.mkdir(exist_ok=True)

    print(
        f"Training {cfg['run_name']} on {cfg['scenario']} for {cfg['total_steps']} steps "
        f"with the {cfg['reward']} reward"
    )
    with (
        open(run_dir / "episodes.csv", "w", newline="", encoding="utf-8") as csv_file,
        open(os.devnull, "w", encoding="utf-8") as devnull,
    ):
        writer = csv.writer(csv_file)
        writer.writerow(CSV_COLUMNS)
        run_episodes(cfg, env, agent, buffer, writer, devnull, checkpoint)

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
        help="Run name (default: the config's filename). Algorithm, reward, and seed are added.",
    )
    parser.add_argument(
        "--reward", choices=MODES, default=None, help="Override the config's reward mode"
    )
    parser.add_argument(
        "--redundant-penalty",
        type=float,
        default=None,
        help="Override the config's redundant_penalty (shaped only). Not in the run name: "
        "use --name to keep variants apart",
    )
    parser.add_argument(
        "--noisy-penalty",
        type=float,
        default=None,
        help="Override the config's noisy_penalty (shaped only). Not in the run name either",
    )
    args = parser.parse_args()
    cfg = load_config(args.config, args.seed, args.name, args.reward)
    if args.redundant_penalty is not None:
        cfg["redundant_penalty"] = args.redundant_penalty
    if args.noisy_penalty is not None:
        cfg["noisy_penalty"] = args.noisy_penalty
    train(cfg)


if __name__ == "__main__":
    main()
