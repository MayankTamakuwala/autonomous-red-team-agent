"""Run simple baseline agents on our scenarios, so trained agents have numbers to compare with.

Usage:
    python scripts/baseline.py                                   # every config in configs/
    python scripts/baseline.py --episodes 100 --seed 1
    python scripts/baseline.py --configs configs/tiny.yml configs/medium.yml

Agents:
    random        picks any action at random every step, like PenGym's random agent
    hand-coded    PenGym's fixed attack path from its run.py demo (medium-multi-site only):
                  16 steps that scan each host before exploiting it
    shortest      PenGym's shortest path for the same network (7 steps), from the same file

Episodes are measured the same way as trained agents in scripts/evaluate.py: same episode
seeds, PenGym's reward, and the share of redundant and noisy actions. An episode stops at the
goal or after the config's max_episode_steps (a fixed path stops when it runs out of steps).

Writes:
    results/baseline/baseline.csv     one row per scenario and agent
"""

import argparse
import csv
import random
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
# Lets `python scripts/baseline.py` import from src/ (the repo root is not on the path otherwise)
sys.path.insert(0, str(REPO_ROOT))

# pylint: disable=wrong-import-position
from scripts.evaluate import EVAL_SEED_START, play_episode
from scripts.train import load_config
from src.env.env_setup import make_env

# pylint: enable=wrong-import-position

# PenGym's fixed attack paths (external/PenGym/run.py), as (host, action) pairs
FIXED_PATHS = {
    "medium-multi-site": {
        "hand-coded": [
            ((5, 1), "os_scan"),
            ((5, 1), "service_scan"),
            ((5, 1), "e_http"),
            ((5, 1), "subnet_scan"),
            ((2, 1), "os_scan"),
            ((2, 1), "service_scan"),
            ((2, 1), "e_smtp"),
            ((2, 1), "subnet_scan"),
            ((3, 1), "os_scan"),
            ((3, 1), "service_scan"),
            ((3, 1), "e_http"),
            ((3, 4), "os_scan"),
            ((3, 4), "service_scan"),
            ((3, 4), "e_ssh"),
            ((3, 4), "process_scan"),
            ((3, 4), "pe_tomcat"),
        ],
        "shortest": [
            ((5, 1), "e_http"),
            ((5, 1), "subnet_scan"),
            ((2, 1), "e_smtp"),
            ((2, 1), "subnet_scan"),
            ((3, 1), "e_http"),
            ((3, 4), "e_ssh"),
            ((3, 4), "pe_tomcat"),
        ],
    },
}

COLUMNS = [
    "scenario",
    "agent",
    "episodes",
    "reward",
    "reward_std",
    "steps",
    "steps_std",
    "goal_rate",
    "redundant_ratio",
    "noisy_ratio",
]


class RandomAgent:
    """Picks any action at random, ignoring what it has seen."""

    def __init__(self, n_actions, seed):
        self.n_actions = n_actions
        self.rng = random.Random(seed)

    def act(self, _obs, epsilon=0.0):  # pylint: disable=unused-argument
        """A random action number."""
        return self.rng.randrange(self.n_actions)


class FixedPathAgent:
    """Plays the same list of actions every episode, ignoring what it has seen."""

    def __init__(self, env, path):
        actions = env.unwrapped.action_space.actions
        number = {(a.target, a.name): i for i, a in enumerate(actions)}
        self.path = [number[step] for step in path]
        self.next_step = 0

    def act(self, _obs, epsilon=0.0):  # pylint: disable=unused-argument
        """The next action on the path, starting over at the beginning of each episode."""
        action = self.path[self.next_step % len(self.path)]
        self.next_step += 1
        return action


def scenario_name(cfg):
    """The scenario's file name without .yml, e.g. "tiny"."""
    return Path(cfg["scenario"]).stem


def run_agent(env, agent, n_episodes, max_steps):
    """Play n_episodes with the given agent and summarize them as one table row."""
    episodes = []
    for i in range(n_episodes):
        if isinstance(agent, FixedPathAgent):
            agent.next_step = 0
        episodes.append(play_episode(env, agent, EVAL_SEED_START + i, max_steps))
    rewards, steps, goals, redundant, noisy = (np.array(column) for column in zip(*episodes))
    return {
        "episodes": n_episodes,
        "reward": float(rewards.mean()),
        "reward_std": float(rewards.std()),
        "steps": float(steps.mean()),
        "steps_std": float(steps.std()),
        "goal_rate": float(goals.mean()),
        "redundant_ratio": float(redundant.mean()),
        "noisy_ratio": float(noisy.mean()),
    }


def run_baselines(config_path, n_episodes, seed):
    """Every baseline agent on one config's scenario. Returns a list of table rows."""
    cfg = load_config(config_path)
    name = scenario_name(cfg)
    env = make_env(cfg["scenario"], seed=seed)
    agents = {"random": (RandomAgent(env.action_space.n, seed), cfg["max_episode_steps"])}
    for agent_name, path in FIXED_PATHS.get(name, {}).items():
        agents[agent_name] = (FixedPathAgent(env, path), len(path))

    rows = []
    for agent_name, (agent, max_steps) in agents.items():
        row = run_agent(env, agent, n_episodes, max_steps)
        rows.append({"scenario": name, "agent": agent_name, **row})
    return rows


def print_table(rows):
    """One line per scenario and agent."""
    print(f"\n{'scenario':<20}{'agent':<12}{'reward':>20}{'steps':>20}{'goal':>8}{'redundant':>11}")
    for r in rows:
        reward = f"{r['reward']:.0f} \N{PLUS-MINUS SIGN} {r['reward_std']:.0f}"
        steps = f"{r['steps']:.0f} \N{PLUS-MINUS SIGN} {r['steps_std']:.0f}"
        print(
            f"{r['scenario']:<20}{r['agent']:<12}{reward:>20}{steps:>20}"
            f"{r['goal_rate']:>8.0%}{r['redundant_ratio']:>11.0%}"
        )


def main():
    """Parse arguments, run every baseline, print and save the table."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    default_configs = sorted(
        str(p) for p in (REPO_ROOT / "configs").glob("*.yml") if p.stem != "pengym_local"
    )
    parser.add_argument(
        "--configs", nargs="+", default=default_configs, help="Configs whose scenarios to run"
    )
    parser.add_argument("--episodes", type=int, default=30, help="Episodes per scenario and agent")
    parser.add_argument("--seed", type=int, default=0, help="Seed for the random agent and NASim")
    args = parser.parse_args()

    rows = []
    for config_path in args.configs:
        print(f"Running baselines on {Path(config_path).stem} ...")
        rows.extend(run_baselines(config_path, args.episodes, args.seed))
    print_table(rows)

    out = REPO_ROOT / "results" / "baseline" / "baseline.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
