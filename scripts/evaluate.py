"""Measure trained agents with exploration turned off, for every seed of one config.

Usage:
    python scripts/evaluate.py --config configs/tiny.yml                  # tiny_ddqn_default_*
    python scripts/evaluate.py --config configs/tiny.yml --reward shaped  # tiny_ddqn_shaped_*
    python scripts/evaluate.py --config configs/small-linear.yml --seeds 0,1,2 --episodes 20
    python scripts/evaluate.py --config configs/tiny.yml --name test      # test_ddqn_default_*

Runs are found by the name scripts/train.py gave them: <config filename or --name>_<dqn or
ddqn>_<reward mode>_seed<N>, where dqn or ddqn comes from the config's double_dqn setting and
the reward mode from --reward or the config's reward setting.

Every run is scored with PenGym's reward, whatever reward it was trained on, so runs of
different reward modes compare on one scale.

Reads, for each seed N:
    checkpoints/<run>.pt          the trained Q-network
    results/<run>/config.yml      the settings it was trained with
    results/<run>/episodes.csv    its training log, for how fast it learned and how many of its
                                  training actions were redundant or noisy

Writes:
    results/eval/<name>_<dqn or ddqn>_<reward mode>.csv    one row per seed
"""

import argparse
import contextlib
import csv
import io
import sys
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
# Lets `python scripts/evaluate.py` import from src/ (the repo root is not on the path otherwise)
sys.path.insert(0, str(REPO_ROOT))

# pylint: disable=wrong-import-position
from scripts.train import load_config
from src.agent.dqn_agent import DQNAgent
from src.env.env_setup import make_env
from src.env.reward_wrapper import MODES

# pylint: enable=wrong-import-position

# Training episodes use reset seeds seed, seed+1, ... (tens of thousands at most),
# so evaluation episodes start far above that and never repeat a training episode.
EVAL_SEED_START = 1_000_000


def play_episode(env, agent, episode_seed, max_steps):
    """Play one episode, always taking the agent's best action (epsilon=0).

    Returns:
        (total reward, steps, goal reached, redundant-action ratio, noisy-action ratio).
        Redundant and noisy are as RewardWrapper marks them in `info`: an action is redundant
        when the agent's knowledge of the hosts did not change, and noisy when it is a failed
        exploit or a failed privilege escalation on a host the agent has a shell on.
    """
    obs, _ = env.reset(seed=episode_seed)
    total_reward, steps, redundant, noisy = 0.0, 0, 0, 0
    done = truncated = False
    with contextlib.redirect_stdout(io.StringIO()):  # PenGym prints a line per action
        while not (done or truncated) and steps < max_steps:
            obs, reward, done, truncated, info = env.step(agent.act(obs, epsilon=0.0))
            total_reward += reward
            steps += 1
            redundant += info["redundant"]
            noisy += info["noisy"]
    return total_reward, steps, bool(done), redundant / steps, noisy / steps


def learned_at_step(episodes_csv, threshold, window=20):
    """Training step at which the mean reward of the last `window` episodes first reached
    `threshold`, or None if it never did."""
    with open(episodes_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rewards = [float(row["reward"]) for row in rows]
    for end in range(window, len(rows) + 1):
        if np.mean(rewards[end - window : end]) >= threshold:
            return int(rows[end - 1]["total_steps"])
    return None


def training_noise(episodes_csv):
    """Share of all training actions that were redundant, and that were noisy.

    Reads the per-episode counts scripts/train.py writes. Every run of a config trains for the
    same number of steps, so these compare directly across reward modes. Returns (None, None)
    for runs trained before those columns existed.
    """
    with open(episodes_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows or "noisy" not in rows[0]:
        return None, None
    steps = sum(int(row["steps"]) for row in rows)
    redundant = sum(int(row["redundant"]) for row in rows)
    noisy = sum(int(row["noisy"]) for row in rows)
    return redundant / steps, noisy / steps


def evaluate_run(run_name, n_episodes, threshold):
    """Load one trained run, play n_episodes with it, and return its average metrics."""
    run_dir = REPO_ROOT / "results" / run_name
    with open(run_dir / "config.yml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    env = make_env(cfg["scenario"], seed=EVAL_SEED_START)  # PenGym's reward, for every mode
    agent = DQNAgent(env.observation_space.shape[0], env.action_space.n, cfg["hidden_size"])
    agent.load(REPO_ROOT / "checkpoints" / f"{run_name}.pt")

    episodes = [
        play_episode(env, agent, EVAL_SEED_START + i, cfg["max_episode_steps"])
        for i in range(n_episodes)
    ]
    rewards, steps, goals, redundant, noisy = zip(*episodes)
    train_redundant, train_noisy = training_noise(run_dir / "episodes.csv")
    return {
        "run": run_name,
        "seed": cfg["seed"],
        "double_dqn": cfg.get("double_dqn", False),  # runs from before #21 were plain DQN
        "reward_mode": cfg.get("reward", "default"),  # runs from before #18 used PenGym's
        "episodes": n_episodes,
        "reward": float(np.mean(rewards)),
        "steps": float(np.mean(steps)),
        "goal_rate": float(np.mean(goals)),
        "redundant_ratio": float(np.mean(redundant)),
        "noisy_ratio": float(np.mean(noisy)),
        "learned_at_step": learned_at_step(run_dir / "episodes.csv", threshold),
        "train_redundant_ratio": train_redundant,
        "train_noisy_ratio": train_noisy,
    }


def mean_std(values, fmt, missing_word="never"):
    """Mean and standard deviation of the values, formatted with fmt.

    None values (seeds that never learned, or runs that didn't log a metric) are left out and
    counted instead, as `missing_word`.
    """
    found = [v for v in values if v is not None]
    if not found:
        return missing_word
    text = f"{fmt.format(np.mean(found))} \N{PLUS-MINUS SIGN} {fmt.format(np.std(found))}"
    missing = len(values) - len(found)
    return f"{text} ({missing} {missing_word})" if missing else text


def print_table(rows):
    """Print one line per seed, then the mean and standard deviation across seeds.

    The last two columns are about training, not the greedy episodes: the share of all actions
    taken while learning (exploration included) that were redundant or noisy.
    """
    print(
        f"{'run':<36}{'reward':>9}{'steps':>8}{'goal':>7}{'redundant':>11}{'noisy':>8}"
        f"{'learned at':>13}{'train red.':>12}{'train noisy':>13}"
    )
    for row in rows:
        learned = row["learned_at_step"]
        learned = "never" if learned is None else f"{learned:,}"
        train_red, train_noisy = (
            "n/a" if row[key] is None else f"{row[key]:.1%}"
            for key in ("train_redundant_ratio", "train_noisy_ratio")
        )
        print(
            f"{row['run']:<36}{row['reward']:>9.1f}{row['steps']:>8.1f}{row['goal_rate']:>7.0%}"
            f"{row['redundant_ratio']:>11.0%}{row['noisy_ratio']:>8.0%}{learned:>13}"
            f"{train_red:>12}{train_noisy:>13}"
        )

    print(f"\nAcross {len(rows)} seeds (mean \N{PLUS-MINUS SIGN} std):")
    print(f"  reward           {mean_std([r['reward'] for r in rows], '{:.1f}')}")
    print(f"  steps            {mean_std([r['steps'] for r in rows], '{:.1f}')}")
    print(f"  goal rate        {mean_std([r['goal_rate'] for r in rows], '{:.0%}')}")
    print(f"  redundant ratio  {mean_std([r['redundant_ratio'] for r in rows], '{:.0%}')}")
    print(f"  noisy ratio      {mean_std([r['noisy_ratio'] for r in rows], '{:.0%}')}")
    print(f"  learned at step  {mean_std([r['learned_at_step'] for r in rows], '{:,.0f}')}")
    for label, key in [
        ("train redundant", "train_redundant_ratio"),
        ("train noisy", "train_noisy_ratio"),
    ]:
        print(f"  {label:<16} {mean_std([r[key] for r in rows], '{:.1%}', 'n/a')}")


def main():
    """Parse arguments, evaluate every seed, print the table, and save it."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", required=True, help="The config the runs were trained with")
    parser.add_argument(
        "--name", default=None, help="Run name used in training (default: the config's filename)"
    )
    parser.add_argument(
        "--reward",
        choices=MODES,
        default=None,
        help="Reward mode used in training (default: the config's)",
    )
    parser.add_argument("--seeds", default="0,1,2,3,4", help="Training seeds, comma-separated")
    parser.add_argument("--episodes", type=int, default=10, help="Evaluation episodes per seed")
    parser.add_argument(
        "--threshold",
        type=float,
        default=170,
        help="20-episode mean training reward that counts as learned (for 'learned at step')",
    )
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    # The same names scripts/train.py gave the runs
    runs = [load_config(args.config, seed, args.name, args.reward)["run_name"] for seed in seeds]
    missing = [
        run
        for run in runs
        if not (REPO_ROOT / "checkpoints" / f"{run}.pt").is_file()
        or not (REPO_ROOT / "results" / run / "config.yml").is_file()
    ]
    if missing:
        flags = (f" --name {args.name}" if args.name else "") + (
            f" --reward {args.reward}" if args.reward else ""
        )
        sys.exit(
            f"Not trained yet: {', '.join(missing)}. Train each one first:\n"
            f"    python scripts/train.py --config {args.config} --seed <N>{flags}"
        )

    rows = [evaluate_run(run, args.episodes, args.threshold) for run in runs]
    print_table(rows)

    group = runs[0].rsplit("_seed", 1)[0]  # e.g. small-linear_ddqn_shaped
    out = REPO_ROOT / "results" / "eval" / f"{group}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
