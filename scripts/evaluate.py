"""Measure trained agents with exploration turned off, for every seed of one config.

Usage:
    python scripts/evaluate.py --config configs/tiny.yml                  # tiny_ddqn_default_*
    python scripts/evaluate.py --config configs/tiny.yml --reward shaped  # tiny_ddqn_shaped_*
    python scripts/evaluate.py --config configs/small-linear.yml --seeds 0,1,2 --episodes 20
    python scripts/evaluate.py --config configs/tiny.yml --name test      # test_ddqn_default_*

    # Host-wise runs from scripts/train_general.py (found by the `pool` in the config):
    python scripts/evaluate.py --config configs/general_small_pool.yml --reward shaped --seeds 0,1,2
    python scripts/evaluate.py --config configs/general_small_pool.yml --reward shaped \
        --networks held-out --episodes 1
    python scripts/evaluate.py --config configs/general_small_pool.yml --networks tiny,gen_h7_s1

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

Host-wise runs (trained by scripts/train_general.py: their config has a `pool`, or their saved
config.yml has train_general's settings) are played on several networks instead of one, through
CommonView, with track_tried if they were trained with it. --networks picks them:
    validation   (default) the networks that picked the run's checkpoint in training: the pool's
                 scenarios, which it also trained on, plus its validation generated networks
                 (training networks too, unless the config sets validation_seeds)
    held-out     the run's held_out scenarios and generated seeds, never used in training
    a,b,...      network names: scenario names (tiny) or generated names (gen_h8_s3)
Each episode uses PenGym's reward and stops at the network's step limit or the run's
test_max_steps. A greedy agent whose best actions are almost tied can choose differently
with a different number of CPU threads (the sums are done in a different order), so --threads
(default 1) is fixed to make results repeatable. Writes, instead:
    results/eval/<name>_<dqn or ddqn>_<reward mode>_<networks>.csv    one row per seed and network
"""

import argparse
import contextlib
import csv
import io
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
# Lets `python scripts/evaluate.py` import from src/ (the repo root is not on the path otherwise)
sys.path.insert(0, str(REPO_ROOT))

# pylint: disable=wrong-import-position
from scripts import train_general
from scripts.train import load_config
from src.agent.dqn_agent import DQNAgent
from src.agent.greedy import greedy_episode
from src.env.common_view import n_features
from src.env.env_setup import SCENARIO_DIR, make_env
from src.env.pool import GENERATED_NAME, build_network, generated_names, step_limit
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


def is_host_wise(config_path, saved_config=None):
    """True if the runs come from scripts/train_general.py.

    That is when the config has a `pool`, or when saved_config (a run's results/<run>/config.yml)
    has train_general's own settings: a host-wise run on one scenario, like
    configs/general_tiny.yml, has no pool.
    """
    with open(config_path, encoding="utf-8") as f:
        if "pool" in (yaml.safe_load(f) or {}):
            return True
    if saved_config is None or not Path(saved_config).is_file():
        return False
    with open(saved_config, encoding="utf-8") as f:
        return "validation_generated" in (yaml.safe_load(f) or {})


def check_networks(names, which):
    """Exit with a clear message if there are no networks to play or a name is not a network."""
    if not names:
        sys.exit(f"No networks to play for --networks {which!r}: the run's config has none.")
    unknown = [
        name
        for name in names
        if not GENERATED_NAME.fullmatch(name) and not (SCENARIO_DIR / f"{name}.yml").is_file()
    ]
    if unknown:
        sys.exit(
            f"Not a network: {', '.join(unknown)}. Use --networks validation, held-out, or "
            "network names: scenario names (e.g. tiny) or generated names (e.g. gen_h8_s3)."
        )


def held_out_networks(cfg):
    """Names of the networks a host-wise run's config holds out: its held_out scenarios, then
    one generated network per held-out seed (host counts from the pool's `generated.hosts`)."""
    held_out = cfg.get("held_out") or {}
    names = list(held_out.get("scenarios", []))
    seeds = held_out.get("generated_seeds")
    if seeds:
        hosts = ((cfg.get("pool") or {}).get("generated") or {}).get("hosts", (3, 12))
        names += generated_names(hosts, seeds)
    return names


def networks_for(cfg, which):
    """The networks to play: "validation", "held-out", or a comma-separated list of names."""
    if which == "validation":
        return train_general.networks_from_config({**train_general.DEFAULTS, **cfg})[2]
    if which == "held-out":
        return held_out_networks(cfg)
    return [name.strip() for name in which.split(",") if name.strip()]


def load_host_wise_agent(cfg, checkpoint):
    """A host-wise DQNAgent with a run's saved weights, sized for its track_tried setting."""
    agent = DQNAgent(
        hidden_size=cfg["hidden_size"],
        double=cfg.get("double_dqn", True),
        host_wise=True,
        n_features=n_features(cfg.get("track_tried", False)),
        device="cpu",
    )
    agent.load(checkpoint)
    return agent


def evaluate_host_wise_run(run_name, networks, n_episodes):
    """Play n_episodes greedy episodes of a host-wise run on each network.

    Returns one dict per network: the run, seed, network, mean reward, mean steps, goal rate.
    """
    with open(REPO_ROOT / "results" / run_name / "config.yml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    agent = load_host_wise_agent(cfg, REPO_ROOT / "checkpoints" / f"{run_name}.pt")
    rows = []
    for name in networks:
        # PenGym's reward: greedy_episode adds up info["original_reward"] anyway
        env = build_network(name, track_tried=cfg.get("track_tried", False))
        limit = min(step_limit(env, cfg["max_episode_steps"]), cfg["test_max_steps"])
        episodes = [
            greedy_episode(agent, env, limit, seed=EVAL_SEED_START + i) for i in range(n_episodes)
        ]
        rewards, steps, goals = zip(*episodes)
        rows.append(
            {
                "run": run_name,
                "seed": cfg["seed"],
                "network": name,
                "episodes": n_episodes,
                "reward": float(np.mean(rewards)),
                "steps": float(np.mean(steps)),
                "goal_rate": float(np.mean(goals)),
            }
        )
    return rows


def print_host_wise_table(rows):
    """Print the goal rate per network and seed, then each seed's share of networks solved."""
    runs = list(dict.fromkeys(row["run"] for row in rows))
    seeds = {row["run"]: row["seed"] for row in rows}
    networks = list(dict.fromkeys(row["network"] for row in rows))
    rate = {(row["run"], row["network"]): row["goal_rate"] for row in rows}
    print(f"{'network':<22}" + "".join(f"{'seed ' + str(seeds[run]):>9}" for run in runs))
    for name in networks:
        print(f"{name:<22}" + "".join(f"{rate[(run, name)]:>9.0%}" for run in runs))
    shares = [np.mean([rate[(run, name)] for name in networks]) for run in runs]
    print(f"{'all networks':<22}" + "".join(f"{share:>9.0%}" for share in shares))
    print(
        f"\nGoal rate over {len(networks)} networks, across {len(runs)} seeds: "
        f"{mean_std(shares, '{:.0%}')}"
    )


def save_rows(rows, out):
    """Write rows (dicts with the same keys) to a csv file."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved to {out}")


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
    parser.add_argument(
        "--networks",
        default="validation",
        help="Host-wise runs only: validation (the networks that picked the checkpoint), "
        "held-out (never trained on), or comma-separated network names",
    )
    parser.add_argument(
        "--threads", type=int, default=1, help="CPU threads for PyTorch (fixed for repeatability)"
    )
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    seeds = [int(s) for s in args.seeds.split(",")]
    first_run = train_general.load_config(args.config, seeds[0], args.name, args.reward)["run_name"]
    host_wise = is_host_wise(args.config, REPO_ROOT / "results" / first_run / "config.yml")
    # The same names scripts/train.py or scripts/train_general.py gave the runs
    loader = train_general.load_config if host_wise else load_config
    runs = [loader(args.config, seed, args.name, args.reward)["run_name"] for seed in seeds]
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
        script = "train_general.py" if host_wise else "train.py"
        sys.exit(
            f"Not trained yet: {', '.join(missing)}. Train each one first:\n"
            f"    python scripts/{script} --config {args.config} --seed <N>{flags}"
        )

    group = runs[0].rsplit("_seed", 1)[0]  # e.g. small-linear_ddqn_shaped
    if host_wise:
        with open(REPO_ROOT / "results" / runs[0] / "config.yml", encoding="utf-8") as f:
            networks = networks_for(yaml.safe_load(f), args.networks)
        check_networks(networks, args.networks)
        rows = [row for run in runs for row in evaluate_host_wise_run(run, networks, args.episodes)]
        print_host_wise_table(rows)
        label = args.networks if args.networks in ("validation", "held-out") else "custom"
        save_rows(rows, REPO_ROOT / "results" / "eval" / f"{group}_{label}.csv")
        return

    rows = [evaluate_run(run, args.episodes, args.threshold) for run in runs]
    print_table(rows)
    save_rows(rows, REPO_ROOT / "results" / "eval" / f"{group}.csv")


if __name__ == "__main__":
    main()
