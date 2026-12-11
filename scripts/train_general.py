# pylint: disable=duplicate-code
"""Train the general (host-wise) DQN agent on one network or on a pool of networks.

Usage:
    python scripts/train_general.py --config configs/general_tiny.yml   # tiny only
    python scripts/train_general.py --config configs/general_pool.yml   # the whole pool
    python scripts/train_general.py --config configs/general_pool.yml --seed 1
    python scripts/train_general.py --config configs/general_pool.yml --reward shaped

Run name: <config filename or --name>_<dqn or ddqn>_<reward>_seed<N>, e.g.
general_pool_ddqn_default_seed0, the same as scripts/train.py.

`reward` (sparse, default, or shaped; see src/env/reward_wrapper.py) is the reward the agent
learns from. The `reward` columns and the test episodes always use PenGym's reward, so runs
with different rewards compare on one scale.

Unlike scripts/train.py, the agent sees every network through CommonView and uses
HostQNetwork, so the same agent can play networks of any size. With a `pool` in the config,
each episode is played on a network picked from it (see src/env/pool.py). Networks under
`held_out` are never trained on; they're kept for testing on unseen networks.

The checkpoint is picked by test episodes with epsilon = 0 (no random moves): every eval_every
episodes, one on each validation network (the pool's scenarios plus its first
validation_generated generated networks, or the generated networks from the optional
`validation_seeds: [first, last]`, which must not overlap the training or held-out seeds),
played on separate copies of them. The checkpoint is saved when the mean test reward is a new
best. Training episodes include random moves, which can hide an agent that loops.

Writes:
    results/<run_name>/episodes.csv   one row per training episode, with the network it used
    results/<run_name>/tests.csv      one row per test episode (one per validation network)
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
from src.agent.host_replay_buffer import BalancedReplayBuffer
from src.agent.schedules import linear_epsilon
from src.env.common_view import n_features
from src.env.pool import GENERATED_NAME, NetworkPool, check_held_out, generated_names, step_limit
from src.env.reward_wrapper import NOISY_PENALTY, REDUNDANT_PENALTY

# pylint: enable=wrong-import-position

# Used for any setting a config file leaves out. gamma and lr are the values that solved tiny
# on 10 of 10 seeds with this agent (see issue #25).
DEFAULTS = {
    # Without a pool, train on this one scenario
    "scenario": "external/PenGym/database/scenarios/tiny.yml",
    "pool": None,
    "held_out": None,
    "generated_fraction": 0.5,
    "validation_generated": 5,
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
    "test_max_steps": 300,
    "device": "cpu",
    "reward": "default",
    "redundant_penalty": REDUNDANT_PENALTY,
    "noisy_penalty": NOISY_PENALTY,
    # Add the actions already tried on each host to the observation (see CommonView)
    "track_tried": False,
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
    "train_reward",
    "redundant",
    "noisy",
]
TEST_COLUMNS = ["episode", "total_steps", "network", "steps", "reward", "goal_reached"]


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


def networks_from_config(cfg):
    """The training scenarios, generated networks, and validation networks the config asks for.

    Without a `pool`, the pool is just the config's `scenario`. Raises ValueError if a held-out
    network is also in the pool. Validation is the pool's scenarios plus either the first
    validation_generated training networks or, if the config sets `validation_seeds:
    [first, last]`, one generated network per seed in that range (never trained on; must not
    overlap the training or held-out seeds).
    """
    pool = cfg["pool"] or {"scenarios": [Path(cfg["scenario"]).stem]}
    scenarios = list(pool.get("scenarios", []))
    generated_cfg = pool.get("generated")
    generated = generated_names(**generated_cfg) if generated_cfg else []

    held_out = cfg["held_out"] or {}
    check_held_out(
        scenarios,
        generated_cfg["seeds"] if generated_cfg else None,
        held_out.get("scenarios", []),
        held_out.get("generated_seeds"),
    )

    validation_seeds = cfg.get("validation_seeds")
    if validation_seeds:
        validation = scenarios + separate_validation(
            validation_seeds, generated_cfg, held_out.get("generated_seeds")
        )
    else:
        validation = scenarios + generated[: cfg["validation_generated"]]
    return scenarios, generated, validation


def separate_validation(validation_seeds, generated_cfg, held_out_seeds):
    """Generated validation networks from their own seeds, (first, last) both included.

    Host counts come from the pool's `generated.hosts`. Raises ValueError if the pool has no
    generated networks, if the range is not [first, last] with first <= last, or if the
    validation seeds overlap the training or held-out seeds.
    """
    if not generated_cfg:
        raise ValueError("validation_seeds needs generated networks in the pool (pool.generated)")
    if len(validation_seeds) != 2 or validation_seeds[0] > validation_seeds[1]:
        raise ValueError(
            f"validation_seeds must be [first, last] with first <= last: {validation_seeds}"
        )
    first, last = validation_seeds
    for label, other in (("training", generated_cfg["seeds"]), ("held-out", held_out_seeds)):
        if other and first <= other[1] and other[0] <= last:
            raise ValueError(
                f"Validation seeds {first}-{last} overlap {label} seeds {other[0]}-{other[1]}"
            )
    return generated_names(generated_cfg["hosts"], validation_seeds)


def run_validation(agent, validation_pool, cfg):
    """One test episode (epsilon = 0) on every validation network.

    Returns a list of (network, steps, reward, goal reached) and the mean reward.
    """
    results = []
    for name in validation_pool.names:
        env = validation_pool.get(name)
        limit = min(step_limit(env, cfg["max_episode_steps"]), cfg["test_max_steps"])
        reward, steps, goal = greedy_episode(agent, env, limit, seed=cfg["seed"])
        results.append((name, steps, reward, goal))
    return results, float(np.mean([reward for _, _, reward, _ in results]))


# pylint: disable-next=too-many-arguments
def run_episodes(cfg, pool, validation_pool, agent, buffer, out):
    """Main loop: act, store, learn, log each episode, and test every eval_every episodes.

    pool: picks each episode's network. validation_pool: holds the test copies.
    out: dict with "episodes" and "tests" (csv writers), "devnull" (a file that discards
    PenGym's prints), and "checkpoint" (where the best network is saved).
    """
    best_test = float("-inf")
    episode = 0
    network, env = pool.pick()
    limit = min(step_limit(env, cfg["max_episode_steps"]), cfg["max_episode_steps"])
    obs, _ = env.reset(seed=cfg["seed"])
    ep_reward, ep_steps, ep_losses = 0.0, 0, []
    ep_train_reward, ep_redundant, ep_noisy = 0.0, 0, 0
    recent_rewards = []

    for step in range(1, cfg["total_steps"] + 1):
        # 1. Act, using only the actions this network has
        epsilon = linear_epsilon(step, cfg["eps_start"], cfg["eps_end"], cfg["eps_decay_steps"])
        action = agent.act(obs, epsilon, env.action_mask)
        with contextlib.redirect_stdout(out["devnull"]):
            next_obs, reward, done, truncated, info = env.step(action)

        # 2. Store, with the network's action mask so learn() can leave out missing actions.
        #    Only `done` (goal reached) counts as an ending, not running out of steps.
        #    Scenario files and generated networks each get their share of every batch.
        group = "generated" if GENERATED_NAME.fullmatch(network) else "scenario"
        buffer.add(network, obs, action, reward, next_obs, done, env.action_mask, group=group)
        obs = next_obs
        ep_reward += info["original_reward"]  # PenGym's reward, to compare reward modes
        ep_train_reward += reward  # the reward the agent learns from
        ep_redundant += info["redundant"]
        ep_noisy += info["noisy"]
        ep_steps += 1

        # 3. Learn from a random batch once the buffer has enough experiences
        if len(buffer) >= cfg["learning_starts"] and step % cfg["train_every"] == 0:
            ep_losses.append(agent.learn(buffer.sample(cfg["batch_size"])))

        # 4. Refresh the target network
        if step % cfg["target_update"] == 0:
            agent.sync_target()

        if not (done or truncated or ep_steps >= limit):
            continue

        # 5. Episode over: log it
        mean_loss = round(float(np.mean(ep_losses)), 4) if ep_losses else ""
        out["episodes"].writerow(
            [
                episode,
                step,
                ep_steps,
                ep_reward,
                bool(done),
                round(epsilon, 4),
                mean_loss,
                network,
                ep_train_reward,
                ep_redundant,
                ep_noisy,
            ]
        )
        recent_rewards.append(ep_reward)
        episode += 1

        if episode % cfg["log_every"] == 0:
            print(
                f"Episode {episode:>5} | step {step:>8} | epsilon {epsilon:.2f} | "
                f"mean reward (last {len(recent_rewards)}) {np.mean(recent_rewards):>8.1f}"
            )
            recent_rewards = []

        # 6. Test with no random moves on every validation network, and keep the network
        #    with the best mean test reward
        if episode % cfg["eval_every"] == 0:
            results, mean_test = run_validation(agent, validation_pool, cfg)
            for name, test_steps, test_reward, test_goal in results:
                out["tests"].writerow([episode, step, name, test_steps, test_reward, test_goal])
            solved = sum(goal for _, _, _, goal in results)
            print(f"  Test: mean reward {mean_test:.1f}, solved {solved}/{len(results)}")
            if mean_test > best_test:
                best_test = mean_test
                agent.save(out["checkpoint"])
                print("  New best test, saved")

        # 7. Next episode, on a newly picked network
        network, env = pool.pick()
        limit = min(step_limit(env, cfg["max_episode_steps"]), cfg["max_episode_steps"])
        obs, _ = env.reset(seed=cfg["seed"] + episode)
        ep_reward, ep_steps, ep_losses = 0.0, 0, []
        ep_train_reward, ep_redundant, ep_noisy = 0.0, 0, 0


def train(cfg):
    """Build everything from the config, train, and save results and the best network."""
    set_seeds(cfg["seed"])
    scenarios, generated, validation = networks_from_config(cfg)
    reward_settings = {
        "reward": cfg["reward"],
        "redundant_penalty": cfg["redundant_penalty"],
        "noisy_penalty": cfg["noisy_penalty"],
    }
    pool = NetworkPool(
        scenarios,
        generated,
        cfg["generated_fraction"],
        seed=cfg["seed"],
        reward_settings=reward_settings,
        track_tried=cfg["track_tried"],
    )
    # Separate copies for testing, so a test never interrupts a training episode. This pool
    # is never picked from; it only builds and keeps the validation networks.
    validation_pool = NetworkPool(
        validation,
        seed=cfg["seed"],
        reward_settings=reward_settings,
        track_tried=cfg["track_tried"],
    )
    agent = DQNAgent(
        hidden_size=cfg["hidden_size"],
        lr=cfg["lr"],
        gamma=cfg["gamma"],
        double=cfg["double_dqn"],
        host_wise=True,
        n_features=n_features(cfg["track_tried"]),
        device=cfg["device"],
    )
    # One buffer per network, so a network it can't solve yet doesn't crowd out the others.
    # Batches are split between scenarios and generated networks like the episodes are.
    shares = {"generated": cfg["generated_fraction"], "scenario": 1 - cfg["generated_fraction"]}
    buffer = BalancedReplayBuffer(cfg["buffer_capacity"], group_shares=shares)

    run_dir = REPO_ROOT / "results" / cfg["run_name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)

    checkpoint = REPO_ROOT / "checkpoints" / f"{cfg['run_name']}.pt"
    checkpoint.parent.mkdir(exist_ok=True)

    print(
        f"Training {cfg['run_name']} for {cfg['total_steps']} steps on {len(scenarios)} "
        f"scenarios and {len(generated)} generated networks "
        f"({len(validation)} used for testing)"
    )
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
        run_episodes(cfg, pool, validation_pool, agent, buffer, out)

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
        "--reward",
        choices=["sparse", "default", "shaped"],
        default=None,
        help="Override the config's reward",
    )
    args = parser.parse_args()
    train(load_config(args.config, args.seed, args.name, args.reward))


if __name__ == "__main__":
    main()
