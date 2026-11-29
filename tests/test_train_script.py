"""Tests for scripts/train.py: reading a config, naming the run, and logging episodes."""

import csv
import io
import os

from scripts.train import CSV_COLUMNS, DEFAULTS, checkpoint_score, load_config, run_episodes
from src.agent.dqn_agent import DQNAgent
from src.agent.replay_buffer import ReplayBuffer
from src.env.env_setup import make_env


def test_run_name(tmp_path):
    """The run is named after the config file (or --name), then the algorithm, the reward mode,
    and the seed."""
    config = tmp_path / "tiny.yml"
    config.write_text("seed: 0\n", encoding="utf-8")

    assert load_config(config)["run_name"] == "tiny_dqn_default_seed0"
    assert load_config(config, seed_override=3)["run_name"] == "tiny_dqn_default_seed3"
    assert load_config(config, run_name_override="exp")["run_name"] == "exp_dqn_default_seed0"
    assert load_config(config, 3, "exp")["run_name"] == "exp_dqn_default_seed3"


def test_run_name_double_dqn(tmp_path):
    """A config with double_dqn: true gets "ddqn" in its run name."""
    config = tmp_path / "tiny.yml"
    config.write_text("seed: 0\ndouble_dqn: true\n", encoding="utf-8")

    assert load_config(config, seed_override=2)["run_name"] == "tiny_ddqn_default_seed2"


def test_reward_mode(tmp_path):
    """The config's reward mode goes in the run name, and --reward overrides it."""
    config = tmp_path / "tiny.yml"
    config.write_text("seed: 0\nreward: sparse\n", encoding="utf-8")

    assert load_config(config)["run_name"] == "tiny_dqn_sparse_seed0"
    cfg = load_config(config, reward_override="shaped")
    assert cfg["reward"] == "shaped"
    assert cfg["run_name"] == "tiny_dqn_shaped_seed0"


def test_run_episodes_writes_both_rewards_and_action_counts(tmp_path):
    """A short shaped run writes one full row per episode: PenGym's reward and the shaped one,
    and redundant/noisy counts that the shaped penalties account for exactly."""
    cfg = {
        **DEFAULTS,
        "total_steps": 300,
        "max_episode_steps": 40,
        "learning_starts": 10_000,  # no learning: only the logging is under test
        "log_every": 2,
        "reward": "shaped",
    }
    env = make_env("tiny", seed=0, reward="shaped")
    agent = DQNAgent(env.observation_space.shape[0], env.action_space.n)
    out = io.StringIO()
    with open(os.devnull, "w", encoding="utf-8") as devnull:
        run_episodes(
            cfg, env, agent, ReplayBuffer(100), csv.writer(out), devnull, tmp_path / "best.pt"
        )

    rows = [dict(zip(CSV_COLUMNS, row)) for row in csv.reader(io.StringIO(out.getvalue()))]
    assert rows, "at least one episode should finish in 300 steps of 40"
    assert (tmp_path / "best.pt").is_file()
    for row in rows:
        steps, redundant, noisy = int(row["steps"]), int(row["redundant"]), int(row["noisy"])
        assert 0 <= noisy <= steps and 0 <= redundant <= steps
        # Each noisy action costs 3 and each other redundant one 1. A failed action reveals
        # nothing, so every noisy action is also counted as redundant.
        penalty = 3 * noisy + 1 * (redundant - noisy)
        assert float(row["train_reward"]) == float(row["reward"]) - penalty


def test_checkpoint_score_prefers_reward_then_fewer_steps():
    """A higher mean reward always wins; on a tie, the block with fewer steps wins. Sparse gives
    200 to every episode that reaches the goal, so a slow, mostly random block must not beat (or
    tie with) a block that reaches it quickly."""
    slow_block = checkpoint_score([200, 200], [300, 500])
    fast_block = checkpoint_score([200, 200], [7, 7])
    assert fast_block > slow_block
    assert checkpoint_score([160, 160], [50, 50]) > checkpoint_score([150, 150], [5, 5])
