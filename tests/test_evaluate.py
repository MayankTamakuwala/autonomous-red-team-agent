"""Tests for scripts/evaluate.py: playing a greedy episode and reading the training log."""

import csv

import pytest

from scripts import evaluate, train_general
from scripts.evaluate import (
    check_networks,
    held_out_networks,
    is_host_wise,
    learned_at_step,
    networks_for,
    play_episode,
    training_noise,
)
from src.agent.dqn_agent import DQNAgent
from src.env.pool import generated_names


def write_log(path, rewards):
    """A fake episodes.csv where every episode is 10 steps long."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "total_steps", "reward"])
        for i, reward in enumerate(rewards):
            writer.writerow([i, (i + 1) * 10, reward])


def test_learned_at_step(tmp_path):
    """Returns the training step where the windowed mean first reaches the threshold."""
    log = tmp_path / "episodes.csv"
    write_log(log, [0, 0, 200, 200, 0])
    # Window means: [0, 0] = 0, [0, 200] = 100, [200, 200] = 200 -> first reached at episode 3
    assert learned_at_step(log, threshold=150, window=2) == 40
    assert learned_at_step(log, threshold=250, window=2) is None


def test_training_noise(tmp_path):
    """Redundant and noisy actions are summed over all episodes and divided by all steps."""
    log = tmp_path / "episodes.csv"
    with open(log, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "steps", "redundant", "noisy"])
        writer.writerow([0, 30, 20, 6])
        writer.writerow([1, 10, 0, 0])
    assert training_noise(log) == pytest.approx((20 / 40, 6 / 40))


def test_training_noise_old_log(tmp_path):
    """Logs from before the redundant/noisy columns existed give None, not a crash."""
    log = tmp_path / "episodes.csv"
    write_log(log, [0, 200])
    assert training_noise(log) == (None, None)


def test_play_episode(tiny_env):
    """An untrained agent's episode stops at max_steps and gives sensible metrics."""
    agent = DQNAgent(tiny_env.observation_space.shape[0], tiny_env.action_space.n)
    reward, steps, goal, redundant_ratio, noisy_ratio = play_episode(
        tiny_env, agent, 1, max_steps=20
    )

    assert isinstance(reward, float)
    assert 1 <= steps <= 20
    assert isinstance(goal, bool)
    assert 0.0 <= redundant_ratio <= 1.0
    assert 0.0 <= noisy_ratio <= 1.0


def test_held_out_networks():
    """Held-out scenarios first, then one generated network per held-out seed."""
    cfg = {
        "pool": {"scenarios": ["tiny"], "generated": {"hosts": [3, 12], "seeds": [0, 19]}},
        "held_out": {"scenarios": ["medium-multi-site"], "generated_seeds": [1000, 1002]},
    }
    names = held_out_networks(cfg)
    assert names[0] == "medium-multi-site"
    assert names[1:] == generated_names((3, 12), (1000, 1002))
    assert held_out_networks({"pool": {"scenarios": ["tiny"]}, "held_out": None}) == []


def test_networks_for():
    """validation = the pool's scenarios plus its first validation_generated generated networks."""
    cfg = {
        "pool": {"scenarios": ["tiny"], "generated": {"hosts": [3, 12], "seeds": [0, 9]}},
        "validation_generated": 2,
    }
    assert networks_for(cfg, "validation") == ["tiny"] + generated_names((3, 12), (0, 1))
    assert networks_for(cfg, "tiny, small-linear") == ["tiny", "small-linear"]


def test_is_host_wise(tmp_path):
    """A config with a `pool` is for train_general.py; one without is for train.py."""
    general, single = tmp_path / "general.yml", tmp_path / "single.yml"
    general.write_text("pool:\n  scenarios: [tiny]\n", encoding="utf-8")
    single.write_text("scenario: tiny\n", encoding="utf-8")
    assert is_host_wise(general)
    assert not is_host_wise(single)


def test_is_host_wise_without_pool(tmp_path):
    """A host-wise run on one scenario (no pool) is found by train_general's settings in its
    saved config.yml; a train.py run's saved config.yml has none."""
    config = tmp_path / "general_tiny.yml"
    config.write_text("scenario: tiny\n", encoding="utf-8")
    general_run, single_run = tmp_path / "general.yml", tmp_path / "single.yml"
    general_run.write_text("scenario: tiny\nvalidation_generated: 5\n", encoding="utf-8")
    single_run.write_text("scenario: tiny\n", encoding="utf-8")
    assert is_host_wise(config, general_run)
    assert not is_host_wise(config, single_run)
    assert not is_host_wise(config, tmp_path / "not_trained.yml")


def test_check_networks():
    """Scenario and generated names pass; a typo or an empty list exits with a message."""
    check_networks(["tiny", "gen_h8_s3"], "tiny,gen_h8_s3")
    with pytest.raises(SystemExit, match="Not a network: held_out"):
        check_networks(["held_out"], "held_out")
    with pytest.raises(SystemExit, match="No networks to play"):
        check_networks([], "held-out")


@pytest.mark.parametrize("track_tried", [False, True])
def test_evaluate_host_wise_run(tmp_path, monkeypatch, track_tried):
    """A host-wise checkpoint, with or without track_tried, loads and plays greedy episodes."""
    monkeypatch.setattr(train_general, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(evaluate, "REPO_ROOT", tmp_path)
    cfg = {
        **train_general.DEFAULTS,
        "track_tried": track_tried,
        "hidden_size": 16,
        "total_steps": 200,
        "learning_starts": 50,
        "eval_every": 2,
        "test_max_steps": 10,
        "max_episode_steps": 30,
        "run_name": "smoke",
    }
    train_general.train(cfg)
    rows = evaluate.evaluate_host_wise_run("smoke", ["tiny"], n_episodes=2)
    assert len(rows) == 1
    row = rows[0]
    assert row["network"] == "tiny" and row["episodes"] == 2
    assert 1 <= row["steps"] <= 10
    assert 0.0 <= row["goal_rate"] <= 1.0
