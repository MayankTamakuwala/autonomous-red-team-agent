"""Tests for scripts/evaluate.py: playing a greedy episode and reading the training log."""

import csv

import pytest

from scripts.evaluate import learned_at_step, play_episode, training_noise
from src.agent.dqn_agent import DQNAgent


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
