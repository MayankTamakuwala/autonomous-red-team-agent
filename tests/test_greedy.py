"""Tests for greedy_episode (src/agent/greedy.py)."""

import random

import numpy as np
import pytest

from src.agent.dqn_agent import DQNAgent
from src.agent.greedy import greedy_episode
from src.env.common_view import CommonView
from src.env.env_setup import SCENARIO_DIR, make_env


@pytest.fixture(name="tiny_view")
def fixture_tiny_view():
    """PenGym's tiny scenario seen through CommonView."""
    return CommonView(make_env(SCENARIO_DIR / "tiny.yml", seed=0))


def test_greedy_episode_leaves_random_draws_unchanged(tiny_view):
    """Training draws the same random numbers whether or not a test episode ran in between."""
    agent = DQNAgent(host_wise=True)

    random.seed(0)
    np.random.seed(0)
    expected = (random.random(), float(np.random.rand()))

    random.seed(0)
    np.random.seed(0)
    greedy_episode(agent, tiny_view, max_steps=50, seed=0)
    assert (random.random(), float(np.random.rand())) == expected


def test_greedy_episode_stops_at_max_steps(tiny_view):
    """It returns a float reward, at most max_steps steps, and a bool for the goal."""
    agent = DQNAgent(host_wise=True)
    reward, steps, goal = greedy_episode(agent, tiny_view, max_steps=30, seed=0)
    assert isinstance(reward, float)
    assert 1 <= steps <= 30
    assert isinstance(goal, bool)
