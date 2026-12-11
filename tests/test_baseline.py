"""Tests for the baseline agents (scripts/baseline.py)."""

from scripts.baseline import COLUMNS, run_baselines
from src.env.env_setup import REPO_ROOT


def test_pengym_fixed_paths_reach_the_goal():
    """PenGym's two fixed paths on medium-multi-site reach the goal in 16 and 7 steps."""
    rows = run_baselines(REPO_ROOT / "configs" / "medium-multi-site.yml", n_episodes=2, seed=0)
    by_agent = {row["agent"]: row for row in rows}

    assert by_agent["hand-coded"]["steps"] == 16 and by_agent["hand-coded"]["goal_rate"] == 1
    assert by_agent["shortest"]["steps"] == 7 and by_agent["shortest"]["goal_rate"] == 1
    assert by_agent["shortest"]["redundant_ratio"] == 0


def test_random_agent_is_repeatable():
    """The random agent gives the same table row for the same seed, with every column filled."""
    config = REPO_ROOT / "configs" / "tiny.yml"
    first = run_baselines(config, n_episodes=3, seed=0)
    second = run_baselines(config, n_episodes=3, seed=0)

    assert [row["agent"] for row in first] == ["random"]  # tiny has no fixed path
    assert first == second
    assert set(first[0]) == set(COLUMNS)
