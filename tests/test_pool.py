"""Tests for the network pool (src/env/pool.py)."""

import random

import numpy as np
import pytest

from src.env.common_view import N_FEATURES, n_features
from src.env.pool import (
    GENERATED_NAME,
    NetworkPool,
    build_network,
    check_held_out,
    generated_names,
)


def test_build_network_from_scenario_and_generated_names():
    """A scenario name and a generated name both give CommonView envs of the right size."""
    tiny = build_network("tiny")
    assert tiny.reset(seed=0)[0].shape == (4, N_FEATURES)
    generated = build_network("gen_h5_s0")
    assert generated.reset(seed=0)[0].shape == (len(generated.hosts) + 1, N_FEATURES)


def test_generated_names_are_stable_and_in_range():
    """Host counts stay in range, and a seed gives the same name in any list."""
    names = generated_names(hosts=(3, 12), seeds=(0, 49))
    assert len(names) == 50
    for name in names:
        match = GENERATED_NAME.fullmatch(name)
        assert match and 3 <= int(match["hosts"]) <= 12
    assert generated_names(hosts=(3, 12), seeds=(10, 12)) == names[10:13]


def test_pick_follows_generated_fraction_and_seed():
    """Fraction 0 picks only scenarios, 1 only generated, and the same seed repeats the picks."""
    scenarios, generated = ["tiny"], ["gen_h3_s0", "gen_h4_s1"]
    only_scenarios = NetworkPool(scenarios, generated, generated_fraction=0.0, seed=0)
    assert {only_scenarios.pick()[0] for _ in range(10)} == {"tiny"}
    only_generated = NetworkPool(scenarios, generated, generated_fraction=1.0, seed=0)
    assert {only_generated.pick()[0] for _ in range(20)} <= set(generated)

    first = NetworkPool(scenarios, generated, seed=3)
    second = NetworkPool(scenarios, generated, seed=3)
    assert [first.pick()[0] for _ in range(10)] == [second.pick()[0] for _ in range(10)]


def test_get_builds_once_and_leaves_random_draws_unchanged():
    """The same name gives the same env object, and building doesn't change random draws."""
    pool = NetworkPool(["tiny"], ["gen_h3_s0"])
    np.random.seed(1)
    random.seed(1)
    expected = (float(np.random.rand()), random.random())

    np.random.seed(1)
    random.seed(1)
    env = pool.get("gen_h3_s0")
    pool.get("tiny")
    assert (float(np.random.rand()), random.random()) == expected
    assert pool.get("gen_h3_s0") is env


def test_check_held_out_rejects_overlap():
    """Held-out scenarios or seeds that are also in the pool raise ValueError."""
    check_held_out(["tiny"], (0, 199), ["medium-multi-site"], (1000, 1049))  # no overlap
    with pytest.raises(ValueError):
        check_held_out(["tiny", "medium-multi-site"], None, ["medium-multi-site"], None)
    with pytest.raises(ValueError):
        check_held_out([], (0, 199), [], (150, 250))


def test_pool_passes_track_tried_to_every_network():
    """track_tried reaches scenario files and generated networks alike."""
    pool = NetworkPool(["tiny"], ["gen_h3_s0"], track_tried=True)
    for name in pool.names:
        obs, _ = pool.get(name).reset(seed=0)
        assert obs.shape[1] == n_features(True)
