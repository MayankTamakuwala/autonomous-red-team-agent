"""Tests for generated networks (src/env/generated.py)."""

import numpy as np
import pytest

from src.env.common_view import ACTION_TYPES, EXPLOITS, N_FEATURES, PRIVESCS
from src.env.generated import make_generated_env, pick_best

SERVICES_HERE = ["srv_0", "srv_1", "srv_2", "srv_3", "srv_4"]
PROCESSES_HERE = ["proc_0", "proc_1", "proc_2"]


def test_duplicate_exploit_keeps_higher_access():
    """Two exploits on srv_0: the root one gets e_ssh, the user one is dropped; srv_1 gets none."""
    exploits = {
        "e_srv_4": {"service": "srv_4", "access": 2, "cost": 1, "prob": 1.0},
        "e_srv_0": {"service": "srv_0", "access": 2, "cost": 1, "prob": 1.0},
        "e_srv_0_os_0": {"service": "srv_0", "access": 1, "cost": 1, "prob": 1.0},
    }
    mapping = pick_best(exploits, SERVICES_HERE, EXPLOITS, "service")
    assert mapping == {"e_srv_4": "e_smtp", "e_srv_0": "e_ssh", "e_srv_0_os_0": None}


def test_tie_breaks_on_cost_then_keeps_first():
    """Same access: the cheaper one wins. Identical: the first one is kept."""
    cheaper = {
        "a": {"process": "proc_1", "access": 2, "cost": 3, "prob": 1.0},
        "b": {"process": "proc_1", "access": 2, "cost": 1, "prob": 1.0},
    }
    assert pick_best(cheaper, PROCESSES_HERE, PRIVESCS, "process") == {"a": None, "b": "pe_daclsvc"}

    identical = {
        "pe_proc_1": {"process": "proc_1", "access": 2, "cost": 1, "prob": 1.0},
        "pe_proc_1_os_0": {"process": "proc_1", "access": 2, "cost": 1, "prob": 1.0},
    }
    mapping = pick_best(identical, PROCESSES_HERE, PRIVESCS, "process")
    assert mapping == {"pe_proc_1": "pe_daclsvc", "pe_proc_1_os_0": None}


@pytest.mark.parametrize("n_hosts,seed", [(3, 0), (5, 0), (8, 3), (12, 7)])
def test_generated_env_has_the_common_shape(n_hosts, seed):
    """Observation is (hosts + 1, 15), and there are 12 action slots per host."""
    env = make_generated_env(n_hosts, seed)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (len(env.hosts) + 1, N_FEATURES)
    assert env.action_mask.shape == (len(env.hosts) * len(ACTION_TYPES),)
    # Every host can always be scanned
    per_host = env.action_mask.reshape(len(env.hosts), len(ACTION_TYPES))
    assert per_host[:, :4].all()


def test_same_seed_gives_same_network():
    """The same host count and seed build the same network."""
    first, second = make_generated_env(6, seed=4), make_generated_env(6, seed=4)
    assert first.hosts == second.hosts
    assert np.array_equal(first.action_table, second.action_table)


def test_random_allowed_actions_never_raise():
    """Playing only actions in action_mask works, and the observation keeps its shape."""
    env = make_generated_env(8, seed=3)
    obs, _ = env.reset(seed=0)
    allowed = np.flatnonzero(env.action_mask)
    rng = np.random.default_rng(0)
    for _ in range(200):
        obs, _, done, truncated, _ = env.step(int(rng.choice(allowed)))
        assert obs.shape == (len(env.hosts) + 1, N_FEATURES)
        if done or truncated:
            obs, _ = env.reset(seed=0)
