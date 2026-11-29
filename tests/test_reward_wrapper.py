"""Tests for RewardWrapper (src/env/reward_wrapper.py), on PenGym's tiny-small scenario.

Host (1, 0) is reachable from the start. It runs http and tomcat, but not ssh or proftpd, so:
  - e_ssh fails on it (noisy), e_http gives a user shell
  - pe_tomcat gives root once there is a shell, pe_daclsvc (needs proftpd) always fails
Host (2, 0) is sensitive (value 100): a subnet scan from (1, 0) finds it, e_ssh gets a shell,
and pe_tomcat gets root.
"""

import contextlib
import io

import pytest

from src.env.env_setup import SCENARIO_DIR, make_env

A = (1, 0)
SENSITIVE = (2, 0)

# Every kind of action, each run once: (action, target, redundant, noisy)
CASES = [
    ("service_scan", A, False, False),  # first look at the host's services
    ("service_scan", A, True, False),  # nothing new to learn
    ("e_ssh", A, True, True),  # failed exploit: always noisy
    ("pe_tomcat", A, True, False),  # failed privesc, no shell yet: a wasted turn, not noisy
    ("e_http", A, False, False),  # user shell
    ("pe_daclsvc", A, True, True),  # failed privesc with a shell: noisy
    ("pe_tomcat", A, False, False),  # root
]


def make(mode, **penalties):
    """tiny-small with the given reward mode, reset, plus a lookup from (name, target) to the
    action number."""
    env = make_env(SCENARIO_DIR / "tiny-small.yml", seed=0, reward=mode, **penalties)
    env.reset(seed=0)
    actions = env.unwrapped.action_space.actions
    return env, {(a.name, a.target): i for i, a in enumerate(actions)}


def step(env, action):
    """One step with PenGym's per-action print silenced. Returns (reward, info)."""
    with contextlib.redirect_stdout(io.StringIO()):
        _, reward, _, _, info = env.step(action)
    return reward, info


@pytest.mark.parametrize("mode", ["sparse", "default", "shaped"])
def test_info_marks_redundant_and_noisy_actions(mode):
    """Every mode marks each step as redundant and/or noisy, and keeps PenGym's reward."""
    env, index = make(mode)
    for name, target, redundant, noisy in CASES:
        _, info = step(env, index[name, target])
        assert info["redundant"] is redundant, (name, target)
        assert info["noisy"] is noisy, (name, target)
        assert isinstance(info["original_reward"], float)


def test_default_is_pengyms_reward():
    """The default mode changes nothing."""
    env, index = make("default")
    for name, target, *_ in CASES:
        reward, info = step(env, index[name, target])
        assert reward == info["original_reward"]


def test_shaped_penalizes_once_per_action():
    """Shaped subtracts noisy_penalty from noisy actions, redundant_penalty from other redundant
    actions, and nothing from useful ones."""
    env, index = make("shaped", redundant_penalty=1.0, noisy_penalty=3.0)
    for name, target, redundant, noisy in CASES:
        reward, info = step(env, index[name, target])
        penalty = 3.0 if noisy else 1.0 if redundant else 0.0
        assert reward == info["original_reward"] - penalty, (name, target)


def test_sparse_only_rewards_sensitive_hosts():
    """Sparse gives nothing for actions, and the host's value when a sensitive host is rooted."""
    env, index = make("sparse")
    path = [
        ("e_http", A),
        ("pe_tomcat", A),
        ("subnet_scan", A),
        ("e_ssh", SENSITIVE),
        ("pe_tomcat", SENSITIVE),
    ]
    rewards = [step(env, index[action])[0] for action in path]
    assert rewards == [0.0, 0.0, 0.0, 0.0, 100.0]


def test_knowledge_passes_through(tiny_env):
    """The MemoryWrapper's knowledge grid is still reachable from the outer wrapper."""
    tiny_env.reset(seed=0)
    assert tiny_env.knowledge is tiny_env.env.knowledge


def test_rejects_unknown_mode():
    """A typo in the config fails loudly instead of training on the default reward."""
    with pytest.raises(ValueError, match="Unknown reward mode"):
        make_env("tiny", reward="shapped")


def test_other_modes_need_memory():
    """Without MemoryWrapper there is no knowledge grid to judge redundant actions by."""
    with pytest.raises(ValueError, match="needs memory=True"):
        make_env("tiny", memory=False, reward="shaped")
