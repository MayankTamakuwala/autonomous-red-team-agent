"""Tests for LayoutGuard (src/env/layout_guard.py): several networks in one program."""

import numpy as np

from src.env.pool import build_network


def test_networks_built_earlier_still_work():
    """A network keeps working after others are built, and steps can alternate between them."""
    tiny = build_network("tiny")
    first_obs = tiny.reset(seed=0)[0]

    generated = build_network("gen_h8_s3")
    honeypot = build_network("small-honeypot")

    assert np.array_equal(tiny.reset(seed=0)[0], first_obs)
    generated.reset(seed=0)
    honeypot.reset(seed=0)
    for env in (tiny, generated, honeypot, tiny, generated):
        allowed = np.flatnonzero(env.action_mask)
        obs, *_ = env.step(int(allowed[0]))
        assert obs.shape == (len(env.hosts) + 1, obs.shape[1])
