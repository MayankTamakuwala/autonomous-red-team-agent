"""The pool of networks the general agent trains on.

Every network has a name:
    - a scenario file in PenGym's database: "tiny", "small-honeypot", ...
    - a generated network: "gen_h8_s3" = 8 hosts, generator seed 3

The name is enough to rebuild the exact network, so it's what gets logged.

Usage:
    names = generated_names(hosts=(3, 12), seeds=(0, 199))   # ["gen_h5_s0", "gen_h11_s1", ...]
    pool = NetworkPool(["tiny", "small-honeypot"], names, generated_fraction=0.5, seed=0)
    name, env = pool.pick()      # a CommonView env, built the first time it's picked
"""

import random
import re

import numpy as np

from src.env.common_view import CommonView
from src.env.env_setup import SCENARIO_DIR, make_env
from src.env.generated import make_generated_env

GENERATED_NAME = re.compile(r"gen_h(?P<hosts>\d+)_s(?P<seed>\d+)")


def generated_name(n_hosts, seed):
    """The name of a generated network, e.g. generated_name(8, 3) == "gen_h8_s3"."""
    return f"gen_h{n_hosts}_s{seed}"


def generated_names(hosts, seeds):
    """Names of generated networks: one per seed in seeds = (first, last), both included.

    Each seed gets a host count between hosts = (fewest, most), both included. The count depends
    only on the seed, so a seed always gives the same network whatever range it's listed in.
    """
    fewest, most = hosts
    first, last = seeds
    names = []
    for seed in range(first, last + 1):
        n_hosts = int(np.random.default_rng(seed).integers(fewest, most + 1))
        names.append(generated_name(n_hosts, seed))
    return names


def build_network(name, track_tried=False, **reward_settings):
    """Build the CommonView env for a scenario name or a generated network name.

    track_tried: passed to CommonView.
    reward_settings: reward, redundant_penalty, and noisy_penalty, as in make_env.
    """
    match = GENERATED_NAME.fullmatch(name)
    if match:
        return make_generated_env(
            int(match["hosts"]), int(match["seed"]), track_tried=track_tried, **reward_settings
        )
    return CommonView(
        make_env(SCENARIO_DIR / f"{name}.yml", **reward_settings), track_tried=track_tried
    )


def step_limit(env, default):
    """The network's own step limit from its scenario, or `default` if it doesn't set one."""
    limit = getattr(env.unwrapped.scenario, "step_limit", None)
    return int(limit) if limit else default


def check_held_out(scenarios, generated_seeds, held_out_scenarios, held_out_seeds):
    """Raise ValueError if anything held out for testing is also in the training pool.

    generated_seeds and held_out_seeds are (first, last) ranges, both included, or None.
    """
    overlap = set(scenarios) & set(held_out_scenarios)
    if overlap:
        raise ValueError(f"Held-out scenarios are also in the pool: {sorted(overlap)}")
    if generated_seeds and held_out_seeds:
        (first, last), (held_first, held_last) = generated_seeds, held_out_seeds
        if first <= held_last and held_first <= last:
            raise ValueError(
                f"Generated seeds {first}-{last} overlap held-out seeds {held_first}-{held_last}"
            )


class NetworkPool:
    """Picks a network for each episode, and builds each network once.

    Picking happens in two steps so the few scenarios aren't drowned out by many generated
    networks: first scenario or generated (generated with probability generated_fraction), then
    one network from that group, uniformly. Picks use their own random generator, so they don't
    change the random numbers training draws, and the same seed gives the same picks.

    Building a network can reseed NumPy's global generator, so Python's and NumPy's random
    states are put back after each build.
    """

    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    def __init__(
        self,
        scenarios,
        generated=(),
        generated_fraction=0.5,
        seed=0,
        reward_settings=None,
        track_tried=False,
    ):
        self.scenarios = list(scenarios)
        # The reward every network is built with (see build_network)
        self.reward_settings = reward_settings or {}
        # Whether every network's observation includes the actions already tried (CommonView)
        self.track_tried = track_tried
        self.generated = list(generated)
        if not self.scenarios and not self.generated:
            raise ValueError("The pool has no networks")
        self.generated_fraction = generated_fraction
        self.rng = np.random.default_rng(seed)
        self.cache = {}

    @property
    def names(self):
        """Every network name in the pool."""
        return self.scenarios + self.generated

    def get(self, name):
        """The env for a network name, built the first time it's asked for."""
        if name not in self.cache:
            python_state, numpy_state = random.getstate(), np.random.get_state()
            try:
                self.cache[name] = build_network(
                    name, track_tried=self.track_tried, **self.reward_settings
                )
            finally:
                random.setstate(python_state)
                np.random.set_state(numpy_state)
        return self.cache[name]

    def pick(self):
        """Pick the next episode's network. Returns (name, env)."""
        if not self.generated:
            group = self.scenarios
        elif not self.scenarios:
            group = self.generated
        else:
            use_generated = self.rng.random() < self.generated_fraction
            group = self.generated if use_generated else self.scenarios
        name = group[int(self.rng.integers(len(group)))]
        return name, self.get(name)
