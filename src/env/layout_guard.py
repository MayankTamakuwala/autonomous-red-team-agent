"""Lets several NASim/PenGym networks be used in one program.

Two libraries keep per-network information in places shared by every network, and building a
network overwrites it:

    - NASim keeps the layout of a host's row (how long it is, and where access, services,
      processes, ... sit in it) in class variables on HostVector.
    - PenGym keeps the current scenario (its firewall, address space, and topology, which its
      simulated actions read) in one module variable, pengym.utilities.scenario.

A network built earlier then reads the wrong layout or the wrong scenario: an IndexError,
a "could not broadcast" error, or a KeyError for a host it doesn't have.

LayoutGuard saves both right after its network is built and puts them back before every reset
and step, so each network always uses its own. make_env and make_generated_env add it, so it
sits directly on the NASim env:

    NASim / PenGym env -> LayoutGuard -> MemoryWrapper -> CommonView

(PenGym's other module variables are either set at the start of every step by PenGym itself,
like current_state, or only used in its real cyber-range mode.)
"""

import sys

import gymnasium as gym
from nasim.envs.host_vector import HostVector

# Every class variable HostVector sets when a network is built
LAYOUT_ATTRIBUTES = [
    "address_space_bounds",
    "num_os",
    "os_idx_map",
    "num_services",
    "service_idx_map",
    "num_processes",
    "process_idx_map",
    "state_size",
    "_subnet_address_idx",
    "_host_address_idx",
    "_compromised_idx",
    "_reachable_idx",
    "_discovered_idx",
    "_value_idx",
    "_discovery_value_idx",
    "_access_idx",
    "_os_start_idx",
    "_service_start_idx",
    "_process_start_idx",
]


def _copy(value):
    """A copy of dicts (so later changes to HostVector's dict don't reach a saved one)."""
    return dict(value) if isinstance(value, dict) else value


def save_layout():
    """The current HostVector layout."""
    return {name: _copy(getattr(HostVector, name)) for name in LAYOUT_ATTRIBUTES}


def restore_layout(layout):
    """Put a saved layout back on HostVector."""
    for name, value in layout.items():
        setattr(HostVector, name, _copy(value))


def pengym_utilities():
    """PenGym's utilities module if PenGym has been loaded, else None."""
    return sys.modules.get("pengym.utilities")


def is_pengym(env):
    """True for a PenGym env (pure NASim envs, like generated networks, don't use PenGym's)."""
    return type(env.unwrapped).__module__.startswith("pengym")


class LayoutGuard(gym.Wrapper):
    """Puts its network's HostVector layout (and PenGym scenario) back before every reset and step.

    Wrap the NASim/PenGym env right after it's built, before any other network is built.
    """

    def __init__(self, env):
        super().__init__(env)
        self.layout = save_layout()
        utilities = pengym_utilities()
        self.pengym_scenario = utilities.scenario if utilities and is_pengym(env) else None

    def restore(self):
        """Make this network's layout and scenario the current ones."""
        restore_layout(self.layout)
        if self.pengym_scenario is not None:
            pengym_utilities().scenario = self.pengym_scenario

    def reset(self, **kwargs):
        self.restore()
        return self.env.reset(**kwargs)

    def step(self, action):
        self.restore()
        return self.env.step(action)
