"""NASim generated networks, set up to look like our scenario files to the agent.

Usage:
    from src.env.generated import make_generated_env

    env = make_generated_env(n_hosts=8, seed=3)   # a CommonView, like CommonView(make_env(...))
    obs, info = env.reset(seed=0)                 # shape (9, 15)

NASim's generator names things generically ("srv_0", "proc_1", "e_srv_0_os_0"). This file
maps them onto the shared names in src/env/common_view.py:
    - services, OS, and processes by position: srv_0 -> ssh, os_0 -> linux, proc_0 -> tomcat
    - exploits by the service they target, privilege escalations by the process they target
    - the generator picks exploits at random, so a service can have two (one is dropped: we keep
      the one with the highest access, then lowest cost, then highest probability) or none (that
      action is just not in this network's action_mask)
"""

import nasim

from src.env.common_view import EXPLOITS, OS, PRIVESCS, PROCESSES, SERVICES, CommonView
from src.env.memory_wrapper import MemoryWrapper
from src.env.layout_guard import LayoutGuard
from src.env.reward_wrapper import NOISY_PENALTY, REDUNDANT_PENALTY, RewardWrapper

# Generator settings that match our scenario files: the shared counts, two sensitive hosts
# worth 100 each, and no reward for ordinary hosts or for discovering hosts.
GENERATOR_SETTINGS = {
    "num_os": len(OS),
    "num_processes": len(PROCESSES),
    "num_exploits": len(EXPLOITS),
    "num_privescs": len(PRIVESCS),
    "r_sensitive": 100,
    "r_user": 100,
    "base_host_value": 0,
    "host_discovery_value": 0,
}


def by_position(own, shared):
    """Map each of this network's names to the shared name at the same position."""
    return {name: shared[i] for i, name in enumerate(own)}


def pick_best(actions, own_targets, shared_slots, target_key):
    """Map each action to the shared slot for what it targets, keeping one action per slot.

    actions: dict from action name to its definition (with "access", "cost", "prob").
    own_targets: this network's services (for exploits) or processes (for privescs).
    shared_slots: EXPLOITS or PRIVESCS, in the same order as SERVICES or PROCESSES.
    target_key: "service" or "process".

    Returns a dict from every action name to its shared slot, or None if a better action
    already has that slot.
    """
    best = {}  # slot -> (score, action name)
    for name, action in actions.items():
        slot = shared_slots[list(own_targets).index(action[target_key])]
        score = (action["access"], -action["cost"], action["prob"])
        if slot not in best or score > best[slot][0]:
            best[slot] = (score, name)

    mapping = {name: None for name in actions}
    for slot, (_, name) in best.items():
        mapping[name] = slot
    return mapping


def generated_aliases(scenario):
    """The aliases dict for CommonView that maps a generated scenario onto the shared names."""
    aliases = {}
    aliases.update(by_position(scenario.os, OS))
    aliases.update(by_position(scenario.services, SERVICES))
    aliases.update(by_position(scenario.processes, PROCESSES))
    aliases.update(pick_best(scenario.exploits, scenario.services, EXPLOITS, "service"))
    aliases.update(pick_best(scenario.privescs, scenario.processes, PRIVESCS, "process"))
    return aliases


# pylint: disable-next=too-many-arguments
def make_generated_env(
    n_hosts,
    seed,
    reward="default",
    redundant_penalty=REDUNDANT_PENALTY,
    noisy_penalty=NOISY_PENALTY,
    track_tried=False,
    **overrides,
):
    """Generate a network with n_hosts hosts and wrap it like make_env + CommonView.

    seed: decides the network's layout, so the same (n_hosts, seed) always gives the same
        network.
    reward, redundant_penalty, noisy_penalty: the reward the agent learns from, as in make_env.
    track_tried: passed to CommonView.
    overrides: any other ScenarioGenerator.generate setting, to change GENERATOR_SETTINGS.
    """
    settings = {**GENERATOR_SETTINGS, **overrides}
    env = nasim.generate(n_hosts, len(SERVICES), flat_obs=False, seed=seed, **settings)
    memory = MemoryWrapper(LayoutGuard(env))
    return CommonView(
        RewardWrapper(memory, reward, redundant_penalty, noisy_penalty),
        aliases=generated_aliases(env.unwrapped.scenario),
        track_tried=track_tried,
    )
