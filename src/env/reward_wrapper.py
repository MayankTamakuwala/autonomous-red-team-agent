"""Chooses the reward the agent learns from: sparse, default, or shaped.

PenGym's own reward is the value of a sensitive host when it is first rooted (100 in our
scenarios), minus the cost of every action (1 for scans, up to 3 for some exploits). The modes:

- sparse: only the value of newly rooted sensitive hosts; actions cost nothing
- default: PenGym's reward, unchanged
- shaped: default, minus a penalty for each noisy or redundant action (see RewardWrapper)

Every mode adds the same keys to `info`, so runs trained on different rewards can be measured
on one scale:
    info["original_reward"]   PenGym's reward for the step
    info["redundant"]         the action did not change what the agent knows about the hosts
    info["noisy"]             the action was a failed attack

Usage:
    env = make_env("tiny", seed=0, reward="shaped")   # make_env adds this wrapper
"""

import gymnasium as gym
import numpy as np

MODES = ("sparse", "default", "shaped")
REDUNDANT_PENALTY = 1.0
NOISY_PENALTY = 3.0


class RewardWrapper(gym.Wrapper):
    """Replaces PenGym's reward with the reward of `mode`. Wraps a MemoryWrapper.

    An action is:
      - redundant when the agent's knowledge of the hosts (the MemoryWrapper grid without its
        last row) is the same after it as before it. Same definition as scripts/evaluate.py.
      - noisy when it is a failed exploit (for any reason: target not reachable, firewall
        blocked, no foothold, or target not vulnerable), or a failed privilege escalation on a
        host where the agent already has a shell. A privilege escalation on a host without a
        shell is a wasted turn, not an attack, so it only counts as redundant. Failed scans are
        not noisy either: a scan is reconnaissance, not an attack. A scan fails when the target
        isn't discovered or reachable yet, when no compromised host can reach the target's
        subnet, or, for a subnet scan, when the agent has no shell on the host it scans from.
        That is also a wasted turn, so it only counts as redundant.

    Shaped gives at most one penalty per action: noisy_penalty if it is noisy, otherwise
    redundant_penalty if it is redundant. A failed action reveals nothing (NASim returns an empty
    observation), so every noisy action is also redundant, and adding both penalties would
    quietly turn the noisy penalty into noisy + redundant.
    """

    def __init__(
        self,
        env,
        mode="default",
        redundant_penalty=REDUNDANT_PENALTY,
        noisy_penalty=NOISY_PENALTY,
    ):
        super().__init__(env)
        if mode not in MODES:
            raise ValueError(f"Unknown reward mode {mode!r}, expected one of {', '.join(MODES)}")
        self.mode = mode
        self.redundant_penalty = redundant_penalty
        self.noisy_penalty = noisy_penalty

    @property
    def knowledge(self):
        """The MemoryWrapper's knowledge grid. Gymnasium wrappers don't pass attributes on."""
        return self.env.knowledge

    def step(self, action):
        sim = self.env.unwrapped
        act = sim.action_space.get_action(action)
        # NASim stores this as a float in the state vector
        had_shell = bool(sim.current_state.host_compromised(act.target))
        known_before = self.knowledge[:-1].copy()

        obs, reward, done, truncated, info = self.env.step(action)
        reward = float(reward)  # NASim gives an int when the host value and cost are ints

        failed = not info["success"]
        info["original_reward"] = reward
        info["redundant"] = bool(np.array_equal(self.knowledge[:-1], known_before))
        info["noisy"] = failed and (
            act.is_exploit() or (act.is_privilege_escalation() and had_shell)
        )
        return obs, self.mode_reward(reward, info), done, truncated, info

    def mode_reward(self, original, info):
        """This step's reward in the wrapper's mode, given PenGym's reward and the step's info."""
        if self.mode == "sparse":
            # PenGym's reward is value - cost, so the value alone drops the per-action cost.
            # Assumes host_discovery_value is 0, as in all our scenarios and the #33 networks:
            # NASim also puts a subnet scan's discovery reward in info["value"], so with a
            # non-zero value sparse would reward finding hosts too. NASim's generator defaults
            # it to 1.
            return float(info["value"])
        if self.mode == "shaped":
            if info["noisy"]:
                return original - self.noisy_penalty
            if info["redundant"]:
                return original - self.redundant_penalty
        return original
