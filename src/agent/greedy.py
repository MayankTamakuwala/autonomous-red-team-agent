"""One episode with no random moves, to judge the agent without disturbing training."""

import contextlib
import os
import random

import numpy as np


def greedy_episode(agent, env, max_steps, seed=None):
    """Play one episode with epsilon = 0 on a CommonView env.

    Training episodes include random moves, which can knock a looping agent out of its loop and
    hide the problem. With epsilon = 0, a looping agent stays stuck, so this shows how the agent
    really plays.

    Python's and NumPy's random states are saved first and put back afterwards (even if the
    episode fails), so playing this episode doesn't change anything training draws next.

    Args:
        agent: a DQNAgent created with host_wise=True.
        env: a CommonView env that is not being used for training right now.
        max_steps: stop after this many steps if the goal isn't reached.
        seed: passed to env.reset().

    Returns:
        (total PenGym reward, steps taken, whether the goal was reached)
    """
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        obs, _ = env.reset(seed=seed)
        total, steps, done = 0.0, 0, False
        with open(os.devnull, "w", encoding="utf-8") as devnull:
            while steps < max_steps and not done:
                action = agent.act(obs, 0.0, env.action_mask)
                with contextlib.redirect_stdout(devnull):  # PenGym prints a line per action
                    obs, reward, done, truncated, info = env.step(action)
                # PenGym's reward, whatever reward the agent learns from
                total += info.get("original_reward", reward)
                steps += 1
                if truncated:
                    break
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
    return total, steps, bool(done)
