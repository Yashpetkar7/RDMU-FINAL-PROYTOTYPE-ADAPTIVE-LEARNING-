"""
baselines.py
============
Non-RL strategies used to demonstrate the *value* of the learned policy.

* RL (Q-learning)   -> the trained agent's greedy policy.
* Prerequisite-Only -> follows a fixed topological order, respecting prerequisites.
* Greedy-Difficulty -> always reaches for the hardest available topic.
* Random            -> picks actions uniformly at random.

All strategies run inside the SAME stochastic environment, so the comparison is fair.
"""
from __future__ import annotations
import numpy as np

from . import data
from .environment import LearningEnv
from .metrics import compute_metrics


def _summarise(env, total_reward):
    m = compute_metrics(env)
    m["total_reward"] = round(float(total_reward), 2)
    return m


def run_rl(env_kwargs, agent, mastery=None, seed=0):
    env = LearningEnv(**env_kwargs)
    env.rng = np.random.default_rng(seed)
    s = env.reset(mastery=mastery)
    total = 0.0
    while not env.done:
        a = agent.choose_action(s, greedy=True)
        s, r, _, _ = env.step(a)
        total += r
    return _summarise(env, total)


def run_random(env_kwargs, mastery=None, seed=0):
    env = LearningEnv(**env_kwargs)
    env.rng = np.random.default_rng(seed)
    env.reset(mastery=mastery)
    chooser = np.random.default_rng(seed + 7)
    total = 0.0
    while not env.done:
        _, r, _, _ = env.step(int(chooser.integers(4)))
        total += r
    return _summarise(env, total)


def run_greedy_difficulty(env_kwargs, mastery=None, seed=0):
    env = LearningEnv(**env_kwargs)
    env.rng = np.random.default_rng(seed)
    env.reset(mastery=mastery)
    total = 0.0
    while not env.done:
        _, r, _, _ = env.step(2)                # always "Study Advanced"
        total += r
    return _summarise(env, total)


def run_prerequisite_only(env_kwargs, mastery=None, seed=0):
    env = LearningEnv(**env_kwargs)
    env.rng = np.random.default_rng(seed)
    env.reset(mastery=mastery)
    order = sorted(range(data.N_CONCEPTS), key=lambda c: (data.DIFFICULTY[c], c))
    total = 0.0
    while not env.done:
        target = None
        for c in order:                          # first unmastered concept whose prereqs are met
            if env.mastery[c] < 0.7 and env._readiness(c) >= 0.95:
                target = c
                break
        if target is None:
            target = int(np.argmin(env.mastery))
        r, _ = env.study_concept(target, is_revise=False)
        total += r
    return _summarise(env, total)


def evaluate_all(env_kwargs, agent, mastery=None, n_runs=30, base_seed=100):
    """Average each strategy over many stochastic runs for a fair comparison."""
    strategies = {
        "RL (Q-learning)":   lambda sd: run_rl(env_kwargs, agent, mastery, sd),
        "Prerequisite-Only": lambda sd: run_prerequisite_only(env_kwargs, mastery, sd),
        "Greedy-Difficulty": lambda sd: run_greedy_difficulty(env_kwargs, mastery, sd),
        "Random":            lambda sd: run_random(env_kwargs, mastery, sd),
    }
    results = {}
    for name, fn in strategies.items():
        runs = [fn(base_seed + i) for i in range(n_runs)]
        keys = runs[0].keys()
        results[name] = {k: round(float(np.mean([r[k] for r in runs])), 3) for k in keys}
    return results
