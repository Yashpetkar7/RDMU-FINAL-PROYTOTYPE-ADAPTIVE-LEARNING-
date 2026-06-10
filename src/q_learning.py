"""
q_learning.py
=============
Tabular Q-learning implemented from scratch with NumPy (no RL libraries).

RDMU concepts
-------------
* REINFORCEMENT LEARNING POLICY -> encoded by the Q-table (state-action values).
* EXPLORATION vs EXPLOITATION   -> epsilon-greedy selection with exponential decay.
* SEQUENTIAL DECISION MAKING    -> the Bellman update bootstraps discounted future reward.
"""
from __future__ import annotations
import numpy as np

from .environment import N_STATES, N_ACTIONS, ACTIONS


class QLearningAgent:
    """A tabular Q-learning agent. Q has shape (n_states, n_actions)."""

    def __init__(self, n_states=N_STATES, n_actions=N_ACTIONS,
                 alpha=0.10, gamma=0.95,
                 epsilon=1.0, epsilon_min=0.05, epsilon_decay=0.995, seed=0):
        self.Q = np.zeros((n_states, n_actions), dtype=float)
        self.n_states = n_states
        self.n_actions = n_actions
        self.alpha = alpha               # learning rate
        self.gamma = gamma               # discount factor (sequential value)
        self.epsilon = epsilon           # exploration probability
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.rng = np.random.default_rng(seed)

    def choose_action(self, state: int, greedy: bool = False) -> int:
        # EXPLORATION: with prob. epsilon, try a random action
        if (not greedy) and (self.rng.random() < self.epsilon):
            return int(self.rng.integers(self.n_actions))
        # EXPLOITATION: best known action (random tie-break)
        q = self.Q[state]
        best = np.flatnonzero(q == q.max())
        return int(self.rng.choice(best))

    def update(self, s: int, a: int, r: float, s_next: int, done: bool):
        # Q(s,a) <- Q(s,a) + alpha * [ r + gamma * max_a' Q(s',a') - Q(s,a) ]
        td_target = r + (0.0 if done else self.gamma * self.Q[s_next].max())
        self.Q[s, a] += self.alpha * (td_target - self.Q[s, a])

    def decay(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


def train(env, agent, n_episodes: int = 600):
    """Run Q-learning; return a history dict for plotting the reward/epsilon curves."""
    history = {"episode_reward": [], "epsilon": [], "steps": []}
    for _ in range(n_episodes):
        s = env.reset()
        total, done = 0.0, False
        while not done:
            a = agent.choose_action(s)
            s2, r, done, _ = env.step(a)
            agent.update(s, a, r, s2, done)
            s, total = s2, total + r
        agent.decay()
        history["episode_reward"].append(total)
        history["epsilon"].append(agent.epsilon)
        history["steps"].append(env.steps)
    return history


def greedy_policy(agent) -> np.ndarray:
    """The learned deterministic policy: the best action for each state."""
    return np.argmax(agent.Q, axis=1)


def rollout_path(env, agent, mastery=None, start_concept=0, max_steps=30, seed=123):
    """Greedy roll-out of the policy producing a concrete recommended learning path."""
    env.rng = np.random.default_rng(seed)
    s = env.reset(mastery=mastery, start_concept=start_concept)
    path, done = [], False
    while (not done) and (len(path) < max_steps):
        a = agent.choose_action(s, greedy=True)
        s, r, done, info = env.step(a)
        path.append({
            "step": len(path) + 1,
            "action": info["action_name"],
            "concept": info["target_name"],
            "concept_id": info["target"],
            "gain": round(info["gain"], 3),
            "readiness": round(info["readiness"], 2),
            "reward": round(r, 2),
            "mastery_after": round(float(env.mastery[info["target"]]), 3),
            "mastery_snapshot": env.mastery.copy().tolist(),
        })
    return path
