"""
environment.py
==============
The learning Markov Decision Process (MDP) the RL agent acts within.

This is where the core RDMU concepts are encoded:

* STATES            -> (current concept x mastery band) = 6 x 3 = 18 discrete states.
                       The band doubles as the abstract skill level
                       (Beginner / Intermediate / Advanced).
* ACTIONS           -> 4 pedagogical actions (Easier / Same-level / Advanced / Revise),
                       each resolved to a concrete concept via the dependency graph.
* UNCERTAINTY       -> studying yields a *stochastic* mastery gain; its variance grows
                       when prerequisites are weak (over-reaching is genuinely risky).
* REWARDS / UTILITY -> the reward is a weighted, multi-objective UTILITY function.
* SEQUENTIAL        -> an episode is a sequence of study sessions; future reward is
                       discounted by the Q-learning agent (Bellman bootstrapping).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from . import data

# --------------------------------------------------------------------------- #
# Discretisation of the continuous mastery score into 3 skill bands
# --------------------------------------------------------------------------- #
N_BANDS    = 3
BAND_EDGES = (0.40, 0.75)              # < 0.40 Beginner | < 0.75 Intermediate | else Advanced
BAND_NAMES = ["Beginner", "Intermediate", "Advanced"]
BAND_MID   = [0.20, 0.575, 0.875]      # representative mastery for each band

ACTIONS   = ["Study Easier", "Study Same-Level", "Study Advanced", "Revise"]
N_ACTIONS = len(ACTIONS)
N_STATES  = data.N_CONCEPTS * N_BANDS  # 18


def mastery_band(m: float) -> int:
    """Map a continuous mastery score in [0,1] to a discrete band index (0/1/2)."""
    if m < BAND_EDGES[0]:
        return 0
    if m < BAND_EDGES[1]:
        return 1
    return 2


def state_index(concept: int, band: int) -> int:
    return concept * N_BANDS + band


def decode_state(s: int):
    """Return (concept, band) for a state index."""
    return s // N_BANDS, s % N_BANDS


# --------------------------------------------------------------------------- #
# Learning-dynamics constants (the "physics" of how studying changes mastery)
# --------------------------------------------------------------------------- #
PREREQ_THRESHOLD = 0.60   # a prerequisite counts as "met" at/above this mastery
MASTER_THRESHOLD = 0.70   # a concept counts as "mastered" at/above this mastery
G_MAX            = 0.40   # maximum mastery gained in a single study session
SIGMA_BASE       = 0.14   # outcome uncertainty when completely unprepared
SIGMA_MIN        = 0.03   # irreducible outcome uncertainty
BASE_HOURS       = 1.5    # study hours per unit of difficulty per session
REVISE_DISCOUNT  = 0.5    # revising a known topic costs less time


@dataclass
class RewardWeights:
    """Weights of the multi-objective UTILITY function (exposed as dashboard sliders)."""
    mastery: float = 10.0     # reward for actual mastery gained
    difficulty: float = 3.0   # penalty for studying material too hard for current prep
    prereq: float = 4.0       # penalty for knowledge gaps (missing prerequisites)
    goal: float = 5.0         # reward for progress on career-goal-relevant concepts
    time: float = 1.0         # penalty for time spent (efficiency pressure)
    goal_bonus: float = 20.0  # terminal bonus for reaching the learning goal


@dataclass
class LearningEnv:
    goal: str = data.DEFAULT_GOAL
    study_hours: float = 70.0
    weights: RewardWeights = field(default_factory=RewardWeights)
    max_steps: int = 40
    seed: int = 42

    # ---------------------------------------------------------------- lifecycle
    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)
        self.cw = np.asarray(data.career_weights(self.goal), dtype=float)
        self.reset()

    def reset(self, mastery=None, start_concept: int = 0) -> int:
        if mastery is None:
            self.mastery = self.rng.uniform(0.0, 0.08, size=data.N_CONCEPTS)
        else:
            self.mastery = np.asarray(mastery, dtype=float).clip(0.0, 1.0)
        self.initial_mastery = self.mastery.copy()
        self.current = int(start_concept)
        self.hours_left = float(self.study_hours)
        self.steps = 0
        self.done = False
        self.cw = np.asarray(data.career_weights(self.goal), dtype=float)
        return self.state()

    # ------------------------------------------------------------------- state
    def state(self) -> int:
        return state_index(self.current, mastery_band(self.mastery[self.current]))

    def skill_level(self) -> str:
        """Overall skill level from mean mastery (the abstract 3-level view)."""
        return BAND_NAMES[mastery_band(float(self.mastery.mean()))]

    # ---------------------------------------------------------------- dynamics
    def _readiness(self, target: int) -> float:
        """Fraction of `target`'s prerequisites that are satisfied (0..1)."""
        prereqs = data.PREREQUISITES[target]
        if not prereqs:
            return 1.0
        vals = [min(self.mastery[p] / PREREQ_THRESHOLD, 1.0) for p in prereqs]
        return float(np.mean(vals))

    def _resolve_target(self, action: int) -> int:
        """Map an abstract action to a concrete concept via difficulty + the graph."""
        cur = self.current
        cur_diff = data.DIFFICULTY[cur]
        not_full = lambda c: self.mastery[c] < 1.0

        if action == 3:                                   # Revise current concept
            return cur
        if action == 0:                                   # Study an easier topic
            cands = [c for c in range(data.N_CONCEPTS)
                     if data.DIFFICULTY[c] < cur_diff and not_full(c)]
            if cands:
                cands.sort(key=lambda c: (-data.DIFFICULTY[c], self.mastery[c]))
                return cands[0]
            return cur
        if action == 1:                                   # Study a same-level topic
            cands = [c for c in range(data.N_CONCEPTS)
                     if data.DIFFICULTY[c] == cur_diff and not_full(c)]
            if cands:
                cands.sort(key=lambda c: self.mastery[c])
                return cands[0]
            return cur
        if action == 2:                                   # Study an advanced topic
            cands = [c for c in range(data.N_CONCEPTS)
                     if data.DIFFICULTY[c] > cur_diff and not_full(c)]
            if cands:
                cands.sort(key=lambda c: (data.DIFFICULTY[c], self.mastery[c]))
                return cands[0]
            return cur
        return cur

    def _goal_reached(self) -> bool:
        idx = [c for c in range(data.N_CONCEPTS) if self.cw[c] >= 0.8]
        if not idx:
            idx = list(range(data.N_CONCEPTS))
        return all(self.mastery[c] >= MASTER_THRESHOLD for c in idx)

    def study_concept(self, target: int, is_revise: bool = False):
        """Apply one (stochastic) study session on `target`; return (reward, info)."""
        readiness = self._readiness(target)
        headroom = max(0.0, 1.0 - self.mastery[target])

        # ---- UNCERTAINTY: stochastic mastery gain ------------------------- #
        mu = G_MAX * readiness * headroom
        sigma = SIGMA_MIN + SIGMA_BASE * (1.0 - readiness)
        gain = float(np.clip(self.rng.normal(mu, sigma), 0.0, headroom))
        self.mastery[target] = min(1.0, self.mastery[target] + gain)

        # ---- time cost ---------------------------------------------------- #
        diff = data.DIFFICULTY[target]
        session_hours = BASE_HOURS * diff * (REVISE_DISCOUNT if is_revise else 1.0)
        self.hours_left -= session_hours

        # ---- REWARD = multi-objective UTILITY ----------------------------- #
        mismatch = max(0.0, diff / 5.0 - readiness)        # too hard for current prep
        prereq_violation = 1.0 - readiness                 # knowledge gap
        time_norm = session_hours / (BASE_HOURS * 5.0)     # roughly [0, 1]

        r_learn  = self.weights.mastery * gain
        r_diff   = -self.weights.difficulty * mismatch
        r_prereq = -self.weights.prereq * prereq_violation
        r_goal   = self.weights.goal * self.cw[target] * gain
        r_time   = -self.weights.time * time_norm
        reward = r_learn + r_diff + r_prereq + r_goal + r_time

        # ---- bookkeeping & termination ------------------------------------ #
        self.current = target
        self.steps += 1
        goal_done = self._goal_reached()
        if goal_done:
            reward += self.weights.goal_bonus
        if self.hours_left <= 0.0 or self.steps >= self.max_steps or goal_done:
            self.done = True

        info = {
            "target": target,
            "target_name": data.CONCEPT_NAMES[target],
            "gain": gain,
            "readiness": readiness,
            "session_hours": session_hours,
            "reward": reward,
            "components": {
                "learn": r_learn, "difficulty": r_diff, "prereq": r_prereq,
                "goal": r_goal, "time": r_time,
                "goal_bonus": self.weights.goal_bonus if goal_done else 0.0,
            },
            "goal_done": goal_done,
        }
        return reward, info

    def step(self, action: int):
        """Take an abstract action; return (next_state, reward, done, info)."""
        target = self._resolve_target(action)
        reward, info = self.study_concept(target, is_revise=(action == 3))
        info["action"] = action
        info["action_name"] = ACTIONS[action]
        return self.state(), reward, self.done, info


def expected_reward_matrix(goal: str, weights: "RewardWeights" = None,
                           n_samples: int = 120, seed: int = 0) -> np.ndarray:
    """Estimate E[reward | state, action] for the 'Reward Matrix' visualisation."""
    weights = weights or RewardWeights()
    rng = np.random.default_rng(seed)
    matrix = np.zeros((N_STATES, N_ACTIONS))
    for s in range(N_STATES):
        concept, band = decode_state(s)
        for a in range(N_ACTIONS):
            acc = 0.0
            for _ in range(n_samples):
                env = LearningEnv(goal=goal, weights=weights,
                                  seed=int(rng.integers(1, 1_000_000)))
                m = np.full(data.N_CONCEPTS, 0.5)
                m[concept] = BAND_MID[band]
                env.reset(mastery=m, start_concept=concept)
                _, reward, _, _ = env.step(a)
                acc += reward
            matrix[s, a] = acc / n_samples
    return matrix
