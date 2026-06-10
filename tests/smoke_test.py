"""
smoke_test.py — quick correctness & sanity check for the RL engine.

Run from the project root:   python tests/smoke_test.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from src import data
from src.environment import (LearningEnv, RewardWeights, ACTIONS, N_STATES,
                             decode_state, BAND_NAMES, expected_reward_matrix)
from src.q_learning import QLearningAgent, train, greedy_policy, rollout_path
from src import baselines


def main():
    print("=== CURRICULUM ===")
    print(data.concepts_dataframe().to_string(index=False))

    goal = "ML Engineer"
    weights = RewardWeights()
    env = LearningEnv(goal=goal, study_hours=70, weights=weights, seed=42)
    agent = QLearningAgent(seed=0)

    print("\n=== TRAIN Q-LEARNING ===")
    hist = train(env, agent, n_episodes=1000)
    r = np.array(hist["episode_reward"])
    first, last = r[:50].mean(), r[-50:].mean()
    print(f"episodes={len(r)}  avg_reward_first50={first:.2f}  avg_reward_last50={last:.2f}")
    assert last > first, "Q-learning did not improve over training!"

    print("\n=== LEARNED POLICY (state -> action) ===")
    pol = greedy_policy(agent)
    for s in range(N_STATES):
        c, b = decode_state(s)
        print(f"  {data.CONCEPT_NAMES[c]:<16} [{BAND_NAMES[b]:<12}] -> {ACTIONS[pol[s]]}")

    print("\n=== RECOMMENDED PATH (fresh beginner) ===")
    path = rollout_path(env, agent, mastery=np.zeros(data.N_CONCEPTS), start_concept=0, seed=7)
    for p in path:
        print(f"  step {p['step']:>2}: {p['action']:<16} -> {p['concept']:<16} "
              f"(gain {p['gain']}, readiness {p['readiness']}, "
              f"mastery_after {p['mastery_after']}, reward {p['reward']})")

    print("\n=== STRATEGY COMPARISON (avg over 30 stochastic runs) ===")
    env_kwargs = dict(goal=goal, study_hours=70, weights=weights)
    res = baselines.evaluate_all(env_kwargs, agent, mastery=np.zeros(data.N_CONCEPTS), n_runs=30)
    cols = ["total_reward", "mastery_rate", "learning_efficiency", "student_satisfaction", "hours_used"]
    print(f"{'strategy':<20}" + "".join(f"{c:>22}" for c in cols))
    for name, m in res.items():
        print(f"{name:<20}" + "".join(f"{m[c]:>22}" for c in cols))

    print("\n=== EXPECTED REWARD MATRIX ===")
    R = expected_reward_matrix(goal, weights, n_samples=40)
    print("shape:", R.shape, " min:", round(R.min(), 2), " max:", round(R.max(), 2))

    print("\nSMOKE TEST PASSED")


if __name__ == "__main__":
    main()
