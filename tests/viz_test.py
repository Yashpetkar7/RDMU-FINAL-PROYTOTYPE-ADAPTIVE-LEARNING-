"""viz_test.py — render every figure once to catch plotting errors early."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from src import data
from src.environment import LearningEnv, RewardWeights, expected_reward_matrix
from src.q_learning import QLearningAgent, train, greedy_policy, rollout_path
from src import baselines, viz

OUT = os.path.join(os.path.dirname(__file__), "_figs")
os.makedirs(OUT, exist_ok=True)


def main():
    goal = "ML Engineer"
    weights = RewardWeights()
    env = LearningEnv(goal=goal, study_hours=70, weights=weights, seed=42)
    agent = QLearningAgent(seed=0)
    hist = train(env, agent, n_episodes=400)
    policy = greedy_policy(agent)
    path = rollout_path(env, agent, mastery=np.zeros(data.N_CONCEPTS), start_concept=0, seed=7)
    res = baselines.evaluate_all(dict(goal=goal, study_hours=70, weights=weights),
                                 agent, mastery=np.zeros(data.N_CONCEPTS), n_runs=10)
    R = expected_reward_matrix(goal, weights, n_samples=20)
    last_mastery = np.array(path[-1]["mastery_snapshot"])
    path_ids = [p["concept_id"] for p in path]

    figs = {
        "graph": viz.plot_concept_graph(mastery=last_mastery, highlight_path=path_ids),
        "reward_curve": viz.plot_reward_curve(hist),
        "q_table": viz.plot_q_table(agent.Q),
        "reward_matrix": viz.plot_reward_matrix(R),
        "policy": viz.plot_policy(policy),
        "progression": viz.plot_mastery_progression(path),
        "path_flow": viz.plot_path_flow(path),
        "comparison": viz.plot_strategy_comparison(res, "student_satisfaction", "Student Satisfaction"),
        "sensitivity": viz.plot_sensitivity([0.1, 0.3, 0.5], {"A": [1, 2, 3], "B": [3, 2, 1]},
                                            "x", "Sensitivity demo"),
    }
    for name, fig in figs.items():
        fig.savefig(os.path.join(OUT, f"{name}.png"), dpi=90, bbox_inches="tight")
        print(f"  rendered {name}.png")
    print("VIZ TEST PASSED — all figures rendered")


if __name__ == "__main__":
    main()
