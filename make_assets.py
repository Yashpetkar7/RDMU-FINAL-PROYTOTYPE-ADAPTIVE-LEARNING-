"""
make_assets.py — generate the dataset CSV and all PPT/report figures.

    python make_assets.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from src import data
from src.environment import LearningEnv, RewardWeights, expected_reward_matrix
from src.q_learning import QLearningAgent, train, greedy_policy, rollout_path
from src import baselines, viz

ROOT = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(ROOT, "ppt", "assets")
os.makedirs(ASSETS, exist_ok=True)


def save(fig, name, dpi=140):
    fig.savefig(os.path.join(ASSETS, name), dpi=dpi, bbox_inches="tight")
    print("  saved", name)


def main():
    # 1) dataset artifact
    csv_path = data.save_concepts_csv(os.path.join(ROOT, "data", "concepts.csv"))
    print("dataset ->", csv_path)

    # 2) train
    goal = "ML Engineer"
    weights = RewardWeights()
    env = LearningEnv(goal=goal, study_hours=70, weights=weights, seed=42)
    agent = QLearningAgent(seed=0)
    hist = train(env, agent, n_episodes=800)
    policy = greedy_policy(agent)

    mastery0 = np.full(data.N_CONCEPTS, 0.03)
    path = rollout_path(env, agent, mastery=mastery0, start_concept=0, seed=7)
    res = baselines.evaluate_all(dict(goal=goal, study_hours=70, weights=weights),
                                 agent, mastery=mastery0, n_runs=40)
    R = expected_reward_matrix(goal, weights, n_samples=80)
    path_ids = [p["concept_id"] for p in path]
    final_mastery = np.array(path[-1]["mastery_snapshot"])

    # 3) figures
    save(viz.plot_concept_graph(), "graph_plain.png")
    save(viz.plot_concept_graph(mastery=final_mastery, highlight_path=path_ids,
                                title="Recommended Path over the Dependency Graph"), "graph_path.png")
    save(viz.plot_reward_curve(hist), "reward_curve.png")
    save(viz.plot_q_table(agent.Q), "q_table.png")
    save(viz.plot_reward_matrix(R), "reward_matrix.png")
    save(viz.plot_policy(policy), "policy.png")
    save(viz.plot_mastery_progression(path), "progression.png")
    save(viz.plot_path_flow(path), "path_flow.png")
    save(viz.plot_strategy_comparison(res, "student_satisfaction", "Student Satisfaction"), "cmp_satisfaction.png")
    save(viz.plot_strategy_comparison(res, "total_reward", "Total Reward"), "cmp_reward.png")
    save(viz.plot_strategy_comparison(res, "mastery_rate", "Mastery Rate"), "cmp_mastery.png")

    hours_grid = [30, 45, 60, 75, 90, 105]
    sat, mast = [], []
    for h in hours_grid:
        r = baselines.run_rl(dict(goal=goal, study_hours=h, weights=weights),
                             agent, mastery=mastery0, seed=11)
        sat.append(r["student_satisfaction"]); mast.append(r["mastery_rate"] * 100)
    save(viz.plot_sensitivity(hours_grid, {"Satisfaction": sat, "Mastery rate (%)": mast},
                              "Available study hours", "Sensitivity: Outcomes vs. Study Budget"),
         "sensitivity.png")

    # 4) comparison table -> csv for the PPT/README
    import pandas as pd
    df = pd.DataFrame(res).T[["total_reward", "mastery_rate", "learning_efficiency",
                              "student_satisfaction", "hours_used"]].round(3)
    df.to_csv(os.path.join(ASSETS, "comparison.csv"))
    print(df)
    print("\nASSETS BUILT")


if __name__ == "__main__":
    main()
