"""
build_notebook.py — assemble a self-contained Colab notebook from the tested src
modules (using %%writefile cells), so the Colab link runs standalone.

    python build_notebook.py
"""
import os
import json

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "src")
OUT = os.path.join(ROOT, "notebook", "RDMU_Topic3_Adaptive_Learning_Path_RL.ipynb")
os.makedirs(os.path.dirname(OUT), exist_ok=True)


def load(name):
    with open(os.path.join(SRC, name), "r", encoding="utf-8") as f:
        txt = f.read()
    # flatten relative imports for a top-level Colab environment
    txt = txt.replace("from . import data", "import data")
    txt = txt.replace("from .environment", "from environment")
    txt = txt.replace("from .q_learning", "from q_learning")
    txt = txt.replace("from .metrics", "from metrics")
    txt = txt.replace("from .baselines", "from baselines")
    # let figures render inline in Colab (drop the Agg backend)
    txt = txt.replace('matplotlib.use("Agg")                       # safe, non-interactive backend\n', "")
    txt = txt.replace('matplotlib.use("Agg")\n', "")
    return txt


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": text}


def writefile(fname):
    return code(f"%%writefile {fname}\n" + load(fname))


cells = []

cells.append(md(
"""# 🎓 Adaptive Learning Path Recommender using Reinforcement Learning
### Reasoning & Decision Making under Uncertainty (RDMU) — Final Exam · Topic 3

This notebook recommends **personalised learning paths** for students under uncertainty
using **tabular Q-learning** built from scratch with NumPy.

**RDMU concepts applied (≥4 required, 8 here):** Uncertainty · States · Actions · Rewards ·
RL Policy · Exploration vs Exploitation · Sequential Decision Making · Utility-Based Decision Making.

> **Run order:** `Runtime ▸ Run all`. The cells below first recreate the engine modules,
> then train the agent and display every result. A polished interactive **Streamlit dashboard**
> accompanies this notebook.
"""))

cells.append(code("# All libraries below are pre-installed in Google Colab.\n"
                  "# (uncomment if running elsewhere)\n"
                  "# !pip -q install numpy pandas matplotlib networkx\n"
                  "import numpy, pandas, matplotlib, networkx\n"
                  "print('libraries ready')"))

cells.append(md("## 1 · Engine modules\nEach cell writes one module to the Colab filesystem."))
for fname in ["data.py", "environment.py", "metrics.py", "q_learning.py", "baselines.py", "viz.py"]:
    cells.append(writefile(fname))

cells.append(md("## 2 · Curriculum (the synthetic dataset) & dependency graph"))
cells.append(code(
"""%matplotlib inline
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
import data, viz
from environment import LearningEnv, RewardWeights, expected_reward_matrix
from q_learning import QLearningAgent, train, greedy_policy, rollout_path
import baselines

print(data.concepts_dataframe().to_string(index=False))
display(viz.plot_concept_graph(title="Concept Dependency Graph (MDP state topology)"))"""))

cells.append(md("## 3 · Train the Q-learning agent\n"
                "States = (concept × mastery band), Actions = 4 study choices, "
                "Reward = multi-objective utility, transitions are **stochastic** (uncertainty)."))
cells.append(code(
"""goal = "ML Engineer"
weights = RewardWeights()
env = LearningEnv(goal=goal, study_hours=70, weights=weights, seed=42)
agent = QLearningAgent(seed=0)
hist = train(env, agent, n_episodes=800)
print("avg reward  first 50 episodes: %.2f" % np.mean(hist['episode_reward'][:50]))
print("avg reward  last 50 episodes : %.2f" % np.mean(hist['episode_reward'][-50:]))
display(viz.plot_reward_curve(hist))"""))

cells.append(md("## 4 · Learned policy, Q-table & expected reward matrix"))
cells.append(code(
"""display(viz.plot_policy(greedy_policy(agent)))
display(viz.plot_q_table(agent.Q))
display(viz.plot_reward_matrix(expected_reward_matrix(goal, weights, n_samples=60)))"""))

cells.append(md("## 5 · Recommended learning path & mastery progression"))
cells.append(code(
"""mastery0 = np.full(data.N_CONCEPTS, 0.03)
path = rollout_path(env, agent, mastery=mastery0, start_concept=0, seed=7)
display(pd.DataFrame(path)[["step","action","concept","readiness","gain","mastery_after","reward"]])
display(viz.plot_path_flow(path))
ids = [p["concept_id"] for p in path]
final = np.array(path[-1]["mastery_snapshot"])
display(viz.plot_concept_graph(mastery=final, highlight_path=ids,
                               title="Recommended Path over the Dependency Graph"))
display(viz.plot_mastery_progression(path))"""))

cells.append(md("## 6 · Performance — RL vs. baselines\n"
                "The RL agent is **never told the prerequisite graph**, yet it beats the naive "
                "strategies decisively."))
cells.append(code(
"""res = baselines.evaluate_all(dict(goal=goal, study_hours=70, weights=weights),
                             agent, mastery=mastery0, n_runs=40)
df = pd.DataFrame(res).T[["total_reward","mastery_rate","learning_efficiency",
                          "student_satisfaction","hours_used"]].round(3)
display(df)
display(viz.plot_strategy_comparison(res, "student_satisfaction", "Student Satisfaction"))
display(viz.plot_strategy_comparison(res, "total_reward", "Total Reward"))"""))

cells.append(md(
"""## 7 · RDMU concept mapping

| RDMU concept | Where it is applied |
|---|---|
| **Uncertainty** | Stochastic mastery gain; variance grows when prerequisites are weak |
| **States** | (current concept × mastery band) → 18 discrete states |
| **Actions** | Study Easier / Same-Level / Advanced / Revise |
| **Rewards** | Mastery gain − prerequisite & difficulty penalties + goal bonus |
| **RL Policy** | Learned Q-table → best action per state |
| **Exploration vs Exploitation** | ε-greedy selection with exponential decay |
| **Sequential Decision Making** | Bellman update discounts future reward (γ) |
| **Utility-Based Decision Making** | Reward is a weighted multi-objective utility function |

**Limitations:** state aggregation, synthetic dynamics, tabular scaling.
**Future scope:** Deep Q-Network, real LMS data, Bayesian Knowledge Tracing, multi-objective RL.
"""))

nb = {"cells": cells,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                   "language_info": {"name": "python"}, "colab": {"provenance": []}},
      "nbformat": 4, "nbformat_minor": 5}

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
print("notebook saved ->", OUT)
print("cells:", len(cells))
