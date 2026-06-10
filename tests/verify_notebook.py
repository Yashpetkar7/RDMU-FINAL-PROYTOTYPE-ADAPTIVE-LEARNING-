"""
verify_notebook.py — simulate the Colab run: write the flattened modules as flat
files (exactly like the %%writefile cells) and execute the full pipeline.
"""
import os
import sys
import tempfile
import subprocess

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")


def load(name):
    with open(os.path.join(SRC, name), "r", encoding="utf-8") as f:
        txt = f.read()
    txt = txt.replace("from . import data", "import data")
    txt = txt.replace("from .environment", "from environment")
    txt = txt.replace("from .q_learning", "from q_learning")
    txt = txt.replace("from .metrics", "from metrics")
    txt = txt.replace("from .baselines", "from baselines")
    txt = txt.replace('matplotlib.use("Agg")                       # safe, non-interactive backend\n', "")
    txt = txt.replace('matplotlib.use("Agg")\n', "")
    return txt


RUNNER = '''
import numpy as np
import matplotlib
matplotlib.use("Agg")
import data, viz
from environment import LearningEnv, RewardWeights, expected_reward_matrix
from q_learning import QLearningAgent, train, greedy_policy, rollout_path
import baselines

env = LearningEnv(goal="ML Engineer", study_hours=70, weights=RewardWeights(), seed=42)
agent = QLearningAgent(seed=0)
hist = train(env, agent, n_episodes=150)
m0 = np.full(data.N_CONCEPTS, 0.03)
path = rollout_path(env, agent, mastery=m0, start_concept=0, seed=7)
viz.plot_concept_graph(mastery=np.array(path[-1]["mastery_snapshot"]),
                       highlight_path=[p["concept_id"] for p in path])
viz.plot_reward_curve(hist); viz.plot_q_table(agent.Q); viz.plot_policy(greedy_policy(agent))
viz.plot_path_flow(path); viz.plot_mastery_progression(path)
res = baselines.evaluate_all(dict(goal="ML Engineer", study_hours=70, weights=RewardWeights()),
                             agent, mastery=m0, n_runs=10)
viz.plot_strategy_comparison(res, "student_satisfaction", "S")
expected_reward_matrix("ML Engineer", RewardWeights(), n_samples=10)
print("NOTEBOOK MODULES OK")
'''


def main():
    tmp = tempfile.mkdtemp(prefix="nbverify_")
    for fname in ["data.py", "environment.py", "metrics.py", "q_learning.py",
                  "baselines.py", "viz.py"]:
        with open(os.path.join(tmp, fname), "w", encoding="utf-8") as f:
            f.write(load(fname))
    with open(os.path.join(tmp, "_run.py"), "w", encoding="utf-8") as f:
        f.write(RUNNER)
    r = subprocess.run([sys.executable, "_run.py"], cwd=tmp,
                       capture_output=True, text=True)
    print("STDOUT:", r.stdout.strip())
    if r.returncode != 0:
        print("STDERR:", r.stderr.strip())
        raise SystemExit("NOTEBOOK VERIFY FAILED")
    print("NOTEBOOK VERIFY PASSED")


if __name__ == "__main__":
    main()
