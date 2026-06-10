# 🎓 Adaptive Learning Path Recommender using Reinforcement Learning

> **RDMU Final Exam — Topic 3** · *Reasoning & Decision Making under Uncertainty* (MAIB DSC 103)

An interactive **Streamlit** dashboard that recommends **personalised learning paths** for
students under uncertainty using **tabular Q-learning** built from scratch with NumPy.

🔗 **Live app:** _paste your Streamlit Cloud link here after deploying_
📓 **Colab notebook:** `notebook/RDMU_Topic3_Adaptive_Learning_Path_RL.ipynb`

---

## 🧩 RDMU concepts applied (minimum 4 required — **8 applied**)

| Concept | Where it is applied |
|---|---|
| **Uncertainty** | Studying yields a *stochastic* mastery gain; variance grows when prerequisites are weak |
| **States** | `(current concept × mastery band)` → 18 discrete states |
| **Actions** | Study Easier / Same-Level / Advanced / Revise |
| **Rewards** | Mastery gain − prerequisite & difficulty penalties + goal bonus |
| **RL Policy** | Learned Q-table → best action per state |
| **Exploration vs Exploitation** | ε-greedy selection with exponential decay |
| **Sequential Decision Making** | Bellman update discounts future reward (γ) |
| **Utility-Based Decision Making** | Reward is a weighted, multi-objective utility function |

---

## 📊 Dashboard pages

1. **Executive Dashboard** — KPIs & summary
2. **Concept Dependency Graph** — the MDP state topology
3. **Learning Path Recommender** — personalised, adaptive path
4. **RL Policy Engine** — reward curve, Q-table, policy, reward matrix
5. **Mastery Progress** — progression & before/after
6. **Performance Metrics** — RL vs. baselines + sensitivity analysis
7. **RDMU Concept Mapping** — concept → code
8. **Limitations & Future Scope**

---

## ▶️ Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Open the URL shown (usually <http://localhost:8501>).

## 📓 Run in Google Colab

Upload `notebook/RDMU_Topic3_Adaptive_Learning_Path_RL.ipynb` to Colab and choose
**Runtime ▸ Run all**. It is self-contained (recreates the engine via `%%writefile` cells).

---

## ☁️ Deploy to Streamlit Community Cloud (free, public link)

1. Push this folder to a **public GitHub repo**:
   ```bash
   git init
   git add .
   git commit -m "Adaptive Learning Path Recommender (RDMU Topic 3)"
   git branch -M main
   git remote add origin https://github.com/<your-username>/adaptive-learning-path-rl.git
   git push -u origin main
   ```
2. Go to **<https://share.streamlit.io>** → sign in with GitHub.
3. **New app** → pick the repo, branch `main`, main file `app.py` → **Deploy**.
4. After ~2–3 min you get a permanent URL like `https://<name>.streamlit.app` — submit that.

---

## 🗂️ Project structure

```
adaptive-learning-path-rl/
├── app.py                  # Streamlit dashboard (8 pages)
├── src/
│   ├── data.py             # curriculum + dependency graph + career utilities
│   ├── environment.py      # the learning MDP (states, actions, stochastic reward)
│   ├── q_learning.py       # tabular Q-learning from scratch
│   ├── baselines.py        # Random / Greedy / Prerequisite-Only baselines
│   ├── metrics.py          # efficiency, mastery rate, satisfaction
│   └── viz.py              # all matplotlib + networkx figures
├── data/concepts.csv       # the synthetic dataset
├── notebook/...ipynb       # self-contained Colab notebook
├── ppt/...pptx             # 10-slide presentation
├── tests/                  # smoke / viz / app / notebook verification
├── requirements.txt
└── README.md
```

## ⚙️ How it works

Learning is modelled as a **Markov Decision Process**. A Q-learning agent repeatedly chooses
*what type of topic to study next*; studying has an **uncertain** outcome (you don't always
absorb the material). The agent learns — by trial and error, **without being told the
prerequisite graph** — a policy that maximises a multi-objective utility (mastery,
goal-alignment, efficiency) while respecting prerequisites. It is benchmarked against
Random, Greedy-Difficulty and Prerequisite-Only strategies.

## 🛠️ Tech stack

Python 3.11 · streamlit · numpy · pandas · matplotlib · networkx *(no GPU, no internet)*
