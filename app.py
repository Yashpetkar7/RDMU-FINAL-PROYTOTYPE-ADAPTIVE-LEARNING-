"""
app.py
======
Adaptive Learning Path Recommender using Reinforcement Learning
RDMU Final Exam — Topic 3

A Streamlit dashboard that recommends personalised learning paths for students
under uncertainty using tabular Q-learning.

Run locally:   streamlit run app.py
"""
import numpy as np
import pandas as pd
import streamlit as st

from src import data
from src.environment import (LearningEnv, RewardWeights, ACTIONS, BAND_NAMES,
                             MASTER_THRESHOLD, expected_reward_matrix)
from src.q_learning import QLearningAgent, train, greedy_policy, rollout_path
from src.metrics import compute_metrics
from src import baselines, viz

# --------------------------------------------------------------------------- #
# Page config + light styling
# --------------------------------------------------------------------------- #
st.set_page_config(page_title="Adaptive Learning Path Recommender (RL)",
                   page_icon="🎓", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.6rem;}
.hero {background: linear-gradient(90deg,#4C9AFF 0%,#9C6ADE 100%);
       padding: 18px 24px; border-radius: 14px; color: white; margin-bottom: 8px;}
.hero h1 {color: white; margin: 0; font-size: 1.6rem;}
.hero p  {color: #f0f0ff; margin: 4px 0 0 0; font-size: 0.95rem;}
.chip {display:inline-block; background:#eef2ff; color:#3730a3; border-radius:20px;
       padding:4px 12px; margin:3px; font-size:0.82rem; font-weight:600;}
.note {background:#f6f8fa; border-left:4px solid #4C9AFF; padding:10px 14px;
       border-radius:6px; font-size:0.9rem;}
</style>
""", unsafe_allow_html=True)

RDMU_CONCEPTS = [
    "Uncertainty", "States", "Actions", "Rewards", "RL Policy",
    "Exploration vs Exploitation", "Sequential Decision Making", "Utility-Based Decision Making",
]

# --------------------------------------------------------------------------- #
# Cached compute
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner=False)
def get_engine(goal, study_hours, n_episodes, alpha, gamma, eps_decay,
               w_mastery, w_diff, w_prereq, w_goal, w_time, w_bonus):
    weights = RewardWeights(w_mastery, w_diff, w_prereq, w_goal, w_time, w_bonus)
    env = LearningEnv(goal=goal, study_hours=study_hours, weights=weights, seed=42)
    agent = QLearningAgent(alpha=alpha, gamma=gamma, epsilon_decay=eps_decay, seed=0)
    hist = train(env, agent, n_episodes=n_episodes)
    return {"agent": agent, "hist": hist,
            "env_kwargs": dict(goal=goal, study_hours=study_hours, weights=weights)}


@st.cache_data(show_spinner=False)
def get_reward_matrix(goal, w_tuple, n_samples=80):
    return expected_reward_matrix(goal, RewardWeights(*w_tuple), n_samples=n_samples)


def build_initial_mastery(skill, mastery_score):
    base = {"Beginner": 0.05, "Intermediate": 0.35, "Advanced": 0.60}[skill]
    level = max(base, mastery_score / 100.0)
    m = np.array([level * (1.0 - 0.10 * (data.DIFFICULTY[c] - 1))
                  for c in range(data.N_CONCEPTS)])
    return np.clip(m, 0.0, 1.0)


def start_concept_for(mastery):
    for c in range(data.N_CONCEPTS):
        if mastery[c] < MASTER_THRESHOLD:
            return c
    return 0


def recommend(engine, mastery, seed=7):
    """Greedy roll-out of the learned policy -> (path, final metrics)."""
    env = LearningEnv(**engine["env_kwargs"])
    path = rollout_path(env, engine["agent"], mastery=mastery,
                        start_concept=start_concept_for(mastery), seed=seed)
    return path, compute_metrics(env), env


# --------------------------------------------------------------------------- #
# Sidebar — student profile + RL settings (the USER INPUTS)
# --------------------------------------------------------------------------- #
st.sidebar.title("🎛️ Student Profile")
goal = st.sidebar.selectbox("🎯 Target Career Goal", list(data.CAREER_GOALS.keys()), index=0)
skill = st.sidebar.selectbox("📊 Current Skill Level", BAND_NAMES, index=0)
mastery_score = st.sidebar.slider("🧠 Current Mastery Score (%)", 0, 100, 10, 5)
pref_diff = st.sidebar.slider("⚙️ Preferred Difficulty (1=easy, 5=hard)", 1, 5, 3)
study_hours = st.sidebar.slider("⏱️ Available Study Hours", 20, 120, 70, 5)

with st.sidebar.expander("🔬 RL hyper-parameters & utility weights"):
    n_episodes = st.slider("Training episodes", 200, 1500, 600, 100)
    alpha = st.slider("Learning rate α", 0.01, 0.5, 0.10, 0.01)
    gamma = st.slider("Discount factor γ", 0.50, 0.99, 0.95, 0.01)
    eps_decay = st.slider("Epsilon decay", 0.980, 0.999, 0.995, 0.001, format="%.3f")
    st.caption("Reward = utility weights below")
    w_mastery = st.slider("Reward · Mastery gain", 1.0, 20.0, 10.0, 0.5)
    w_prereq = st.slider("Penalty · Prerequisite gap", 0.0, 10.0, 4.0, 0.5)
    w_goal = st.slider("Reward · Goal alignment", 0.0, 15.0, 5.0, 0.5)
    w_time = st.slider("Penalty · Time cost", 0.0, 5.0, 1.0, 0.5)
    w_bonus = st.slider("Bonus · Reaching goal", 0.0, 40.0, 20.0, 1.0)

w_diff = float(6 - pref_diff)   # preferred difficulty drives the difficulty penalty

mastery0 = build_initial_mastery(skill, mastery_score)
engine = get_engine(goal, study_hours, n_episodes, alpha, gamma, eps_decay,
                    w_mastery, w_diff, w_prereq, w_goal, w_time, w_bonus)
w_tuple = (w_mastery, w_diff, w_prereq, w_goal, w_time, w_bonus)

PAGES = ["🏠 Executive Dashboard", "🕸️ Concept Dependency Graph", "🧭 Learning Path Recommender",
         "🤖 RL Policy Engine", "📈 Mastery Progress", "🏆 Performance Metrics",
         "🧩 RDMU Concept Mapping", "🔭 Limitations & Future Scope"]
st.sidebar.markdown("---")
page = st.sidebar.radio("📑 Navigate", PAGES)

# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #
st.markdown(f"""<div class="hero">
<h1>🎓 Adaptive Learning Path Recommender using Reinforcement Learning</h1>
<p>RDMU Final — Topic 3 · Goal: <b>{goal}</b> · Skill: <b>{skill}</b> · Budget: <b>{study_hours} h</b></p>
</div>""", unsafe_allow_html=True)

# =========================================================================== #
# PAGE 1 — Executive Dashboard
# =========================================================================== #
if page == PAGES[0]:
    path, m, env = recommend(engine, mastery0)
    next_concept = path[0]["concept"] if path else "—"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("▶️ Recommended Next", next_concept)
    c2.metric("✅ Concepts Mastered", f"{m['concepts_mastered']} / {data.N_CONCEPTS}")
    c3.metric("😊 Projected Satisfaction", f"{m['student_satisfaction']:.0f}/100")
    c4.metric("⚡ Learning Efficiency", f"{m['learning_efficiency']:.3f}", help="mastery gained per study hour")

    st.markdown("#### What this prototype does")
    st.markdown(
        "<div class='note'>A Q-learning agent treats learning as a <b>sequential decision problem "
        "under uncertainty</b>. At each step it chooses what type of topic to study (easier / same / "
        "advanced / revise). Studying has a <b>stochastic</b> outcome, so the agent must balance "
        "<b>exploration and exploitation</b> to maximise a multi-objective <b>utility</b> (mastery, "
        "goal alignment, efficiency) while respecting prerequisites.</div>",
        unsafe_allow_html=True)

    st.markdown("#### 4+ Key RDMU concepts applied")
    st.markdown("".join(f"<span class='chip'>{c}</span>" for c in RDMU_CONCEPTS),
                unsafe_allow_html=True)

    st.markdown("#### Your current knowledge state")
    st.pyplot(viz.plot_concept_graph(mastery=mastery0,
                                     title="Current mastery across the curriculum"))

# =========================================================================== #
# PAGE 2 — Concept Dependency Graph
# =========================================================================== #
elif page == PAGES[1]:
    st.subheader("🕸️ Concept Dependency Graph")
    st.markdown("<div class='note'>This directed acyclic graph defines the <b>STATE space</b> "
                "of the MDP. A concept can only be learned efficiently once its prerequisites are "
                "mastered — violating this creates a <b>knowledge gap</b> (penalised in the reward).</div>",
                unsafe_allow_html=True)
    st.pyplot(viz.plot_concept_graph(mastery=mastery0))
    st.markdown("#### Curriculum (the synthetic dataset)")
    st.dataframe(data.concepts_dataframe(), use_container_width=True, hide_index=True)
    st.caption("Career-goal utility weights (used in the reward's goal-alignment term):")
    wdf = pd.DataFrame(data.CAREER_GOALS, index=data.CONCEPT_NAMES)
    st.dataframe(wdf, use_container_width=True)

# =========================================================================== #
# PAGE 3 — Learning Path Recommender
# =========================================================================== #
elif page == PAGES[2]:
    st.subheader("🧭 Personalised Learning Path")
    path, m, env = recommend(engine, mastery0)
    st.markdown("<div class='note'>The recommended path is a <b>greedy roll-out of the learned "
                "policy</b> from your current knowledge state. Change the sidebar inputs to watch "
                "the recommendation <b>adapt</b>.</div>", unsafe_allow_html=True)
    st.pyplot(viz.plot_path_flow(path))
    st.pyplot(viz.plot_concept_graph(mastery=np.array(path[-1]["mastery_snapshot"]),
                                     highlight_path=[p["concept_id"] for p in path],
                                     title="Path traced over the dependency graph"))
    st.markdown("#### Step-by-step plan")
    show = pd.DataFrame(path)[["step", "action", "concept", "readiness", "gain",
                               "mastery_after", "reward"]]
    st.dataframe(show, use_container_width=True, hide_index=True)
    cc1, cc2, cc3 = st.columns(3)
    cc1.metric("Concepts Mastered", f"{m['concepts_mastered']}/{data.N_CONCEPTS}")
    cc2.metric("Hours Used", f"{m['hours_used']:.0f}")
    cc3.metric("Satisfaction", f"{m['student_satisfaction']:.0f}/100")

# =========================================================================== #
# PAGE 4 — RL Policy Engine
# =========================================================================== #
elif page == PAGES[3]:
    st.subheader("🤖 Reinforcement Learning Policy Engine")
    agent, hist = engine["agent"], engine["hist"]
    st.markdown("<div class='note'>Tabular <b>Q-learning</b> built from scratch with NumPy. "
                "The agent learns a value <code>Q(state, action)</code> via the Bellman update, "
                "using <b>ε-greedy</b> exploration that decays over time.</div>",
                unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Learning curve** — reward rises as exploration (ε) decays")
        st.pyplot(viz.plot_reward_curve(hist))
    with c2:
        st.markdown("**Learned policy** — best action for each state")
        st.pyplot(viz.plot_policy(greedy_policy(agent)))

    c3, c4 = st.columns(2)
    with c3:
        st.markdown("**Q-table** — learned state-action values")
        st.pyplot(viz.plot_q_table(agent.Q))
    with c4:
        st.markdown("**Expected reward matrix** — E[reward | state, action]")
        st.pyplot(viz.plot_reward_matrix(get_reward_matrix(goal, w_tuple)))

# =========================================================================== #
# PAGE 5 — Mastery Progress
# =========================================================================== #
elif page == PAGES[4]:
    st.subheader("📈 Mastery Progress Dashboard")
    path, m, env = recommend(engine, mastery0)
    st.pyplot(viz.plot_mastery_progression(path))
    st.markdown("#### Before vs after the recommended path")
    bdf = pd.DataFrame({"Initial": mastery0, "Final": env.mastery},
                       index=data.CONCEPT_NAMES)
    st.bar_chart(bdf)
    st.dataframe(bdf.round(3), use_container_width=True)

# =========================================================================== #
# PAGE 6 — Performance Metrics
# =========================================================================== #
elif page == PAGES[5]:
    st.subheader("🏆 Performance Metrics & Strategy Comparison")
    with st.spinner("Evaluating strategies over many stochastic runs..."):
        res = baselines.evaluate_all(engine["env_kwargs"], engine["agent"],
                                     mastery=mastery0, n_runs=30)
    df = pd.DataFrame(res).T[["total_reward", "mastery_rate", "learning_efficiency",
                              "student_satisfaction", "hours_used"]]
    st.markdown("<div class='note'>The RL policy is compared against three baselines. "
                "It is learned from scratch — it is <b>never told the prerequisite graph</b> — yet "
                "it dominates the naive strategies.</div>", unsafe_allow_html=True)
    st.dataframe(df.round(3), use_container_width=True)

    metric_map = {"Student Satisfaction": "student_satisfaction",
                  "Total Reward": "total_reward", "Mastery Rate": "mastery_rate",
                  "Learning Efficiency": "learning_efficiency"}
    choice = st.selectbox("Compare on", list(metric_map.keys()))
    st.pyplot(viz.plot_strategy_comparison(res, metric_map[choice], choice))

    st.markdown("#### Sensitivity analysis — efficiency vs. study-hour budget")
    hours_grid = [30, 45, 60, 75, 90, 105]
    sat, mast = [], []
    for h in hours_grid:
        kw = dict(engine["env_kwargs"]); kw["study_hours"] = h
        r = baselines.run_rl(kw, engine["agent"], mastery=mastery0, seed=11)
        sat.append(r["student_satisfaction"]); mast.append(r["mastery_rate"] * 100)
    st.pyplot(viz.plot_sensitivity(hours_grid,
              {"Satisfaction": sat, "Mastery rate (%)": mast},
              "Available study hours", "Sensitivity: outcomes vs. study budget"))

# =========================================================================== #
# PAGE 7 — RDMU Concept Mapping
# =========================================================================== #
elif page == PAGES[6]:
    st.subheader("🧩 RDMU Concept Mapping")
    st.markdown("Exactly where each course concept is applied in the prototype:")
    mapping = [
        ("Uncertainty", "Studying yields a *stochastic* mastery gain; variance grows when prerequisites are weak.", "environment.py · study_concept()"),
        ("States", "(current concept × mastery band) → 18 discrete states.", "environment.py · state()"),
        ("Actions", "Study Easier / Same-Level / Advanced / Revise.", "environment.py · ACTIONS"),
        ("Rewards", "Mastery gain, minus prerequisite & difficulty penalties, plus goal bonus.", "environment.py · study_concept()"),
        ("RL Policy", "Learned Q-table → best action per state.", "q_learning.py · greedy_policy()"),
        ("Exploration vs Exploitation", "ε-greedy action selection with exponential decay.", "q_learning.py · choose_action()"),
        ("Sequential Decision Making", "Bellman update bootstraps discounted future reward (γ).", "q_learning.py · update()"),
        ("Utility-Based Decision Making", "Reward is a weighted multi-objective utility function (sliders).", "environment.py · RewardWeights"),
    ]
    st.table(pd.DataFrame(mapping, columns=["RDMU Concept", "How it is applied", "Where (code)"]))

# =========================================================================== #
# PAGE 8 — Limitations & Future Scope
# =========================================================================== #
elif page == PAGES[7]:
    st.subheader("🔭 Limitations & Future Scope")
    st.markdown("""
**Limitations**
- **State aggregation / partial observability:** the 18-state discretisation hides the full
  per-concept mastery vector, so the policy reasons about *typical* situations.
- **Synthetic learning dynamics:** mastery gains are modelled, not measured from real learners.
- **Tabular method:** scales to small curricula; large graphs need function approximation.
- **Strong prerequisite heuristic:** an oracle that knows the graph can match the learned policy.

**Future Scope**
- **Deep Q-Network (DQN):** replace the Q-table with a neural network to handle a continuous
  knowledge-vector state (the "deep learning" extension).
- **Real learner data:** calibrate transition probabilities from LMS / assessment logs.
- **Knowledge tracing:** integrate Bayesian Knowledge Tracing for better mastery estimates.
- **Multi-objective RL:** expose the efficiency–coverage–satisfaction trade-off as a Pareto front.
- **Cold-start personalisation:** infer the initial knowledge state from a short diagnostic quiz.
""")

st.sidebar.markdown("---")
st.sidebar.caption("RDMU Final · Topic 3 · Q-learning · NumPy + Streamlit + matplotlib")
