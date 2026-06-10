"""
build_ppt.py — generate the 10-slide exam presentation with python-pptx.

    python build_ppt.py
Produces ppt/RDMU_Topic3_Adaptive_Learning_Path_RL.pptx
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

from src import data

ROOT = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(ROOT, "ppt", "assets")
os.makedirs(ASSETS, exist_ok=True)

# ---- palette --------------------------------------------------------------- #
def rgb(h): return RGBColor((h >> 16) & 255, (h >> 8) & 255, h & 255)
NAVY   = rgb(0x1E2761)
BLUE   = rgb(0x4C9AFF)
PURPLE = rgb(0x9C6ADE)
INK    = rgb(0x243042)
MUTED  = rgb(0x6B7280)
WHITE  = rgb(0xFFFFFF)
GREEN  = rgb(0x2EA37A)
CARD_B = rgb(0xEAF2FF)
CARD_P = rgb(0xF2ECFC)
ICE    = rgb(0xCADCFC)
HEAD_F = "Cambria"
BODY_F = "Calibri"

EW, EH = 13.333, 7.5     # slide size (inches)


# =========================================================================== #
# matplotlib diagrams
# =========================================================================== #
def _box(ax, x, y, w, h, text, fc, ec, tc="white", fs=11, bold=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                linewidth=1.6, edgecolor=ec, facecolor=fc, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=tc,
            fontsize=fs, fontweight="bold" if bold else "normal", zorder=3, wrap=True)


def make_architecture():
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.set_xlim(0, 10); ax.set_ylim(0, 5.2); ax.axis("off")
    layers = [
        ("PRESENTATION  ·  Streamlit dashboard (8 interactive pages)", "#4C9AFF"),
        ("VISUALISATION  ·  matplotlib + networkx   (viz.py)", "#6C8FE8"),
        ("RL CORE  ·  environment.py · q_learning.py · baselines.py · metrics.py", "#9C6ADE"),
        ("DATA  ·  concepts.csv · dependency graph · career-goal utilities (data.py)", "#7C5AC0"),
    ]
    y = 4.3
    for i, (txt, col) in enumerate(layers):
        _box(ax, 0.6, y, 8.8, 0.78, txt, col, col, fs=11.5)
        if i < len(layers) - 1:
            ax.annotate("", xy=(5.0, y), xytext=(5.0, y - 0.32),
                        arrowprops=dict(arrowstyle="-|>", color="#5b6470", lw=2))
        y -= 1.10
    ax.text(5.0, 0.15, "Data flows upward · User inputs flow downward",
            ha="center", fontsize=9.5, color="#5b6470", style="italic")
    fig.tight_layout()
    fig.savefig(os.path.join(ASSETS, "arch.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def make_flowchart():
    fig, ax = plt.subplots(figsize=(12.4, 3.4))
    ax.set_xlim(0, 12.4); ax.set_ylim(0, 3.4); ax.axis("off")
    steps = [
        ("User Inputs\n(goal, skill,\nhours, mastery)", "#4C9AFF"),
        ("Initial\nKnowledge\nState", "#5C86E6"),
        ("MDP Environment\n(stochastic\nmastery gains)", "#7C6FD8"),
        ("Q-Learning Agent\n(ε-greedy\nexploration)", "#9C6ADE"),
        ("Learned Policy\n→ Recommended\nPath", "#7C5AC0"),
        ("Streamlit\nDashboard &\nMetrics", "#2EA37A"),
    ]
    w, h, gap = 1.78, 1.5, 0.27
    x = 0.18
    centers = []
    for txt, col in steps:
        _box(ax, x, 1.5, w, h, txt, col, col, fs=9.2)
        centers.append(x + w / 2)
        x += w + gap
    for i in range(len(steps) - 1):
        x0 = 0.18 + (i + 1) * (w + gap) - gap
        ax.annotate("", xy=(x0 + gap, 2.25), xytext=(x0, 2.25),
                    arrowprops=dict(arrowstyle="-|>", color="#5b6470", lw=2.2))
    # feedback loop: environment <- agent (action) and agent <- environment (state,reward)
    ax.annotate("", xy=(centers[2], 1.42), xytext=(centers[3], 1.42),
                arrowprops=dict(arrowstyle="-|>", color="#d93025", lw=1.8,
                                connectionstyle="arc3,rad=0.45"))
    ax.text((centers[2] + centers[3]) / 2, 0.55, "action  /  state + reward  (RL loop)",
            ha="center", fontsize=8.5, color="#d93025", style="italic")
    fig.tight_layout()
    fig.savefig(os.path.join(ASSETS, "flow.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


# =========================================================================== #
# pptx helpers
# =========================================================================== #
ASPECT = {  # width / height of each saved figure
    "graph_plain": 1.77, "graph_path": 1.77, "reward_curve": 2.02, "q_table": 0.96,
    "reward_matrix": 0.96, "policy": 1.63, "progression": 1.93, "path_flow": 3.46,
    "cmp_satisfaction": 1.9, "cmp_reward": 1.9, "cmp_mastery": 1.9, "sensitivity": 1.9,
    "arch": 1.92, "flow": 3.65,
}


def blank(prs, bg=WHITE):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    r = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
    r.fill.solid(); r.fill.fore_color.rgb = bg; r.line.fill.background()
    r.shadow.inherit = False
    s.shapes._spTree.remove(r._element); s.shapes._spTree.insert(2, r._element)
    return s


def textbox(slide, l, t, w, h):
    tb = slide.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True
    tf.margin_left = 0; tf.margin_right = 0; tf.margin_top = 0; tf.margin_bottom = 0
    return tf


def set_para(p, text, size, color, bold=False, font=BODY_F, align=PP_ALIGN.LEFT,
             italic=False, after=6):
    p.alignment = align
    p.space_after = Pt(after)
    r = p.add_run(); r.text = text
    r.font.size = Pt(size); r.font.bold = bold; r.font.italic = italic
    r.font.name = font; r.font.color.rgb = color
    return r


def header(slide, num, title):
    c = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(0.5), Inches(0.42), Inches(0.62), Inches(0.62))
    c.fill.solid(); c.fill.fore_color.rgb = BLUE; c.line.fill.background(); c.shadow.inherit = False
    tf = c.text_frame; tf.word_wrap = False
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = str(num); r.font.size = Pt(22); r.font.bold = True
    r.font.name = HEAD_F; r.font.color.rgb = WHITE
    tf2 = textbox(slide, 1.28, 0.44, 11.4, 0.8)
    set_para(tf2.paragraphs[0], title, 31, INK, bold=True, font=HEAD_F, after=0)


def card(slide, l, t, w, h, fill):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(l), Inches(t), Inches(w), Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb = fill; sh.line.color.rgb = ICE
    sh.line.width = Pt(0.75); sh.shadow.inherit = False
    sh.adjustments[0] = 0.06
    return sh


def bullets(slide, l, t, w, h, items, size=15, color=INK, after=7):
    tf = textbox(slide, l, t, w, h)
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        bold = it.endswith("::")
        txt = it[:-2] if bold else it
        set_para(p, ("•  " if not bold else "") + txt, size,
                 INK if not bold else NAVY, bold=bold, after=after)


def image(slide, name, cx, top, max_w, max_h):
    asp = ASPECT[name]
    w = min(max_w, max_h * asp); hgt = w / asp
    path = os.path.join(ASSETS, name + ".png")
    slide.shapes.add_picture(path, Inches(cx - w / 2), Inches(top), width=Inches(w))
    return hgt


def caption(slide, text, l, t, w):
    tf = textbox(slide, l, t, w, 0.35)
    set_para(tf.paragraphs[0], text, 10.5, MUTED, italic=True, align=PP_ALIGN.CENTER, after=0)


# =========================================================================== #
# build
# =========================================================================== #
def build():
    make_architecture(); make_flowchart()
    cmp_df = pd.read_csv(os.path.join(ASSETS, "comparison.csv"), index_col=0)

    prs = Presentation()
    prs.slide_width = Inches(EW); prs.slide_height = Inches(EH)

    # ---- SLIDE 1 : Title + Requirement Understanding ---------------------- #
    s = blank(prs)
    hero = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, Inches(2.45))
    hero.fill.solid(); hero.fill.fore_color.rgb = NAVY; hero.line.fill.background(); hero.shadow.inherit = False
    tf = textbox(s, 0.7, 0.5, 12.0, 1.2)
    set_para(tf.paragraphs[0], "Adaptive Learning Path Recommender", 38, WHITE, bold=True, font=HEAD_F, after=2)
    set_para(tf.add_paragraph(), "using Reinforcement Learning", 30, ICE, bold=True, font=HEAD_F, after=0)
    tf = textbox(s, 0.72, 1.95, 12.0, 0.4)
    set_para(tf.paragraphs[0],
             "RDMU Final Exam · Topic 3   |   Name: ____________   ·   Roll No: ____________   ·   MAIB DSC 103",
             13, ICE, after=0)
    tf = textbox(s, 0.7, 2.8, 7.1, 0.5)
    set_para(tf.paragraphs[0], "Requirement Understanding", 22, NAVY, bold=True, font=HEAD_F, after=0)
    bullets(s, 0.72, 3.5, 7.1, 3.5, [
        "Build a working decision-making module that recommends personalised learning paths under uncertainty.",
        "Apply at least 4 core RDMU concepts (this prototype applies 8).",
        "Adapt to each student's skill level, career goal, study budget and current mastery.",
        "Deliver an interactive dashboard, an RL policy visualisation, and outcome metrics (efficiency, mastery, satisfaction).",
        "Ship as a runnable prototype: Streamlit app + Google Colab notebook.",
    ], size=14.5, after=9)
    image(s, "graph_plain", 10.55, 3.35, 5.0, 3.3)
    caption(s, "Concept curriculum modelled as a dependency graph", 8.1, 6.75, 5.0)

    # ---- SLIDE 2 : Problem Statement -------------------------------------- #
    s = blank(prs); header(s, 2, "Problem Statement & Objectives")
    card(s, 0.5, 1.4, 6.0, 5.4, CARD_B)
    tf = textbox(s, 0.85, 1.65, 5.35, 0.5)
    set_para(tf.paragraphs[0], "The Problem", 18, NAVY, bold=True, font=HEAD_F)
    bullets(s, 0.85, 2.25, 5.35, 4.4, [
        "Learners face a large concept space governed by prerequisites.",
        "Choosing what to study next is a sequence of decisions whose outcomes are uncertain — studying does not guarantee mastery.",
        "Studying advanced material without prerequisites wastes time and creates knowledge gaps.",
        "Fixed, one-size-fits-all curricula ignore individual state, goals and time budgets.",
    ], size=14.5, after=10)
    card(s, 6.85, 1.4, 6.0, 5.4, CARD_P)
    tf = textbox(s, 7.2, 1.65, 5.35, 0.5)
    set_para(tf.paragraphs[0], "Objectives", 18, NAVY, bold=True, font=HEAD_F)
    bullets(s, 7.2, 2.25, 5.35, 4.4, [
        "Model learning as a Markov Decision Process (MDP).",
        "Learn an adaptive policy with tabular Q-learning (from scratch).",
        "Respect prerequisites and difficulty via a multi-objective utility reward.",
        "Maximise mastery, goal-alignment and efficiency under a study-hour budget.",
        "Visualise the policy and benchmark it against naive baselines.",
    ], size=14.5, after=10)

    # ---- SLIDE 3 : RDMU Concepts Used ------------------------------------- #
    s = blank(prs); header(s, 3, "RDMU Concepts Used  (minimum 4 required — 8 applied)")
    concepts = [
        ("1 · Uncertainty", "Studying yields a stochastic mastery gain; variance rises when prerequisites are weak."),
        ("2 · States", "(current concept x mastery band) = 18 discrete states."),
        ("3 · Actions", "Study Easier / Same-Level / Advanced / Revise."),
        ("4 · Rewards", "Mastery gain - prerequisite & difficulty penalties + goal bonus."),
        ("5 · RL Policy", "Learned Q-table maps every state to its best action."),
        ("6 · Exploration vs Exploitation", "epsilon-greedy selection that decays over training."),
        ("7 · Sequential Decision Making", "Bellman update discounts future reward (gamma)."),
        ("8 · Utility-Based Decision Making", "Reward is a weighted multi-objective utility function."),
    ]
    cw, ch, gx, gy = 6.05, 1.18, 0.25, 0.18
    x0, y0 = 0.5, 1.45
    for i, (title, desc) in enumerate(concepts):
        col = i % 2; row = i // 2
        l = x0 + col * (cw + gx); t = y0 + row * (ch + gy)
        card(s, l, t, cw, ch, CARD_B if col == 0 else CARD_P)
        tf = textbox(s, l + 0.28, t + 0.13, cw - 0.5, 0.4)
        set_para(tf.paragraphs[0], title, 14.5, NAVY, bold=True, font=HEAD_F, after=2)
        tf2 = textbox(s, l + 0.28, t + 0.55, cw - 0.5, 0.55)
        set_para(tf2.paragraphs[0], desc, 11.5, INK, after=0)

    # ---- SLIDE 4 : Architecture & Prerequisites --------------------------- #
    s = blank(prs); header(s, 4, "System Architecture & Prerequisites")
    image(s, "arch", 4.35, 1.5, 7.7, 5.0)
    card(s, 8.7, 1.5, 4.15, 5.2, CARD_P)
    tf = textbox(s, 9.0, 1.75, 3.6, 0.5)
    set_para(tf.paragraphs[0], "Prerequisites", 17, NAVY, bold=True, font=HEAD_F)
    bullets(s, 9.0, 2.35, 3.6, 4.2, [
        "Python 3.11",
        "streamlit, numpy, pandas, matplotlib, networkx",
        "No GPU / no internet needed",
        "Install::",
        "pip install -r requirements.txt",
        "Run::",
        "streamlit run app.py",
        "Also runs end-to-end in Google Colab.",
    ], size=12.5, after=7)

    # ---- SLIDE 5 : Application Flowchart ----------------------------------- #
    s = blank(prs); header(s, 5, "Application Flowchart")
    image(s, "flow", 6.66, 2.0, 12.3, 3.4)
    bullets(s, 1.2, 5.5, 11.0, 1.6, [
        "User inputs build an initial knowledge state, which seeds the MDP environment.",
        "The Q-learning agent and environment interact in a closed loop (action -> state + reward) until training converges; the greedy policy then produces the recommended path shown on the dashboard.",
    ], size=13.5, after=8)

    # ---- SLIDE 6 : Dataset Design ----------------------------------------- #
    s = blank(prs); header(s, 6, "Dataset Design  (synthetic, reproducible)")
    df = data.concepts_dataframe()
    rows, cols = df.shape[0] + 1, 4
    tbl = s.shapes.add_table(rows, cols, Inches(0.5), Inches(1.5), Inches(7.0), Inches(4.6)).table
    headers = ["Concept", "Difficulty", "Prerequisites", "Est. Hours"]
    keys = ["concept", "difficulty", "prerequisites", "est_hours"]
    tbl.columns[0].width = Inches(2.2); tbl.columns[1].width = Inches(1.2)
    tbl.columns[2].width = Inches(2.6); tbl.columns[3].width = Inches(1.0)
    for j, htxt in enumerate(headers):
        cell = tbl.cell(0, j); cell.fill.solid(); cell.fill.fore_color.rgb = NAVY
        cell.text = htxt
        pr = cell.text_frame.paragraphs[0]; pr.runs[0].font.size = Pt(12.5)
        pr.runs[0].font.bold = True; pr.runs[0].font.color.rgb = WHITE; pr.runs[0].font.name = BODY_F
    for i in range(df.shape[0]):
        for j, k in enumerate(keys):
            cell = tbl.cell(i + 1, j); cell.fill.solid()
            cell.fill.fore_color.rgb = CARD_B if i % 2 == 0 else WHITE
            cell.text = str(df.iloc[i][k])
            pr = cell.text_frame.paragraphs[0]; pr.runs[0].font.size = Pt(11.5)
            pr.runs[0].font.color.rgb = INK; pr.runs[0].font.name = BODY_F
    bullets(s, 0.5, 6.25, 7.0, 0.9, [
        "6 concepts · attributes: difficulty (1-5), prerequisites, estimated hours · plus per-career utility weights.",
    ], size=12, after=0)
    image(s, "graph_plain", 10.4, 1.7, 5.2, 3.4)
    caption(s, "Prerequisite dependency graph (the MDP state topology)", 7.8, 5.2, 5.2)

    # ---- SLIDE 7 : RL Design ---------------------------------------------- #
    s = blank(prs); header(s, 7, "Reinforcement Learning Design")
    specs = [
        ("States", "18  =  6 concepts x 3 mastery bands\n(Beginner / Intermediate / Advanced)"),
        ("Actions", "4  =  Study Easier · Same-Level ·\nAdvanced · Revise"),
        ("Reward (utility)", "10·gain  -  3·difficulty-gap  -\n4·prereq-gap  +  5·goal  -  time  +  bonus"),
        ("Uncertainty", "gain ~ N(mu, sigma); sigma grows as\nprerequisites weaken"),
        ("Algorithm", "Tabular Q-learning (NumPy)\nQ <- Q + alpha[r + gamma·max Q' - Q]"),
        ("Hyper-params", "alpha=0.1 · gamma=0.95 ·\nepsilon: 1.0 -> 0.05 (decay 0.995)"),
    ]
    cw, ch, gx, gy = 3.9, 1.55, 0.22, 0.2
    x0, y0 = 0.5, 1.5
    for i, (t, d) in enumerate(specs):
        col = i % 3; row = i // 3
        l = x0 + col * (cw + gx); tt = y0 + row * (ch + gy)
        card(s, l, tt, cw, ch, CARD_B if (i + row) % 2 == 0 else CARD_P)
        tf = textbox(s, l + 0.25, tt + 0.14, cw - 0.45, 0.4)
        set_para(tf.paragraphs[0], t, 14.5, NAVY, bold=True, font=HEAD_F, after=2)
        tf2 = textbox(s, l + 0.25, tt + 0.6, cw - 0.45, 0.9)
        set_para(tf2.paragraphs[0], d, 11.5, INK, after=0)
    image(s, "reward_curve", 6.66, 4.95, 7.4, 2.2)
    caption(s, "Reward rises as exploration (epsilon) decays — the agent learns", 4.0, 7.12, 5.3)

    # ---- SLIDE 8 : Dashboard Screens -------------------------------------- #
    s = blank(prs); header(s, 8, "Dashboard Screens  (8-page Streamlit app)")
    image(s, "graph_path", 3.55, 1.55, 6.3, 3.0)
    caption(s, "Learning Path Recommender — path traced over the graph", 0.6, 4.55, 6.0)
    image(s, "policy", 10.0, 1.55, 5.6, 3.0)
    caption(s, "RL Policy Engine — learned best action per state", 7.4, 4.55, 5.2)
    image(s, "path_flow", 6.66, 5.05, 11.6, 1.9)
    caption(s, "Step-by-step recommended learning path", 4.4, 7.05, 4.5)

    # ---- SLIDE 9 : Results & Metrics -------------------------------------- #
    s = blank(prs); header(s, 9, "Results & Metrics")
    order = ["RL (Q-learning)", "Prerequisite-Only", "Greedy-Difficulty", "Random"]
    metrics = [("Total Reward", "total_reward"), ("Mastery Rate", "mastery_rate"),
               ("Efficiency", "learning_efficiency"), ("Satisfaction", "student_satisfaction")]
    tbl = s.shapes.add_table(len(order) + 1, len(metrics) + 1,
                             Inches(0.5), Inches(1.55), Inches(7.0), Inches(2.9)).table
    tbl.cell(0, 0).text = "Strategy"
    for j, (nm, _) in enumerate(metrics):
        tbl.cell(0, j + 1).text = nm
    for j in range(len(metrics) + 1):
        c = tbl.cell(0, j); c.fill.solid(); c.fill.fore_color.rgb = NAVY
        p = c.text_frame.paragraphs[0]; p.runs[0].font.size = Pt(11.5)
        p.runs[0].font.bold = True; p.runs[0].font.color.rgb = WHITE; p.runs[0].font.name = BODY_F
    for i, name in enumerate(order):
        is_rl = name.startswith("RL")
        tbl.cell(i + 1, 0).text = name
        for j, (_, key) in enumerate(metrics):
            v = cmp_df.loc[name, key]
            tbl.cell(i + 1, j + 1).text = f"{v:.3f}" if key != "total_reward" else f"{v:.1f}"
        for j in range(len(metrics) + 1):
            c = tbl.cell(i + 1, j); c.fill.solid()
            c.fill.fore_color.rgb = rgb(0xDFF3EA) if is_rl else (CARD_B if i % 2 else WHITE)
            p = c.text_frame.paragraphs[0]; p.runs[0].font.size = Pt(11)
            p.runs[0].font.bold = is_rl; p.runs[0].font.color.rgb = INK; p.runs[0].font.name = BODY_F
    image(s, "cmp_satisfaction", 10.4, 1.55, 5.4, 3.0)
    bullets(s, 0.5, 4.7, 12.4, 2.3, [
        "Key insight::",
        "The RL agent is never told the prerequisite graph, yet it learns a policy that decisively beats Random and Greedy-Difficulty (which collapses by over-reaching).",
        "Prerequisite-Only is an informed oracle that hard-codes the graph; RL approaches it purely from trial-and-error under uncertainty.",
        "Outputs delivered: dependency graph · personalised path · policy & Q-table · efficiency, mastery & satisfaction metrics · adaptive updates.",
    ], size=12.5, after=7)

    # ---- SLIDE 10 : Limitations & Future Scope ---------------------------- #
    s = blank(prs, bg=NAVY)
    tf = textbox(s, 0.6, 0.5, 12.1, 0.8)
    set_para(tf.paragraphs[0], "Limitations & Future Scope", 32, WHITE, bold=True, font=HEAD_F)
    tf = textbox(s, 0.7, 1.6, 5.9, 0.5)
    set_para(tf.paragraphs[0], "Limitations", 19, ICE, bold=True, font=HEAD_F)
    for i, it in enumerate([
        "State aggregation (18 states) hides the full per-concept mastery vector.",
        "Learning dynamics are synthetic, not measured from real learners.",
        "Tabular method suits small curricula; large graphs need approximation.",
        "An oracle that knows the prerequisite graph can match the policy.",
    ]):
        tf = textbox(s, 0.7, 2.2 + i * 0.95, 5.9, 0.9)
        set_para(tf.paragraphs[0], "•  " + it, 13.5, WHITE, after=0)
    tf = textbox(s, 6.95, 1.6, 5.9, 0.5)
    set_para(tf.paragraphs[0], "Future Scope", 19, ICE, bold=True, font=HEAD_F)
    for i, it in enumerate([
        "Deep Q-Network (DQN) over a continuous knowledge-vector state.",
        "Calibrate transition probabilities from real LMS / assessment logs.",
        "Integrate Bayesian Knowledge Tracing for better mastery estimates.",
        "Multi-objective RL exposing the efficiency–coverage Pareto front.",
        "Cold-start personalisation from a short diagnostic quiz.",
    ]):
        tf = textbox(s, 6.95, 2.2 + i * 0.82, 5.9, 0.8)
        set_para(tf.paragraphs[0], "•  " + it, 13.5, WHITE, after=0)
    tf = textbox(s, 0.6, 6.85, 12.1, 0.5)
    set_para(tf.paragraphs[0],
             "Adaptive Learning Path Recommender · RDMU Topic 3 · Q-learning · Streamlit + NumPy + matplotlib",
             12, ICE, italic=True, align=PP_ALIGN.CENTER, after=0)

    out = os.path.join(ROOT, "ppt", "RDMU_Topic3_Adaptive_Learning_Path_RL.pptx")
    prs.save(out)
    print("PPT saved ->", out)
    print("slides:", len(prs.slides._sldIdLst))


if __name__ == "__main__":
    build()
