"""
viz.py
======
All visualisations for the dashboard and the Colab notebook.

Uses matplotlib + networkx ONLY (no seaborn). Every function returns a
matplotlib Figure so it can be shown with st.pyplot(fig) or displayed in Colab.
"""
from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("Agg")                       # safe, non-interactive backend
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
import networkx as nx

from . import data
from .environment import ACTIONS, N_STATES, N_BANDS, BAND_NAMES, decode_state

# Fixed, readable left-to-right layout (x grows with difficulty)
_POS = {0: (0, 1.5), 1: (1, 2.5), 2: (1, 0.5), 3: (2, 1.5), 4: (3, 1.5), 5: (4, 1.5)}
_ACTION_COLORS = ["#4C9AFF", "#36B37E", "#FF8B00", "#9C6ADE"]   # easier/same/advanced/revise
_SHORT = {0: "Python\nBasics", 1: "Data\nStructures", 2: "OOP",
          3: "Statistics", 4: "Machine\nLearning", 5: "Deep\nLearning"}


def plot_concept_graph(mastery=None, highlight_path=None, title="Concept Dependency Graph"):
    """Dependency DAG. Nodes coloured by mastery (if given); path edges highlighted."""
    g = data.build_graph()
    fig, ax = plt.subplots(figsize=(8.5, 4.8))

    if mastery is not None:
        node_colors = [plt.cm.RdYlGn(float(np.clip(mastery[n], 0, 1))) for n in g.nodes()]
    else:
        node_colors = [plt.cm.Blues(0.3 + 0.12 * data.DIFFICULTY[n]) for n in g.nodes()]

    nx.draw_networkx_edges(g, _POS, ax=ax, edge_color="#9aa0a6", width=1.6,
                           arrowsize=18, arrowstyle="-|>", node_size=2600,
                           connectionstyle="arc3,rad=0.05")

    # highlight the recommended path (sequence of concept ids)
    if highlight_path:
        seq = [c for i, c in enumerate(highlight_path)
               if i == 0 or c != highlight_path[i - 1]]
        for a, b in zip(seq[:-1], seq[1:]):
            if a == b:
                continue
            arr = FancyArrowPatch(_POS[a], _POS[b], arrowstyle="-|>", mutation_scale=20,
                                  lw=2.6, color="#d93025", connectionstyle="arc3,rad=0.18",
                                  zorder=1)
            ax.add_patch(arr)

    nx.draw_networkx_nodes(g, _POS, ax=ax, node_color=node_colors,
                           node_size=2600, edgecolors="#3c4043", linewidths=1.4)
    nx.draw_networkx_labels(g, _POS, labels=_SHORT, ax=ax, font_size=8.5,
                            font_weight="bold")

    if mastery is not None:
        sm = plt.cm.ScalarMappable(cmap="RdYlGn", norm=plt.Normalize(0, 1))
        sm.set_array([])
        cb = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02)
        cb.set_label("Mastery", fontsize=8)

    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.axis("off")
    ax.margins(0.12)
    fig.tight_layout()
    return fig


def _moving_avg(x, k=25):
    x = np.asarray(x, dtype=float)
    if len(x) < k:
        return x
    return np.convolve(x, np.ones(k) / k, mode="valid")


def plot_reward_curve(history, title="RL Learning Curve"):
    """Episode reward (with moving average) on the left axis, epsilon on the right."""
    rewards = history["episode_reward"]
    eps = history["epsilon"]
    fig, ax1 = plt.subplots(figsize=(8.5, 4.2))

    ax1.plot(rewards, color="#c7d2fe", lw=0.9, label="Episode reward")
    ma = _moving_avg(rewards, 25)
    ax1.plot(range(len(rewards) - len(ma), len(rewards)), ma,
             color="#4C9AFF", lw=2.4, label="Moving avg (25)")
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Total reward", color="#1a73e8")
    ax1.tick_params(axis="y", labelcolor="#1a73e8")

    ax2 = ax1.twinx()
    ax2.plot(eps, color="#FF8B00", lw=1.8, ls="--", label="Epsilon (exploration)")
    ax2.set_ylabel("Epsilon", color="#FF8B00")
    ax2.tick_params(axis="y", labelcolor="#FF8B00")
    ax2.set_ylim(0, 1.05)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower right", fontsize=8)
    ax1.set_title(title, fontsize=12, fontweight="bold")
    ax1.grid(alpha=0.2)
    fig.tight_layout()
    return fig


def _state_labels():
    labels = []
    for s in range(N_STATES):
        c, b = decode_state(s)
        labels.append(f"{data.CONCEPT_NAMES[c]} [{BAND_NAMES[b][:3]}]")
    return labels


def plot_q_table(Q, title="Learned Q-Table  (state x action value)"):
    fig, ax = plt.subplots(figsize=(7.2, 7.5))
    im = ax.imshow(Q, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(ACTIONS)))
    ax.set_xticklabels(ACTIONS, rotation=20, ha="right", fontsize=8)
    ax.set_yticks(range(N_STATES))
    ax.set_yticklabels(_state_labels(), fontsize=7)
    for i in range(Q.shape[0]):
        for j in range(Q.shape[1]):
            ax.text(j, i, f"{Q[i, j]:.1f}", ha="center", va="center",
                    color="white", fontsize=6.3)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Q-value")
    ax.set_title(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_reward_matrix(R, title="Expected Reward Matrix  E[r | state, action]"):
    fig, ax = plt.subplots(figsize=(7.2, 7.5))
    im = ax.imshow(R, cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(len(ACTIONS)))
    ax.set_xticklabels(ACTIONS, rotation=20, ha="right", fontsize=8)
    ax.set_yticks(range(N_STATES))
    ax.set_yticklabels(_state_labels(), fontsize=7)
    for i in range(R.shape[0]):
        for j in range(R.shape[1]):
            ax.text(j, i, f"{R[i, j]:.1f}", ha="center", va="center",
                    color="black", fontsize=6.3)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Expected reward")
    ax.set_title(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_policy(policy, title="Learned Policy  (best action per state)"):
    """6 concepts x 3 bands grid, each cell coloured + labelled by chosen action."""
    grid = np.array(policy).reshape(data.N_CONCEPTS, N_BANDS)
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    color_grid = np.zeros((data.N_CONCEPTS, N_BANDS, 3))
    for c in range(data.N_CONCEPTS):
        for b in range(N_BANDS):
            rgb = matplotlib.colors.to_rgb(_ACTION_COLORS[grid[c, b]])
            color_grid[c, b] = rgb
    ax.imshow(color_grid, aspect="auto")
    ax.set_xticks(range(N_BANDS))
    ax.set_xticklabels(BAND_NAMES, fontsize=9)
    ax.set_yticks(range(data.N_CONCEPTS))
    ax.set_yticklabels(data.CONCEPT_NAMES, fontsize=9)
    for c in range(data.N_CONCEPTS):
        for b in range(N_BANDS):
            ax.text(b, c, ACTIONS[grid[c, b]].replace("Study ", ""),
                    ha="center", va="center", color="white", fontsize=8, fontweight="bold")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Mastery band of current concept")
    fig.tight_layout()
    return fig


def plot_mastery_progression(path, title="Mastery Progression Along Recommended Path"):
    """Plot every concept's mastery across the steps of the recommended path."""
    snaps = np.array([p["mastery_snapshot"] for p in path])   # (steps, n_concepts)
    steps = np.arange(1, len(path) + 1)
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    for c in range(data.N_CONCEPTS):
        ax.plot(steps, snaps[:, c], marker="o", ms=3, lw=1.8, label=data.CONCEPT_NAMES[c])
    ax.axhline(0.70, color="#d93025", ls="--", lw=1.2, label="Mastery threshold (0.70)")
    ax.set_xlabel("Study session (step)")
    ax.set_ylabel("Mastery")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=7.5, ncol=2, loc="lower right")
    ax.grid(alpha=0.2)
    ax.set_title(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_path_flow(path, title="Recommended Learning Path"):
    """Horizontal flow of the studied concepts in order."""
    fig, ax = plt.subplots(figsize=(9, 2.2 + 0.02 * len(path)))
    n = len(path)
    xs = np.arange(n)
    for i, p in enumerate(path):
        col = _ACTION_COLORS[ACTIONS.index(p["action"])]
        ax.scatter(i, 0, s=900, color=col, edgecolors="#3c4043", zorder=3)
        ax.text(i, 0, str(i + 1), ha="center", va="center", color="white",
                fontsize=8, fontweight="bold", zorder=4)
        ax.text(i, 0.35, p["concept"].replace(" ", "\n"), ha="center", va="bottom",
                fontsize=7)
        if i < n - 1:
            ax.annotate("", xy=(i + 1, 0), xytext=(i, 0),
                        arrowprops=dict(arrowstyle="-|>", color="#9aa0a6", lw=1.5))
    ax.set_xlim(-0.6, n - 0.4)
    ax.set_ylim(-0.6, 0.9)
    ax.axis("off")
    ax.set_title(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_strategy_comparison(results, metric="student_satisfaction",
                             nice_name="Student Satisfaction"):
    names = list(results.keys())
    vals = [results[n][metric] for n in names]
    colors = ["#36B37E" if n.startswith("RL") else "#90a4ae" for n in names]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bars = ax.bar(names, vals, color=colors, edgecolor="#3c4043")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(),
                f"{v:.1f}" if abs(v) >= 1 else f"{v:.3f}",
                ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_ylabel(nice_name)
    ax.set_title(f"Strategy Comparison — {nice_name}", fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.2)
    plt.setp(ax.get_xticklabels(), rotation=12, ha="right", fontsize=8.5)
    fig.tight_layout()
    return fig


def plot_sensitivity(x_values, series, xlabel, title):
    """Generic sensitivity line plot. `series` = {label: [y values]}"""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for label, ys in series.items():
        ax.plot(x_values, ys, marker="o", lw=2, label=label)
    ax.set_xlabel(xlabel)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)
    ax.set_title(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig
