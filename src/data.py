"""
data.py
=======
The synthetic learning ecosystem for the Adaptive Learning Path Recommender.

RDMU mapping
------------
* The CONCEPT DEPENDENCY GRAPH defines the topology of the STATE space — which
  concepts exist and how they depend on one another (prerequisites).
* The CAREER GOALS define the per-concept UTILITY weights used inside the reward
  function (Utility-Based Decision Making).

All data is synthetic and fully reproducible (no external downloads).
"""
from __future__ import annotations

import os
import pandas as pd
import networkx as nx

# --------------------------------------------------------------------------- #
# Core concept catalogue — a 6-node curriculum forming a directed acyclic graph
# --------------------------------------------------------------------------- #
CONCEPTS = [
    {"id": 0, "name": "Python Basics",    "difficulty": 1, "prerequisites": [],     "est_hours": 10},
    {"id": 1, "name": "Data Structures",  "difficulty": 2, "prerequisites": [0],    "est_hours": 15},
    {"id": 2, "name": "OOP",              "difficulty": 2, "prerequisites": [0],    "est_hours": 12},
    {"id": 3, "name": "Statistics",       "difficulty": 3, "prerequisites": [0],    "est_hours": 18},
    {"id": 4, "name": "Machine Learning", "difficulty": 4, "prerequisites": [1, 3], "est_hours": 25},
    {"id": 5, "name": "Deep Learning",    "difficulty": 5, "prerequisites": [2, 4], "est_hours": 30},
]

N_CONCEPTS    = len(CONCEPTS)
CONCEPT_NAMES = [c["name"] for c in CONCEPTS]
DIFFICULTY    = [c["difficulty"] for c in CONCEPTS]
EST_HOURS     = [c["est_hours"] for c in CONCEPTS]
PREREQUISITES = [c["prerequisites"] for c in CONCEPTS]

# --------------------------------------------------------------------------- #
# Career goals -> per-concept utility weights (how valuable each concept is)
# --------------------------------------------------------------------------- #
CAREER_GOALS = {
    "ML Engineer":       [0.5, 0.8, 0.7, 0.9, 1.0, 1.0],
    "Data Analyst":      [0.6, 0.7, 0.4, 1.0, 0.8, 0.3],
    "Software Engineer": [0.8, 1.0, 1.0, 0.5, 0.4, 0.3],
    "AI Researcher":     [0.5, 0.7, 0.6, 1.0, 1.0, 1.0],
}
DEFAULT_GOAL = "ML Engineer"

SKILL_LEVELS = ["Beginner", "Intermediate", "Advanced"]


def build_graph() -> nx.DiGraph:
    """Build the concept dependency graph (prerequisite -> concept edges)."""
    g = nx.DiGraph()
    for c in CONCEPTS:
        g.add_node(c["id"], name=c["name"], difficulty=c["difficulty"], est_hours=c["est_hours"])
    for c in CONCEPTS:
        for p in c["prerequisites"]:
            g.add_edge(p, c["id"])
    return g


def concepts_dataframe() -> pd.DataFrame:
    """Tabular view of the curriculum (used for the dataset description + dashboard)."""
    rows = []
    for c in CONCEPTS:
        prereq_names = ", ".join(CONCEPT_NAMES[p] for p in c["prerequisites"]) or "None"
        rows.append({
            "id": c["id"],
            "concept": c["name"],
            "difficulty": c["difficulty"],
            "prerequisites": prereq_names,
            "est_hours": c["est_hours"],
        })
    return pd.DataFrame(rows)


def save_concepts_csv(path: str) -> str:
    """Persist the curriculum to CSV so the 'data used' is a concrete artifact."""
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    concepts_dataframe().to_csv(path, index=False)
    return path


def career_weights(goal: str):
    """Return the per-concept utility weights for a career goal (falls back to default)."""
    return CAREER_GOALS.get(goal, CAREER_GOALS[DEFAULT_GOAL])
