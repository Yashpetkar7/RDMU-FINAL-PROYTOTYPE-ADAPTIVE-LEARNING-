"""
metrics.py
==========
Outcome metrics used across the dashboard and the strategy comparison:

* learning_efficiency  -> mastery gained per study hour
* mastery_rate         -> fraction of concepts mastered
* student_satisfaction -> blended 0-100 score (goal progress + coverage + efficiency)
"""
from __future__ import annotations
import numpy as np

from . import data
from .environment import MASTER_THRESHOLD


def compute_metrics(env) -> dict:
    mastery = env.mastery
    gain_vec = np.clip(mastery - env.initial_mastery, 0.0, None)
    total_gain = float(gain_vec.sum())
    hours_used = float(env.study_hours - env.hours_left)
    mastered = int(np.sum(mastery >= MASTER_THRESHOLD))
    mastery_rate = mastered / data.N_CONCEPTS

    efficiency = total_gain / hours_used if hours_used > 0 else 0.0

    cw = np.asarray(data.career_weights(env.goal), dtype=float)
    goal_progress = float(np.sum(cw * mastery) / np.sum(cw))

    # Student satisfaction: weighted blend of goal progress, breadth, and efficiency.
    satisfaction = 100.0 * (0.50 * goal_progress
                            + 0.30 * mastery_rate
                            + 0.20 * min(1.0, efficiency / 0.05))
    satisfaction = float(np.clip(satisfaction, 0.0, 100.0))

    return {
        "mastery_rate": round(mastery_rate, 3),
        "concepts_mastered": mastered,
        "hours_used": round(hours_used, 1),
        "learning_efficiency": round(efficiency, 4),
        "goal_progress": round(goal_progress, 3),
        "student_satisfaction": round(satisfaction, 1),
        "total_gain": round(total_gain, 3),
    }
