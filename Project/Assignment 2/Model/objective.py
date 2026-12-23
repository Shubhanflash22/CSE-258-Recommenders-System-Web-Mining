"""Objective: the headline is the model with the lowest average error on finishers.

What is optimised, and how:
  * loss        = mean absolute error over the drivers who finished (retired drivers are shown as DNF and are not scored)
  * finalize    = nothing; predictions stay unrounded, so a prediction of 4.4 is scored as 4.4
  * anchor      = each model is blended with the starting grid near the front,  w = w1 * max(0, 1 - (grid - 1) / K),
                  prediction = w * grid + (1 - w) * model.  (w1, K) are chosen to minimise the loss on earlier seasons.
  * headline    = the candidate with the lowest mean loss over the six rolling validation seasons 2019-2024
"""
import numpy as np

NAME = "mae"
TITLE = "Minimise average error"
SHORT = "average error (MAE)"
ANCHOR_K = (3, 4, 6, 8, 12, 19)
ANCHOR_W = tuple(np.round(np.arange(0.1, 1.01, 0.1), 2))


def loss(pred, rows):
    """Lower is better. pred: final predictions aligned with rows (a DataFrame with y_pos, finished)."""
    fin = rows.finished.values.astype(bool)
    return float(np.abs(np.asarray(pred, float) - rows.y_pos.values)[fin].mean())


def finalize(pred, rows):
    """Turn raw model output into the number that is reported."""
    return np.asarray(pred, float)
