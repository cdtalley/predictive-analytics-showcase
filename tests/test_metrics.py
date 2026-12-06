"""Smoke tests for the shared evaluation helpers."""

import numpy as np
import pandas as pd

from src.metrics import brier, held_out_auc, pr_auc, precision_at_k, psi


def test_held_out_auc_separates_scores():
    y = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    assert held_out_auc(y, scores) == 1.0


def test_pr_auc_and_brier_in_range():
    y = np.array([0, 1, 0, 1])
    scores = np.array([0.2, 0.7, 0.3, 0.8])
    assert 0.0 < pr_auc(y, scores) <= 1.0
    assert 0.0 < brier(y, scores) < 0.5


def test_precision_at_k_top_tenth():
    y = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.15, 0.05, 0.3, 0.25, 0.4, 0.35, 0.9, 0.8])
    assert precision_at_k(y, scores, k=0.2) == 1.0


def test_psi_identical_distributions_near_zero():
    s = pd.Series(np.linspace(0, 1, 50))
    assert psi(s, s) < 0.1
