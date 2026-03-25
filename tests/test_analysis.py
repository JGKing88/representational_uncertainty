"""Tests for statistical analysis functions."""
import torch
import numpy as np
import pytest

from repr_uncertainty.analysis.perturbation_analysis import (
    _slope_and_r,
    per_sentence_stats,
    bootstrap_mean_ci,
    bootstrap_mean_ci_fisher_r,
)


def test_slope_and_r_perfect_correlation():
    x = torch.linspace(0, 10, 100)
    y = 2.0 * x + 3.0
    slope, r = _slope_and_r(x, y)
    assert abs(slope.item() - 2.0) < 1e-4
    assert abs(r.item() - 1.0) < 1e-4


def test_slope_and_r_negative_correlation():
    x = torch.linspace(0, 10, 100)
    y = -1.5 * x + 5.0
    slope, r = _slope_and_r(x, y)
    assert slope.item() < 0
    assert r.item() < -0.99


def test_slope_and_r_zero_variance():
    x = torch.ones(10)
    y = torch.randn(10)
    slope, r = _slope_and_r(x, y)
    assert torch.isnan(slope)


def test_per_sentence_stats_shape():
    G, N = 50, 20
    curv = torch.randn(G, N)
    ent = torch.randn(G, N)
    slopes, rs = per_sentence_stats(curv, ent)
    assert slopes.numel() <= N
    assert rs.numel() <= N
    assert slopes.numel() == rs.numel()


def test_bootstrap_mean_ci():
    x = torch.randn(100)
    mean, (lo, hi), _ = bootstrap_mean_ci(x, B=500)
    assert lo < mean < hi
    # CI should contain the sample mean
    assert lo < x.mean() < hi


def test_bootstrap_mean_ci_fisher_r():
    rs = torch.rand(50) * 0.8  # correlations in [0, 0.8]
    mean_r, (lo, hi), _, _ = bootstrap_mean_ci_fisher_r(rs, B=500)
    assert -1 <= lo <= hi <= 1
    assert lo <= mean_r <= hi


def test_bootstrap_deterministic_with_seed():
    x = torch.randn(50)
    m1, ci1, _ = bootstrap_mean_ci(x, B=100, seed=42)
    m2, ci2, _ = bootstrap_mean_ci(x, B=100, seed=42)
    assert m1 == m2
    assert ci1[0] == ci2[0]
    assert ci1[1] == ci2[1]
