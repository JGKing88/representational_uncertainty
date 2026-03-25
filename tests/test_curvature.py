"""Tests for curvature computation."""
import torch
import numpy as np
import pytest

from repr_uncertainty.utils import compute_curvature_from_activations, compute_model_curvature


def test_straight_line_zero_curvature():
    """A straight-line trajectory should have zero curvature."""
    T, D = 10, 8
    direction = torch.randn(D)
    direction = direction / direction.norm()
    acts = torch.stack([i * direction for i in range(T)]).unsqueeze(0)  # (1, T, D)
    curv = compute_curvature_from_activations(acts)
    assert curv.shape == (1, T - 2)
    assert torch.allclose(curv, torch.zeros_like(curv), atol=1e-3)


def test_right_angle_curvature():
    """A right-angle turn should produce π/2 curvature."""
    # 3 points: go in x direction, then y direction
    acts = torch.tensor([
        [0.0, 0.0],
        [1.0, 0.0],
        [1.0, 1.0],
    ]).unsqueeze(0)  # (1, 3, 2)
    curv = compute_curvature_from_activations(acts)
    assert curv.shape == (1, 1)
    assert torch.allclose(curv, torch.tensor([[np.pi / 2]]), atol=1e-5)


def test_curvature_shape_batched():
    """Test batched curvature computation."""
    B, T, D = 4, 10, 16
    acts = torch.randn(B, T, D)
    curv = compute_curvature_from_activations(acts)
    assert curv.shape == (B, T - 2)


def test_compute_model_curvature_shape():
    """Test compute_model_curvature with stacked tensor."""
    S, L, T, D = 3, 5, 10, 8
    all_layers = torch.randn(S, L, T, D)
    result = compute_model_curvature(all_layers)
    assert result["curve"].shape == (L, S)
    assert result["curve_change"].shape == (L - 1, S)
    assert len(result["all_layer_curve_all"]) == S
    assert len(result["all_layer_curve_all"][0]) == L


def test_curvature_values_in_range():
    """Curvature (angle) should be in [0, π]."""
    B, T, D = 5, 20, 32
    acts = torch.randn(B, T, D)
    curv = compute_curvature_from_activations(acts)
    assert (curv >= 0).all()
    assert (curv <= np.pi + 1e-5).all()
