"""Tests for hook utilities (no GPU/model required)."""
import torch
import pytest

from repr_uncertainty.perturbation.hooks import apply_point_perturb


def test_apply_point_perturb_shape():
    B, T, D = 4, 10, 16
    resid = torch.randn(B, T, D)
    vec = torch.randn(D)
    result = apply_point_perturb(resid, token_idx=5, vec=vec, magnitude=0.1)
    assert result.shape == (B, T, D)


def test_apply_point_perturb_only_changes_target_token():
    B, T, D = 4, 10, 16
    resid = torch.randn(B, T, D)
    vec = torch.randn(D)
    token_idx = 5
    result = apply_point_perturb(resid, token_idx=token_idx, vec=vec, magnitude=0.1)
    # Other tokens should be unchanged
    for t in range(T):
        if t != token_idx:
            assert torch.allclose(result[:, t, :], resid[:, t, :])
    # Target token should be changed
    assert not torch.allclose(result[:, token_idx, :], resid[:, token_idx, :])


def test_apply_point_perturb_batch_vec():
    B, T, D = 4, 10, 16
    resid = torch.randn(B, T, D)
    vec = torch.randn(B, D)  # per-sample vec
    result = apply_point_perturb(resid, token_idx=3, vec=vec, magnitude=0.5)
    assert result.shape == (B, T, D)


def test_apply_point_perturb_is_clone():
    """apply_point_perturb should not modify the original tensor."""
    B, T, D = 2, 5, 8
    resid = torch.randn(B, T, D)
    original = resid.clone()
    vec = torch.randn(D)
    _ = apply_point_perturb(resid, token_idx=2, vec=vec, magnitude=1.0)
    assert torch.allclose(resid, original)
