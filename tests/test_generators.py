"""Tests for perturbation vector generators (no GPU required)."""
import torch
import numpy as np
import pytest

from repr_uncertainty.perturbation.generators import (
    generate_rand_perturbations,
    generate_rand_space_perturbations,
)


def test_rand_perturbations_shape():
    d_model = 64
    n = 10
    p = generate_rand_perturbations(d_model, n)
    assert p.shape == (n, d_model)


def test_rand_perturbations_unit_norm():
    d_model = 64
    n = 100
    p = generate_rand_perturbations(d_model, n)
    norms = p.norm(dim=-1)
    assert torch.allclose(norms, torch.ones(n), atol=1e-4)


def test_rand_space_perturbations_shape():
    d_model = 64
    k = 5
    n = 10
    p = generate_rand_space_perturbations(d_model, n, k=k)
    assert p.shape == (n, d_model)


def test_rand_space_perturbations_unit_norm():
    d_model = 64
    k = 5
    n = 100
    p = generate_rand_space_perturbations(d_model, n, k=k)
    norms = p.norm(dim=-1)
    assert torch.allclose(norms, torch.ones(n), atol=1e-4)


def test_rand_space_in_subspace():
    """Perturbations from rand_space should lie in a k-dim subspace."""
    d_model = 64
    k = 3
    n = 100
    torch.manual_seed(42)
    p = generate_rand_space_perturbations(d_model, n, k=k)
    # The rank of the perturbation matrix should be k
    _, S, _ = torch.linalg.svd(p, full_matrices=False)
    # First k singular values should be significant, rest ~0
    assert S[k - 1] > 0.01
    if k < min(n, d_model):
        assert S[k] < 1e-5
