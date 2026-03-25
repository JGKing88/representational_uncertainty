"""Tests for subspace computation utilities."""
import torch
import pytest

from repr_uncertainty.recording.subspace import (
    compute_traj_space_basis,
    compute_act_space_basis,
    compute_rand_space_basis,
    compute_prev_traj_space_basis,
    project_to_subspace,
)


def test_traj_space_basis_shape():
    N, T, D = 10, 20, 32
    acts = torch.randn(N, T, D)
    basis = compute_traj_space_basis(acts, num_pcs=5)
    assert basis.shape == (5, D)


def test_traj_space_basis_orthonormal():
    N, T, D = 10, 20, 32
    acts = torch.randn(N, T, D)
    basis = compute_traj_space_basis(acts, num_pcs=5)
    gram = basis @ basis.T
    assert torch.allclose(gram, torch.eye(5), atol=1e-5)


def test_act_space_basis_shape():
    N, T, D = 10, 20, 32
    acts = torch.randn(N, T, D)
    basis = compute_act_space_basis(acts, num_pcs=3)
    assert basis.shape == (3, D)


def test_rand_space_basis_orthonormal():
    D = 64
    k = 5
    basis = compute_rand_space_basis(D, k)
    gram = basis @ basis.T
    assert torch.allclose(gram, torch.eye(k), atol=1e-5)


def test_prev_traj_space_basis_shape():
    N, T, D = 5, 10, 16
    acts = torch.randn(N, T, D)
    basis = compute_prev_traj_space_basis(acts, num_pcs=3)
    assert basis.shape == (N, 3, D)


def test_project_to_subspace_global():
    D = 32
    k = 3
    basis = compute_rand_space_basis(D, k)
    vectors = torch.randn(5, 10, D)
    proj = project_to_subspace(vectors, basis)
    assert proj.shape == vectors.shape
    # Projection should be idempotent
    proj2 = project_to_subspace(proj, basis)
    assert torch.allclose(proj, proj2, atol=1e-5)


def test_project_to_subspace_per_sample():
    N, T, D = 5, 10, 16
    k = 3
    basis = torch.randn(N, k, D)
    # Orthonormalize each sample's basis
    for i in range(N):
        Q, _ = torch.linalg.qr(basis[i].T)
        basis[i] = Q[:, :k].T
    vectors = torch.randn(N, T, D)
    proj = project_to_subspace(vectors, basis)
    assert proj.shape == (N, T, D)
