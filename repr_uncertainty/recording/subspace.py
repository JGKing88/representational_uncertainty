"""Subspace basis computation and projection utilities."""
import torch
import numpy as np


def compute_traj_space_basis(activations, num_pcs):
    """Orthonormal basis from trajectory differences (SVD of diffs pooled across samples/tokens).

    Args:
        activations: (N, T, d_model) tensor.
        num_pcs: number of principal components to keep.

    Returns:
        basis: (k, d_model) tensor where k = min(num_pcs, available).
    """
    diffs = activations[:, 1:, :] - activations[:, :-1, :]
    diffs_flat = diffs.reshape(-1, diffs.shape[-1])
    diffs_centered = diffs_flat - diffs_flat.mean(dim=0, keepdim=True)
    actual_k = min(num_pcs, diffs_centered.shape[0], diffs_centered.shape[1])
    _, _, V = torch.linalg.svd(diffs_centered.float(), full_matrices=False)
    return V[:actual_k]


def compute_act_space_basis(activations, num_pcs):
    """Orthonormal basis from raw activations (SVD pooled across samples/tokens).

    Args:
        activations: (N, T, d_model) tensor.
        num_pcs: number of principal components.

    Returns:
        basis: (k, d_model) tensor.
    """
    acts_flat = activations.reshape(-1, activations.shape[-1])
    acts_centered = acts_flat - acts_flat.mean(dim=0, keepdim=True)
    actual_k = min(num_pcs, acts_centered.shape[0], acts_centered.shape[1])
    _, _, V = torch.linalg.svd(acts_centered.float(), full_matrices=False)
    return V[:actual_k]


def compute_rand_space_basis(d_model, num_pcs):
    """Random orthonormal basis via QR decomposition.

    Args:
        d_model: dimensionality of the space.
        num_pcs: number of basis vectors.

    Returns:
        basis: (k, d_model) tensor.
    """
    k = min(num_pcs, d_model)
    random_matrix = torch.randn(d_model, k)
    Q, _ = torch.linalg.qr(random_matrix)
    return Q[:, :k].T


def compute_prev_traj_space_basis(activations, num_pcs):
    """Per-sample orthonormal basis from each sample's trajectory differences.

    Args:
        activations: (N, T, d_model) tensor.
        num_pcs: number of principal components per sample.

    Returns:
        basis: (N, k, d_model) tensor.
    """
    N, T, d_model = activations.shape
    diffs = activations[:, 1:, :] - activations[:, :-1, :]
    diffs_centered = diffs - diffs.mean(dim=1, keepdim=True)
    actual_k = min(num_pcs, T - 1, d_model)
    bases = torch.zeros(N, actual_k, d_model)
    for i in range(N):
        _, _, V = torch.linalg.svd(diffs_centered[i].float(), full_matrices=False)
        bases[i] = V[:actual_k]
    return bases


def project_to_subspace(vectors, basis):
    """Project vectors onto a subspace defined by an orthonormal basis.

    Args:
        vectors: (..., d_model) tensor.
        basis: (k, d_model) for global basis, or (N, k, d_model) for per-sample.

    Returns:
        projected: same shape as vectors.
    """
    if basis.dim() == 2:
        coeffs = torch.einsum("...d,kd->...k", vectors, basis)
        projected = torch.einsum("...k,kd->...d", coeffs, basis)
    elif basis.dim() == 3:
        coeffs = torch.einsum("ntd,nkd->ntk", vectors, basis)
        projected = torch.einsum("ntk,nkd->ntd", coeffs, basis)
    else:
        raise ValueError(f"basis must be 2D or 3D, got {basis.dim()}D")
    return projected


def compute_subspace_curvature(activations, basis):
    """Curvature of activation trajectories projected onto a subspace.

    Args:
        activations: (N, T, d_model) tensor.
        basis: (k, d_model) or (N, k, d_model) tensor.

    Returns:
        curvatures: (N, T-2) numpy array.
    """
    diffs = activations[:, 1:, :] - activations[:, :-1, :]
    proj_diffs = project_to_subspace(diffs, basis)
    norms = proj_diffs.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-12)
    proj_diffs_normed = proj_diffs / norms
    cosines = (proj_diffs_normed[:, :-1, :] * proj_diffs_normed[:, 1:, :]).sum(dim=-1)
    curvatures = torch.arccos(cosines.clamp(-1, 1))
    return curvatures.numpy()
