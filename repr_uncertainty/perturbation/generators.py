"""Perturbation vector generators for different subspace types."""
import torch
import torch.nn.functional as F
from typing import Optional
from tqdm import tqdm
from transformer_lens import HookedTransformer

from .hooks import resid_act_name


def generate_traj_space_perturbations(
    model: HookedTransformer,
    tokens: torch.Tensor,
    perturb_layer: int,
    perturb_token: int,
    num_perturbations: int,
    num_pcs: int = 5,
    batch_size: int = 512,
    n_diffs: Optional[int] = None,
) -> torch.Tensor:
    """Generate perturbations from the trajectory subspace (PCA on activation differences).

    Args:
        n_diffs: Number of most-recent diffs for PCA. None uses all diffs up to perturb_token.

    Returns:
        perturbations: (num_perturbations, d_model)
    """
    pc_diffs = []

    def collect_diffs(input, hook):
        with torch.no_grad():
            diffs = input[:, 1:] - input[:, :-1]
            window_end = min(diffs.shape[1], max(1, perturb_token))
            window_start = 0 if n_diffs is None else max(0, window_end - n_diffs)
            diffs = diffs[:, window_start:window_end]
            diffs = diffs.reshape(-1, diffs.shape[-1]).detach().cpu()
            pc_diffs.append(diffs)

    for i in tqdm(range(0, tokens.shape[0], batch_size), desc="Collecting trajectory diffs"):
        sl = slice(i, min(i + batch_size, tokens.shape[0]))
        batch = tokens[sl].to(model.cfg.device)
        fwd_hooks = [(resid_act_name(model, perturb_layer), collect_diffs)]
        model.run_with_hooks(batch, return_type=None, fwd_hooks=fwd_hooks)
        model.reset_hooks()

    diffs = torch.cat(pc_diffs, dim=0)
    actual_num_pcs = min(num_pcs, diffs.shape[0])
    if actual_num_pcs < num_pcs:
        print(f"Warning: Only {diffs.shape[0]} samples, using {actual_num_pcs} PCs")

    diffs_centered = diffs - diffs.mean(dim=0, keepdim=True)
    _, _, V = torch.linalg.svd(diffs_centered, full_matrices=False)
    traj_basis = V[:actual_num_pcs]

    coeffs = torch.randn(num_perturbations, actual_num_pcs)
    perturbations = coeffs @ traj_basis
    perturbations = perturbations / torch.norm(perturbations, dim=-1, keepdim=True)
    return perturbations


def generate_act_space_perturbations(
    model: HookedTransformer,
    tokens: torch.Tensor,
    perturb_layer: int,
    perturb_token: int,
    num_perturbations: int,
    num_pcs: int = 5,
    batch_size: int = 512,
) -> torch.Tensor:
    """Generate perturbations from the activation subspace (PCA on token activations).

    Returns:
        perturbations: (num_perturbations, d_model)
    """
    activations_list = []

    def collect_activations(input, hook):
        with torch.no_grad():
            acts = input[:, perturb_token, :]
            activations_list.append(acts.detach().cpu())

    for i in tqdm(range(0, tokens.shape[0], batch_size), desc="Collecting activations"):
        sl = slice(i, min(i + batch_size, tokens.shape[0]))
        batch = tokens[sl].to(model.cfg.device)
        fwd_hooks = [(resid_act_name(model, perturb_layer), collect_activations)]
        model.run_with_hooks(batch, return_type=None, fwd_hooks=fwd_hooks)
        model.reset_hooks()

    activations = torch.cat(activations_list, dim=0)
    activations_centered = activations - activations.mean(dim=0, keepdim=True)
    _, _, V = torch.linalg.svd(activations_centered, full_matrices=False)
    act_basis = V[:num_pcs]

    coeffs = torch.randn(num_perturbations, num_pcs)
    perturbations = coeffs @ act_basis
    perturbations = perturbations / torch.norm(perturbations, dim=-1, keepdim=True)
    return perturbations


def generate_rand_space_perturbations(
    d_model: int,
    num_perturbations: int,
    k: int = 5,
) -> torch.Tensor:
    """Generate perturbations from a random k-dimensional orthonormal subspace.

    Returns:
        perturbations: (num_perturbations, d_model)
    """
    random_matrix = torch.randn(d_model, k)
    Q, _ = torch.linalg.qr(random_matrix)
    rand_basis = Q[:, :k].T

    coeffs = torch.randn(num_perturbations, k)
    perturbations = coeffs @ rand_basis
    perturbations = perturbations / torch.norm(perturbations, dim=-1, keepdim=True)
    return perturbations


def generate_rand_perturbations(
    d_model: int,
    num_perturbations: int,
) -> torch.Tensor:
    """Generate random unit vectors in the full d_model space.

    Returns:
        perturbations: (num_perturbations, d_model)
    """
    z = torch.randn(num_perturbations, d_model)
    return z / (z.norm(p=2, dim=-1, keepdim=True) + 1e-12)


def generate_prev_perturbations(
    model: HookedTransformer,
    tokens: torch.Tensor,
    perturb_layer: int,
    perturb_token: int,
    num_perturbations: int,
    batch_size: int = 512,
) -> torch.Tensor:
    """Generate per-sample perturbations from previous token differences.

    Returns:
        perturbations: (num_perturbations, N, d_model)
    """
    prev_token_chunks = []
    coeffs = torch.randn(num_perturbations, 2)

    def collect_prev_diffs(input, hook):
        with torch.no_grad():
            prev_diffs = (input[:, 1:] - input[:, :-1])[:, perturb_token-1:perturb_token+1]
            v0 = F.normalize(prev_diffs[:, 0, :], dim=-1)
            v1 = prev_diffs[:, 1, :]
            v1 = v1 - (v1 * v0).sum(dim=-1, keepdim=True) * v0
            v1 = F.normalize(v1, dim=-1)
            basis = torch.stack([v0, v1], dim=1)
            pert = torch.einsum("pk,bkd->pbd", coeffs.to(input.device), basis)
            pert = pert / torch.norm(pert, dim=-1, keepdim=True)
            prev_token_chunks.append(pert.detach().cpu())

    for i in tqdm(range(0, tokens.shape[0], batch_size), desc="Collecting prev token diffs"):
        sl = slice(i, min(i + batch_size, tokens.shape[0]))
        batch = tokens[sl].to(model.cfg.device)
        fwd_hooks = [(resid_act_name(model, perturb_layer), collect_prev_diffs)]
        model.run_with_hooks(batch, return_type=None, fwd_hooks=fwd_hooks)
        model.reset_hooks()

    perturbations = torch.cat(prev_token_chunks, dim=1)
    return perturbations


def generate_prev_traj_space_perturbations(
    model: HookedTransformer,
    tokens: torch.Tensor,
    perturb_layer: int,
    perturb_token: int,
    num_perturbations: int,
    num_pcs: int = 5,
    batch_size: int = 512,
) -> torch.Tensor:
    """Generate per-sample perturbations from each sample's trajectory subspace.

    Returns:
        perturbations: (num_perturbations, N, d_model)
    """
    N = tokens.shape[0]
    all_diffs = []

    def collect_diffs(input, hook):
        with torch.no_grad():
            acts = input[:, :perturb_token + 1, :]
            diffs = acts[:, 1:, :] - acts[:, :-1, :]
            all_diffs.append(diffs.detach().cpu())

    for i in tqdm(range(0, N, batch_size), desc="Collecting per-sample trajectory diffs"):
        sl = slice(i, min(i + batch_size, N))
        batch = tokens[sl].to(model.cfg.device)
        fwd_hooks = [(resid_act_name(model, perturb_layer), collect_diffs)]
        model.run_with_hooks(batch, return_type=None, fwd_hooks=fwd_hooks)
        model.reset_hooks()

    all_diffs_tensor = torch.cat(all_diffs, dim=0).float()
    actual_pcs = min(num_pcs, perturb_token)
    if actual_pcs < num_pcs:
        print(f"Warning: perturb_token={perturb_token} < num_pcs={num_pcs}, using {actual_pcs} PCs")

    centered = all_diffs_tensor - all_diffs_tensor.mean(dim=1, keepdim=True)
    _, _, V = torch.linalg.svd(centered, full_matrices=False)
    basis = V[:, :actual_pcs, :]

    coeffs = torch.randn(num_perturbations, N, actual_pcs)
    perturbations = torch.einsum("pnk,nkd->pnd", coeffs, basis)
    perturbations = perturbations / torch.norm(perturbations, dim=-1, keepdim=True)
    return perturbations


def get_perturbations(
    ptype: str,
    model: HookedTransformer,
    tokens: torch.Tensor,
    d_model: int,
    perturb_layer: int,
    perturb_token: int,
    num_perturbations: int,
    num_pcs: int = 5,
    batch_size: int = 512,
    n_diffs: Optional[int] = None,
) -> torch.Tensor:
    """Dispatcher for perturbation generation.

    Args:
        ptype: One of "traj_space", "act_space", "rand_space", "rand", "prev", "prev_traj_space".

    Returns:
        perturbations: (P, d_model) or (P, N, d_model) for per-sample types.
    """
    if ptype == "traj_space":
        return generate_traj_space_perturbations(
            model, tokens, perturb_layer, perturb_token,
            num_perturbations, num_pcs, batch_size, n_diffs=n_diffs,
        )
    elif ptype == "act_space":
        return generate_act_space_perturbations(
            model, tokens, perturb_layer, perturb_token,
            num_perturbations, num_pcs, batch_size,
        )
    elif ptype == "rand_space":
        return generate_rand_space_perturbations(d_model, num_perturbations, k=num_pcs)
    elif ptype == "rand":
        return generate_rand_perturbations(d_model, num_perturbations)
    elif ptype == "prev":
        return generate_prev_perturbations(
            model, tokens, perturb_layer, perturb_token,
            num_perturbations, batch_size,
        )
    elif ptype == "prev_traj_space":
        return generate_prev_traj_space_perturbations(
            model, tokens, perturb_layer, perturb_token,
            num_perturbations, num_pcs, batch_size,
        )
    else:
        raise ValueError(f"Unknown perturbation type: {ptype}. "
                        f"Supported: traj_space, act_space, rand_space, rand, prev, prev_traj_space")
