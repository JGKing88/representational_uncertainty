import torch
import torch.nn.functional as F
import numpy as np


def compute_entropy(probs: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Shannon entropy of a probability distribution."""
    probs = probs.clamp(min=eps)
    return -torch.sum(probs * torch.log(probs), dim=-1)


def compute_kld(dist: torch.Tensor, judge_dist: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """KL divergence: D_KL(judge_dist || dist)."""
    dist = dist.clamp(min=eps)
    judge_dist = judge_dist.clamp(min=eps)
    return torch.sum(judge_dist * torch.log(judge_dist / dist), dim=-1)


def compute_curvature_from_activations(acts: torch.Tensor) -> torch.Tensor:
    """Vectorized angular curvature computation.

    Args:
        acts: (..., T, D) activations along token dimension.

    Returns:
        curvatures: (..., T-2) angular curvature between consecutive diffs.
    """
    diffs = acts[..., 1:, :] - acts[..., :-1, :]
    diffs_normed = F.normalize(diffs.float(), p=2, dim=-1)
    cosines = (diffs_normed[..., :-1, :] * diffs_normed[..., 1:, :]).sum(dim=-1)
    return torch.arccos(cosines.clamp(-1, 1))


def compute_model_curvature(all_layers):
    """Compute curvature from stacked layer activations.

    Args:
        all_layers: (samples, layers, tokens, hidden_size) tensor or nested list.

    Returns:
        dict with keys:
            curve: (layers, samples) mean curvature per layer.
            curve_change: (layers-1, samples) change from first layer.
            all_layer_curve_all: nested list [sample][layer] = curvature array.
    """
    if isinstance(all_layers, torch.Tensor):
        t = all_layers.float()
    else:
        t = torch.stack([
            torch.stack([torch.as_tensor(x, dtype=torch.float32) for x in sample])
            for sample in all_layers
        ])

    curvatures = compute_curvature_from_activations(t)
    curvatures_np = curvatures.numpy()

    curve_ = curvatures_np.mean(axis=-1).T  # (L, S)

    if curve_.shape[0] < 2:
        curve_change = None
    else:
        curve_change = curve_[1:, :] - curve_[0, :]

    S, L = curvatures_np.shape[0], curvatures_np.shape[1]
    all_layer_curve_all = [
        [curvatures_np[s, l] for l in range(L)] for s in range(S)
    ]

    torch.cuda.empty_cache()
    return dict(
        curve=curve_, curve_change=curve_change, all_layer_curve_all=all_layer_curve_all
    )


def normalized(a, axis=-1, order=2):
    """Normalize array along axis."""
    l2 = np.atleast_1d(np.linalg.norm(a, order, axis))
    l2[l2 == 0] = 1
    return a / np.expand_dims(l2, axis)
