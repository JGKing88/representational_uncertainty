"""Rank correlation experiment: measure how perturbations affect logit rankings."""
import os
import pickle
import torch
import numpy as np
from dataclasses import dataclass, asdict
from typing import Optional
from tqdm import tqdm
from transformer_lens import HookedTransformer

from ..utils import compute_entropy
from .hooks import resid_act_name, cache_resid_pre_at_layer, forward_from_layer


@dataclass
class RankCorrelationResult:
    """Result from a rank correlation experiment."""
    config: dict
    model_name: str
    data_name: str
    perturbation_type: str
    perturb_layer: int
    perturb_token: int
    perturb_magnitude: float
    timestamp: str
    num_pcs: Optional[int] = None
    spearman_rhos: Optional[np.ndarray] = None
    delta_entropies: Optional[np.ndarray] = None


def get_rank_result_filename(model_name: str, data_name: str, perturb_type: str,
                              layer: int, token: int, magnitude: float, num_pcs: int,
                              normalize_by_diff: bool = False,
                              no_normalization: bool = False,
                              top_k: Optional[int] = None) -> str:
    assert not (normalize_by_diff and no_normalization)
    model_short = model_name.split("/")[-1]
    fname = f"rankcorr_{model_short}_{data_name}_{perturb_type}_layer{layer}_token{token}_mag{magnitude}_pcs{num_pcs}"
    if normalize_by_diff:
        fname += "_diffnorm"
    if no_normalization:
        fname += "_nonorm"
    if top_k is not None:
        fname += f"_topk{top_k}"
    return fname + ".pkl"


def get_baseline_ranks_filename(model_name: str, data_name: str, token: int) -> str:
    model_short = model_name.split("/")[-1]
    return f"baseline_ranks_{model_short}_{data_name}_token{token}.pkl"


def get_baseline_entropies_filename(model_name: str, data_name: str, token: int) -> str:
    model_short = model_name.split("/")[-1]
    return f"baseline_entropies_{model_short}_{data_name}_token{token}.pkl"


def save_rank_correlation_result(result: RankCorrelationResult, output_dir: str,
                                  top_k: Optional[int] = None) -> str:
    num_pcs = result.num_pcs if result.num_pcs is not None else 0
    config = result.config if isinstance(result.config, dict) else {}
    filename = get_rank_result_filename(
        result.model_name, result.data_name, result.perturbation_type,
        result.perturb_layer, result.perturb_token, result.perturb_magnitude, num_pcs,
        normalize_by_diff=config.get("normalize_by_diff", False),
        no_normalization=config.get("no_normalization", False),
        top_k=top_k,
    )
    filepath = os.path.join(output_dir, filename)
    os.makedirs(output_dir, exist_ok=True)
    with open(filepath, "wb") as f:
        pickle.dump(asdict(result), f)
    print(f"Saved: {filepath}")
    return filepath


def load_rank_correlation_result(output_dir: str, model_name: str, data_name: str,
                                  perturb_type: str, layer: int, token: int,
                                  magnitude: float, num_pcs: int,
                                  normalize_by_diff: bool = False,
                                  no_normalization: bool = False,
                                  top_k: Optional[int] = None) -> dict:
    if perturb_type in ("prev", "rand"):
        num_pcs = 0
    filename = get_rank_result_filename(
        model_name, data_name, perturb_type, layer, token, magnitude, num_pcs,
        normalize_by_diff=normalize_by_diff, no_normalization=no_normalization, top_k=top_k,
    )
    filepath = os.path.join(output_dir, filename)
    with open(filepath, "rb") as f:
        return pickle.load(f)


def save_baseline_ranks(ranks: torch.Tensor, model_name: str, data_name: str,
                         token: int, output_dir: str) -> str:
    filename = get_baseline_ranks_filename(model_name, data_name, token)
    filepath = os.path.join(output_dir, filename)
    os.makedirs(output_dir, exist_ok=True)
    with open(filepath, "wb") as f:
        pickle.dump({"model_name": model_name, "data_name": data_name,
                      "token_idx": token, "ranks": ranks}, f)
    return filepath


def load_baseline_ranks(model_name: str, data_name: str, token: int,
                         output_dir: str) -> torch.Tensor:
    filename = get_baseline_ranks_filename(model_name, data_name, token)
    filepath = os.path.join(output_dir, filename)
    with open(filepath, "rb") as f:
        data = pickle.load(f)
    return data["ranks"]


def save_baseline_entropies(entropies: torch.Tensor, model_name: str, data_name: str,
                             token: int, output_dir: str) -> str:
    filename = get_baseline_entropies_filename(model_name, data_name, token)
    filepath = os.path.join(output_dir, filename)
    os.makedirs(output_dir, exist_ok=True)
    with open(filepath, "wb") as f:
        pickle.dump({"model_name": model_name, "data_name": data_name,
                      "token_idx": token, "entropies": entropies}, f)
    return filepath


def load_baseline_entropies(model_name: str, data_name: str, token: int,
                             output_dir: str) -> torch.Tensor:
    filename = get_baseline_entropies_filename(model_name, data_name, token)
    filepath = os.path.join(output_dir, filename)
    with open(filepath, "rb") as f:
        data = pickle.load(f)
    return data["entropies"]


def compute_logit_ranks(logits: torch.Tensor, token_idx: int) -> torch.Tensor:
    """Compute rank ordering of logits at a specific token position.
    Rank 1 = highest logit."""
    token_logits = logits[..., token_idx, :]
    sorted_indices = torch.argsort(token_logits, dim=-1, descending=True)
    ranks = torch.argsort(sorted_indices, dim=-1).int() + 1
    return ranks


def compute_spearman_rho(ranks_a: torch.Tensor, ranks_b: torch.Tensor,
                          top_k: Optional[int] = None) -> torch.Tensor:
    """Spearman rank correlation between two rank tensors."""
    if top_k is None:
        n = ranks_a.shape[-1]
        d = ranks_a.float() - ranks_b.float()
        d_sq_sum = (d ** 2).sum(dim=-1)
        return 1.0 - 6.0 * d_sq_sum / (n * (n ** 2 - 1.0))

    mask = (ranks_a <= top_k)
    a = ranks_a.float() * mask
    b = ranks_b.float() * mask
    count = mask.float().sum(dim=-1)
    mean_a = a.sum(dim=-1) / count
    mean_b = b.sum(dim=-1) / count
    a_c = (ranks_a.float() - mean_a.unsqueeze(-1)) * mask
    b_c = (ranks_b.float() - mean_b.unsqueeze(-1)) * mask
    cov = (a_c * b_c).sum(dim=-1)
    std_a = (a_c ** 2).sum(dim=-1).sqrt()
    std_b = (b_c ** 2).sum(dim=-1).sqrt()
    return cov / (std_a * std_b + 1e-12)


@torch.no_grad()
def compute_baseline_logit_ranks(model: HookedTransformer, tokens: torch.Tensor,
                                   token_idx: int, batch_size: int = 512) -> torch.Tensor:
    """Compute baseline (unperturbed) logit ranks at a specific token position."""
    all_ranks = []
    for i in tqdm(range(0, tokens.shape[0], batch_size), desc="Computing baseline ranks"):
        sl = slice(i, min(i + batch_size, tokens.shape[0]))
        batch = tokens[sl].to(model.cfg.device)
        logits = model.run_with_hooks(batch, return_type="logits").detach().cpu().float()
        ranks = compute_logit_ranks(logits, token_idx)
        all_ranks.append(ranks)
        model.reset_hooks()
    return torch.cat(all_ranks, dim=0)


@torch.no_grad()
def run_rank_correlation_experiment(
    model: HookedTransformer,
    tokens: torch.Tensor,
    perturbations: torch.Tensor,
    perturb_layer: int,
    perturb_token: int,
    baseline_ranks: torch.Tensor,
    perturb_magnitude: float = 0.1,
    batch_size: int = 512,
    perturbation_batch_size: int = 8,
    normalize_by_diff: bool = False,
    no_normalization: bool = False,
    top_k: Optional[int] = None,
    baseline_entropies: Optional[torch.Tensor] = None,
) -> dict:
    """Run perturbation experiment computing Spearman rank correlation with baseline.

    Returns:
        dict with "spearman_rhos" and optionally "delta_entropies".
    """
    assert not (normalize_by_diff and no_normalization)
    N, T = tokens.shape
    num_perturbations = perturbations.shape[0]
    per_sample = (perturbations.dim() == 3)
    dev = model.cfg.device
    d_model = model.cfg.d_model
    rank_token = perturb_token + 1

    if rank_token >= T:
        raise ValueError(f"rank_token {rank_token} must be < sequence length {T}")

    spearman_rhos = np.zeros((num_perturbations, N), dtype=np.float32)
    delta_entropies = np.zeros((num_perturbations, N), dtype=np.float32) if baseline_entropies is not None else None

    cached_resid = None
    if not per_sample and perturb_layer > 0:
        cached_resid = cache_resid_pre_at_layer(model, tokens, perturb_layer, batch_size)

    act_name = resid_act_name(model, perturb_layer)

    def _apply_pert(activations, pvec):
        pvec = pvec.to(activations.device)
        if no_normalization:
            activations[:, perturb_token, :] += pvec * perturb_magnitude
        elif normalize_by_diff:
            norms = (activations[:, perturb_token, :] - activations[:, perturb_token - 1, :]).norm(dim=-1, keepdim=True)
            activations[:, perturb_token, :] += pvec * norms * perturb_magnitude
        else:
            norms = activations[:, perturb_token, :].norm(dim=-1, keepdim=True)
            activations[:, perturb_token, :] += pvec * norms * perturb_magnitude
        return activations

    for pert_start in tqdm(range(0, num_perturbations, perturbation_batch_size), desc="Rank correlation"):
        pert_end = min(pert_start + perturbation_batch_size, num_perturbations)
        num_pert_in_batch = pert_end - pert_start

        for i in range(0, N, batch_size):
            sl = slice(i, min(i + batch_size, N))
            batch = tokens[sl].to(dev)
            bs_actual = sl.stop - sl.start
            batch_expanded = batch.unsqueeze(0).expand(num_pert_in_batch, -1, -1).reshape(-1, T)

            if per_sample:
                pert_vecs_flat = perturbations[pert_start:pert_end, sl, :].reshape(-1, d_model)

                def ps_hook(input, hook, _pvf=pert_vecs_flat):
                    return _apply_pert(input, _pvf)

                logits = model.run_with_hooks(batch_expanded, return_type="logits",
                                              fwd_hooks=[(act_name, ps_hook)])
                model.reset_hooks()
            else:
                pert_vecs_expanded = perturbations[pert_start:pert_end].unsqueeze(1).expand(-1, bs_actual, -1).reshape(-1, d_model)

                if cached_resid is not None:
                    cached_batch = cached_resid[sl].unsqueeze(0).expand(num_pert_in_batch, -1, -1, -1)
                    cached_batch = cached_batch.reshape(-1, T, d_model).clone()
                    _apply_pert(cached_batch, pert_vecs_expanded)
                    logits = forward_from_layer(model, cached_batch, perturb_layer)
                else:
                    def g_hook(input, hook, _pve=pert_vecs_expanded):
                        return _apply_pert(input, _pve)

                    logits = model.run_with_hooks(batch_expanded, return_type="logits",
                                                  fwd_hooks=[(act_name, g_hook)])
                    model.reset_hooks()

            logits = logits.detach().cpu().reshape(num_pert_in_batch, bs_actual, T, -1).float()
            perturbed_ranks = compute_logit_ranks(logits, rank_token)
            baseline_batch = baseline_ranks[sl]
            rhos = compute_spearman_rho(perturbed_ranks, baseline_batch.unsqueeze(0), top_k=top_k)
            spearman_rhos[pert_start:pert_end, sl.start:sl.stop] = rhos.numpy()

            if baseline_entropies is not None:
                ent_logits = logits[:, :, rank_token, :]
                probs = torch.softmax(ent_logits, dim=-1)
                perturbed_ent = compute_entropy(probs)
                base_ent_batch = baseline_entropies[sl.start:sl.stop]
                delta_ent = perturbed_ent - base_ent_batch.view(1, -1)
                delta_entropies[pert_start:pert_end, sl.start:sl.stop] = delta_ent.numpy()

            del logits, perturbed_ranks

    result = {"spearman_rhos": spearman_rhos}
    if delta_entropies is not None:
        result["delta_entropies"] = delta_entropies
    return result
