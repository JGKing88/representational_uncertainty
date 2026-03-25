"""Core perturbation experiment runner."""
import torch
import numpy as np
from dataclasses import dataclass, field
from typing import Optional
from tqdm import tqdm
import transformer_lens.utils as tl_utils
from transformer_lens import HookedTransformer

from ..utils import compute_entropy, compute_kld, compute_curvature_from_activations
from .hooks import resid_act_name, cache_resid_pre_at_layer, forward_from_layer


@dataclass
class ExperimentResult:
    """Result from a single perturbation experiment."""
    config: dict
    model_name: str
    data_name: str
    perturbation_type: str
    perturb_layer: int
    perturb_token: int
    perturb_magnitude: float
    timestamp: str

    entropies: torch.Tensor        # (P, N, T)
    klds: Optional[torch.Tensor]
    curvatures: np.ndarray         # (P, N, buffer*2-2)

    num_pcs: Optional[int] = None
    pre_norms: Optional[torch.Tensor] = None
    post_norms: Optional[torch.Tensor] = None
    pre_distances: Optional[torch.Tensor] = None
    post_distances: Optional[torch.Tensor] = None
    all_layer_curvatures: Optional[np.ndarray] = None
    all_layer_norms: Optional[np.ndarray] = None
    all_layer_distances: Optional[np.ndarray] = None
    perturbation_vectors: Optional[torch.Tensor] = None


def run_perturbation_experiment(
    model: HookedTransformer,
    tokens: torch.Tensor,
    perturbations: torch.Tensor,
    perturb_layer: int,
    perturb_token: int,
    judge_probs: Optional[torch.Tensor] = None,
    perturb_magnitude: float = 0.1,
    batch_size: int = 512,
    perturbation_batch_size: int = 8,
    buffer: int = 5,
    collect_all_layer_curvatures: bool = True,
    return_perturbation_vectors: bool = False,
    normalize_by_diff: bool = False,
    no_normalization: bool = False,
) -> dict:
    """Run perturbation experiment with given perturbation vectors.

    Args:
        perturbations: (P, d_model) for global, or (P, N, d_model) for per-sample.
        perturbation_batch_size: Number of perturbations to process in parallel.
        normalize_by_diff: Scale by ||act[t] - act[t-1]|| instead of ||act[t]||.
        no_normalization: Don't scale by activation norm at all.

    Returns:
        dict with: entropies, klds, curvatures, pre/post norms/distances,
                   all_layer_curvatures/norms/distances (if requested).
    """
    assert not (normalize_by_diff and no_normalization), \
        "normalize_by_diff and no_normalization cannot both be True"
    if perturb_token >= tokens.shape[1]:
        raise ValueError(f"perturb_token {perturb_token} >= sequence length {tokens.shape[1]}")
    if perturb_layer > model.cfg.n_layers:
        raise ValueError(f"perturb_layer {perturb_layer} > n_layers {model.cfg.n_layers}")
    if perturb_token - buffer < 0:
        raise ValueError(f"perturb_token - buffer = {perturb_token - buffer} < 0")

    N, T = tokens.shape
    num_perturbations = perturbations.shape[0]
    per_sample = (perturbations.dim() == 3)
    device = model.cfg.device
    d_model = model.cfg.d_model
    n_layers = model.cfg.n_layers
    num_layers_after = n_layers - perturb_layer

    # Preallocate outputs
    entropies = torch.zeros(num_perturbations, N, T)
    klds = torch.zeros(num_perturbations, N, T) if judge_probs is not None else None
    curvatures = np.zeros((num_perturbations, N, buffer * 2 - 2))
    pre_norms = torch.zeros(num_perturbations, N)
    post_norms = torch.zeros(num_perturbations, N)
    can_compute_distances = (perturb_token + 1 < T)
    pre_distances = torch.full((num_perturbations, N), float("nan"))
    post_distances = torch.full((num_perturbations, N), float("nan"))

    all_layer_curvatures = (
        np.zeros((num_perturbations, N, num_layers_after, buffer * 2 - 2), dtype=np.float32)
        if collect_all_layer_curvatures else None
    )
    all_layer_norms = (
        np.zeros((num_perturbations, N, num_layers_after), dtype=np.float32)
        if collect_all_layer_curvatures else None
    )
    all_layer_distances = (
        np.full((num_perturbations, N, num_layers_after), float("nan"), dtype=np.float32)
        if collect_all_layer_curvatures else None
    )

    # Cache base activations for global perturbations at deep layers
    cached_resid = None
    if not per_sample and perturb_layer > 0:
        cached_resid = cache_resid_pre_at_layer(model, tokens, perturb_layer, batch_size)

    act_name = resid_act_name(model, perturb_layer)

    def _make_alc_hook(k, _ps, _pe, _sl, _np, _bs, _T, _d, _buf, _pt, _cd):
        """Factory for all-layer curvature/norm/distance hooks."""
        def _hook(value, hook):
            resid_4d = value.detach().cpu().reshape(_np, _bs, _T, _d)
            buf_acts = resid_4d[:, :, _pt - _buf:_pt + _buf, :]
            all_layer_curvatures[_ps:_pe, _sl.start:_sl.stop, k, :] = \
                compute_curvature_from_activations(buf_acts).numpy()
            all_layer_norms[_ps:_pe, _sl.start:_sl.stop, k] = \
                resid_4d[:, :, _pt, :].norm(dim=-1).numpy()
            if _cd:
                all_layer_distances[_ps:_pe, _sl.start:_sl.stop, k] = \
                    (resid_4d[:, :, _pt + 1, :] - resid_4d[:, :, _pt, :]).norm(dim=-1).numpy()
        return _hook

    def _apply_perturbation_inplace(activations, pert_vecs_flat):
        """Apply perturbation to activations at perturb_token in-place."""
        pert_vecs_flat = pert_vecs_flat.to(activations.device)
        if no_normalization:
            activations[:, perturb_token, :] += pert_vecs_flat * perturb_magnitude
        elif normalize_by_diff:
            norms = (activations[:, perturb_token, :] - activations[:, perturb_token - 1, :]).norm(dim=-1, keepdim=True)
            activations[:, perturb_token, :] += pert_vecs_flat * norms * perturb_magnitude
        else:
            norms = activations[:, perturb_token, :].norm(dim=-1, keepdim=True)
            activations[:, perturb_token, :] += pert_vecs_flat * norms * perturb_magnitude
        return activations

    def _record_norms_distances(activations, np_batch, bs_batch, pert_slice, sl):
        """Record pre/post norms and distances from a (P*B, T, d) tensor."""
        reshaped = activations.reshape(np_batch, bs_batch, T, -1)
        return (
            reshaped[:, :, perturb_token, :].norm(dim=-1).detach().cpu(),
            (reshaped[:, :, perturb_token + 1, :] - reshaped[:, :, perturb_token, :]).norm(dim=-1).detach().cpu()
            if can_compute_distances else None,
        )

    # Process perturbations in batches
    for pert_start in tqdm(range(0, num_perturbations, perturbation_batch_size), desc="Running perturbations"):
        pert_end = min(pert_start + perturbation_batch_size, num_perturbations)
        pert_slice = slice(pert_start, pert_end)
        num_pert_in_batch = pert_end - pert_start

        for i in range(0, N, batch_size):
            sl = slice(i, min(i + batch_size, N))
            batch = tokens[sl].to(device)
            batch_size_actual = sl.stop - sl.start
            batch_acts = torch.zeros(num_pert_in_batch, batch_size_actual, buffer * 2, d_model)
            batch_expanded = batch.unsqueeze(0).expand(num_pert_in_batch, -1, -1).reshape(-1, T)

            if per_sample:
                pert_vecs = perturbations[pert_start:pert_end, sl, :]
                pert_vecs_flat = pert_vecs.reshape(-1, d_model)

                _bpren = torch.zeros(num_pert_in_batch, batch_size_actual)
                _bpostn = torch.zeros(num_pert_in_batch, batch_size_actual)
                _bpred = torch.zeros(num_pert_in_batch, batch_size_actual)
                _bpostd = torch.zeros(num_pert_in_batch, batch_size_actual)

                def batched_ps_perturb(input, hook, _pvf=pert_vecs_flat,
                                       _pren=_bpren, _postn=_bpostn,
                                       _pred=_bpred, _postd=_bpostd,
                                       _np=num_pert_in_batch, _bs=batch_size_actual,
                                       _cd=can_compute_distances):
                    _pren[:] = input[:, perturb_token, :].norm(dim=-1).reshape(_np, _bs).detach().cpu()
                    if _cd:
                        _pred[:] = (input[:, perturb_token + 1, :] - input[:, perturb_token, :]).norm(dim=-1).reshape(_np, _bs).detach().cpu()
                    _apply_perturbation_inplace(input, _pvf)
                    _postn[:] = input[:, perturb_token, :].norm(dim=-1).reshape(_np, _bs).detach().cpu()
                    if _cd:
                        _postd[:] = (input[:, perturb_token + 1, :] - input[:, perturb_token, :]).norm(dim=-1).reshape(_np, _bs).detach().cpu()
                    return input

                def record_acts_ps(input, hook, _ba=batch_acts, _np=num_pert_in_batch, _bs=batch_size_actual):
                    reshaped = input.reshape(_np, _bs, T, -1)
                    _ba[:] = reshaped[:, :, perturb_token - buffer:perturb_token + buffer, :].detach().cpu()

                alc_hooks = []
                if collect_all_layer_curvatures:
                    for abs_l in range(perturb_layer, n_layers):
                        alc_hooks.append((
                            tl_utils.get_act_name("resid_pre", abs_l),
                            _make_alc_hook(abs_l - perturb_layer, pert_start, pert_end, sl,
                                           num_pert_in_batch, batch_size_actual,
                                           T, d_model, buffer, perturb_token, can_compute_distances),
                        ))

                fwd_hooks = [(act_name, batched_ps_perturb), (act_name, record_acts_ps)] + alc_hooks
                logits = model.run_with_hooks(batch_expanded, return_type="logits", fwd_hooks=fwd_hooks)
                model.reset_hooks()
                pre_norms[pert_slice, sl] = _bpren
                post_norms[pert_slice, sl] = _bpostn
                pre_distances[pert_slice, sl] = _bpred
                post_distances[pert_slice, sl] = _bpostd

            else:
                pert_vecs = perturbations[pert_slice]
                pert_vecs_expanded = pert_vecs.unsqueeze(1).expand(-1, batch_size_actual, -1).reshape(-1, d_model)

                if cached_resid is not None:
                    cached_batch = cached_resid[sl].unsqueeze(0).expand(num_pert_in_batch, -1, -1, -1)
                    cached_batch = cached_batch.reshape(-1, T, d_model).clone()

                    cb_pre = cached_batch.reshape(num_pert_in_batch, batch_size_actual, T, -1)
                    pre_norms[pert_slice, sl] = cb_pre[:, :, perturb_token, :].norm(dim=-1).detach().cpu()
                    if can_compute_distances:
                        pre_distances[pert_slice, sl] = (cb_pre[:, :, perturb_token + 1, :] - cb_pre[:, :, perturb_token, :]).norm(dim=-1).detach().cpu()

                    _apply_perturbation_inplace(cached_batch, pert_vecs_expanded)

                    cb_reshaped = cached_batch.reshape(num_pert_in_batch, batch_size_actual, T, -1)
                    post_norms[pert_slice, sl] = cb_reshaped[:, :, perturb_token, :].norm(dim=-1).detach().cpu()
                    if can_compute_distances:
                        post_distances[pert_slice, sl] = (cb_reshaped[:, :, perturb_token + 1, :] - cb_reshaped[:, :, perturb_token, :]).norm(dim=-1).detach().cpu()
                    batch_acts[:] = cb_reshaped[:, :, perturb_token - buffer:perturb_token + buffer, :].detach().cpu()

                    if collect_all_layer_curvatures:
                        def _cb(abs_l, resid_cpu,
                                _ps=pert_start, _pe=pert_end, _sl=sl,
                                _np=num_pert_in_batch, _bs=batch_size_actual,
                                _T=T, _d=d_model, _pl=perturb_layer, _buf=buffer, _pt=perturb_token,
                                _cd=can_compute_distances):
                            k = abs_l - _pl
                            resid_4d = resid_cpu.reshape(_np, _bs, _T, _d)
                            buf_acts = resid_4d[:, :, _pt - _buf:_pt + _buf, :]
                            all_layer_curvatures[_ps:_pe, _sl.start:_sl.stop, k, :] = \
                                compute_curvature_from_activations(buf_acts).numpy()
                            all_layer_norms[_ps:_pe, _sl.start:_sl.stop, k] = \
                                resid_4d[:, :, _pt, :].norm(dim=-1).numpy()
                            if _cd:
                                all_layer_distances[_ps:_pe, _sl.start:_sl.stop, k] = \
                                    (resid_4d[:, :, _pt + 1, :] - resid_4d[:, :, _pt, :]).norm(dim=-1).numpy()
                        logits = forward_from_layer(model, cached_batch, perturb_layer, layer_callback=_cb)
                    else:
                        logits = forward_from_layer(model, cached_batch, perturb_layer)
                else:
                    _bpren_g = torch.zeros(num_pert_in_batch, batch_size_actual)
                    _bpostn_g = torch.zeros(num_pert_in_batch, batch_size_actual)
                    _bpred_g = torch.zeros(num_pert_in_batch, batch_size_actual)
                    _bpostd_g = torch.zeros(num_pert_in_batch, batch_size_actual)

                    def batched_perturb(input, hook, _pve=pert_vecs_expanded,
                                        _pren=_bpren_g, _postn=_bpostn_g,
                                        _pred=_bpred_g, _postd=_bpostd_g,
                                        _np=num_pert_in_batch, _bs=batch_size_actual,
                                        _cd=can_compute_distances):
                        _pren[:] = input[:, perturb_token, :].norm(dim=-1).reshape(_np, _bs).detach().cpu()
                        if _cd:
                            _pred[:] = (input[:, perturb_token + 1, :] - input[:, perturb_token, :]).norm(dim=-1).reshape(_np, _bs).detach().cpu()
                        _apply_perturbation_inplace(input, _pve)
                        _postn[:] = input[:, perturb_token, :].norm(dim=-1).reshape(_np, _bs).detach().cpu()
                        if _cd:
                            _postd[:] = (input[:, perturb_token + 1, :] - input[:, perturb_token, :]).norm(dim=-1).reshape(_np, _bs).detach().cpu()
                        return input

                    def record_acts_global(input, hook, _ba=batch_acts, _np=num_pert_in_batch, _bs=batch_size_actual):
                        reshaped = input.reshape(_np, _bs, T, -1)
                        _ba[:] = reshaped[:, :, perturb_token - buffer:perturb_token + buffer, :].detach().cpu()

                    alc_hooks_g = []
                    if collect_all_layer_curvatures:
                        for abs_l in range(perturb_layer, n_layers):
                            alc_hooks_g.append((
                                tl_utils.get_act_name("resid_pre", abs_l),
                                _make_alc_hook(abs_l - perturb_layer, pert_start, pert_end, sl,
                                               num_pert_in_batch, batch_size_actual,
                                               T, d_model, buffer, perturb_token, can_compute_distances),
                            ))

                    fwd_hooks = [(act_name, batched_perturb), (act_name, record_acts_global)] + alc_hooks_g
                    logits = model.run_with_hooks(batch_expanded, return_type="logits", fwd_hooks=fwd_hooks)
                    model.reset_hooks()
                    pre_norms[pert_slice, sl] = _bpren_g
                    post_norms[pert_slice, sl] = _bpostn_g
                    pre_distances[pert_slice, sl] = _bpred_g
                    post_distances[pert_slice, sl] = _bpostd_g

            # Compute entropy/KLD
            logits = logits.reshape(num_pert_in_batch, batch_size_actual, T, -1).float()
            probs = torch.softmax(logits, dim=-1)
            entropies[pert_slice, sl, :] = compute_entropy(probs).cpu()
            if judge_probs is not None:
                judge_batch = judge_probs[sl].unsqueeze(0).expand(num_pert_in_batch, -1, -1, -1)
                klds[pert_slice, sl, :] = compute_kld(probs.cpu(), judge_batch)
            del logits, probs

            batch_curvatures = compute_curvature_from_activations(batch_acts)
            curvatures[pert_start:pert_end, sl.start:sl.stop, :] = batch_curvatures.numpy()

    out = {
        "entropies": entropies,
        "klds": klds,
        "curvatures": curvatures,
        "pre_norms": pre_norms,
        "post_norms": post_norms,
        "pre_distances": pre_distances,
        "post_distances": post_distances,
        "all_layer_curvatures": all_layer_curvatures,
        "all_layer_norms": all_layer_norms,
        "all_layer_distances": all_layer_distances,
    }
    if return_perturbation_vectors:
        out["perturbation_vectors"] = perturbations.cpu()
    return out
