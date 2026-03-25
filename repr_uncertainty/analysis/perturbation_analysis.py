import torch
import numpy as np
import matplotlib.pyplot as plt
import pickle
import os
from tqdm import tqdm
from typing import Optional, Tuple, Dict, List

from ..config import _output_dir, _data_dir
from ..perturbation.persistence import (
    get_result_filename,
    load_experiment_result,
)
from ..perturbation.rank_correlation import load_rank_correlation_result

torch.set_grad_enabled(False)

DEFAULT_OUTPUT_DIR = _output_dir()


# ---------- helpers ----------
def _slope_and_r(x: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (slope, Pearson r) for y ~ slope * x after centering."""
    dev = x.device
    x = x - x.mean()
    y = y - y.mean()
    denom = (x ** 2).sum()
    if denom <= 0 or torch.isnan(denom):
        return torch.tensor(float("nan"), device=dev), torch.tensor(float("nan"), device=dev)
    slope = (x * y).sum() / denom
    sx = torch.sqrt((x**2).sum())
    sy = torch.sqrt((y**2).sum())
    if sx == 0 or sy == 0:
        r = torch.tensor(float("nan"), device=dev)
    else:
        r = (x * y).sum() / (sx * sy)
    return slope, r

def per_sentence_stats(curv: torch.Tensor, ent: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-sentence slope and Pearson r across G perturbations. Returns [N] tensors (NaN sentences dropped)."""
    assert curv.shape == ent.shape and curv.dim() == 2
    G, N = curv.shape
    slopes, rs = [], []
    for i in range(N):
        s, r = _slope_and_r(curv[:, i], ent[:, i])
        slopes.append(s); rs.append(r)
    slopes = torch.stack(slopes)
    rs = torch.stack(rs)
    mask = ~(torch.isnan(slopes) | torch.isnan(rs))
    return slopes[mask], rs[mask]

def bootstrap_mean_ci_fisher_r(rs: torch.Tensor, B: int = 2000, alpha: float = 0.05, seed: Optional[int] = 0):
    """
    Bootstrap CI for the mean correlation across sentences using Fisher z-transform.
    Returns:
        mean_r, (lo_r, hi_r), boot_means_r, (lo_z, hi_z)
    """
    eps = 1e-7
    rs = rs.clamp(min=-1+eps, max=1-eps)
    z = torch.atanh(rs)

    n = z.numel()
    mean_z = z.mean()

    g = torch.Generator(device=z.device).manual_seed(seed) if seed is not None else None
    idx = torch.randint(0, n, (B, n), device=z.device, generator=g)
    boot_means_z = z[idx].mean(dim=1)

    q = torch.tensor([alpha/2, 1-alpha/2], device=z.device, dtype=z.dtype)
    lo_z, hi_z = torch.quantile(boot_means_z, q)

    mean_r = torch.tanh(mean_z)
    lo_r, hi_r = torch.tanh(lo_z), torch.tanh(hi_z)
    boot_means_r = torch.tanh(boot_means_z)
    return mean_r, (lo_r, hi_r), boot_means_r, (lo_z, hi_z)

def bootstrap_mean_ci(x: torch.Tensor, B: int = 2000, alpha: float = 0.05, seed: Optional[int] = 0):
    """Generic bootstrap CI for mean (used for slopes)."""
    g = torch.Generator(device=x.device).manual_seed(seed) if seed is not None else None
    n = x.numel()
    mean_hat = x.mean()
    idx = torch.randint(0, n, (B, n), device=x.device, generator=g)
    boot_means = x[idx].mean(dim=1)
    q = torch.tensor([alpha/2, 1-alpha/2], device=x.device, dtype=boot_means.dtype)
    lo, hi = torch.quantile(boot_means, q)
    return mean_hat, (lo, hi), boot_means

def distribution_quantiles(x: torch.Tensor, alpha: float = 0.05):
    """Descriptive central interval of the per-sentence distribution (not a CI on the mean)."""
    q = torch.tensor([alpha/2, 1-alpha/2], device=x.device, dtype=x.dtype)
    lo, hi = torch.quantile(x, q)
    return lo, hi

# ---------- extreme selection ----------
def _select_extreme_indices(curv: torch.Tensor, *, mode: str, k: int) -> torch.Tensor:
    """
    Returns gather indices of shape [K, N] for selecting rows per sentence.
    mode:
      - 'abs_topk': top-k by |curv|
      - 'tails_topk': k lowest and k highest (K = 2k). Requires 2k <= G.
    """
    G, N = curv.shape
    if mode == "abs_topk":
        idx = torch.topk(curv.abs(), k=k, dim=0, largest=True).indices  # [k, N]
        return idx
    elif mode == "tails_topk":
        if 2 * k > G:
            raise ValueError(f"tails_topk requires 2k <= G (got G={G}, k={k}).")
        hi_idx = torch.topk(curv, k=k, dim=0, largest=True).indices     # [k, N]
        lo_idx = torch.topk(curv, k=k, dim=0, largest=False).indices    # [k, N]
        return torch.cat([lo_idx, hi_idx], dim=0)                        # [2k, N]
    elif mode == "tails_bottomk":
        if 2 * k > G:
            raise ValueError(f"tails_bottomk requires 2k <= G (got G={G}, k={k}).")
        idx = torch.topk(curv.abs(), k=k*2, dim=0, largest=False).indices    # [k, N]
        return idx
    else:
        raise ValueError("extreme_selection['mode'] must be 'abs_topk' or 'tails_topk'.")

def _apply_indices(t: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    # t: [G, N], idx: [K, N] (row indices per column)
    N = t.shape[1]
    arangeN = torch.arange(N, device=t.device).unsqueeze(0).expand(idx.size(0), N)
    return t[idx, arangeN]  # [K, N]

# ---------- permutation ----------
def _permute_within_sentence(curv: torch.Tensor) -> torch.Tensor:
    G, N = curv.shape
    perm = torch.stack([torch.randperm(G, device=curv.device) for _ in range(N)], dim=1)
    return curv.gather(dim=0, index=perm)

def permutation_null(
    curv: torch.Tensor,
    ent: torch.Tensor,
    B: int,
    extreme_selection: Optional[Dict] = None,
    seed: Optional[int] = 0
):
    """Null for mean slope and mean r (Fisher-z aggregated) via within-sentence permutation of curvature."""
    if seed is not None:
        torch.manual_seed(seed)
    dev = curv.device
    null_slopes = torch.empty(B, device=dev)
    null_mean_r = torch.empty(B, device=dev)

    for b in tqdm(range(B)):
        curv_perm = _permute_within_sentence(curv)
        if extreme_selection is not None:
            idx = _select_extreme_indices(curv_perm, **extreme_selection)
            curv_use = _apply_indices(curv_perm, idx)
            ent_use  = _apply_indices(ent, idx)
        else:
            curv_use, ent_use = curv_perm, ent

        s, r = per_sentence_stats(curv_use, ent_use)
        null_slopes[b] = s.mean() if s.numel() > 0 else torch.tensor(0.0, device=dev)

        # Fisher z-transform for mean r
        eps = 1e-7
        r = r.clamp(min=-1+eps, max=1-eps)
        mean_z = torch.atanh(r).mean()
        null_mean_r[b] = torch.tanh(mean_z)

    return null_slopes, null_mean_r

def permutation_pvalues(obs: torch.Tensor, null: torch.Tensor, two_sided: bool = False):
    B = null.numel()
    if two_sided:
        k = (null.abs() >= obs.abs()).sum().item()
    else:
        k = (null >= obs).sum().item()
    return (1 + k) / (B + 1)

# ---------- main ----------
def analyze_curvature_entropy(
    curv: torch.Tensor,
    ent: torch.Tensor,
    *,
    extreme_selection: Optional[Dict] = None,  # e.g., {"mode":"tails_topk","k":2} or {"mode":"abs_topk","k":3}
    B_perm: int = 2000,
    B_boot: int = 2000,
    alpha: float = 0.05,
    seed: Optional[int] = 0,
    make_plots: bool = True
):
    """
    Full analysis with optional extreme-curvature selection applied consistently
    in both observed stats and permutation null. Uses Pearson r (signed correlation).
    """
    assert curv.shape == ent.shape and curv.dim() == 2
    curv = curv.float(); ent = ent.float()

    # Selection on observed data
    if extreme_selection is not None:
        idx = _select_extreme_indices(curv, **extreme_selection)
        curv_use = _apply_indices(curv, idx)
        ent_use  = _apply_indices(ent,  idx)
    else:
        curv_use, ent_use = curv, ent

    # Per-sentence stats
    slopes, rs = per_sentence_stats(curv_use, ent_use)

    # CIs for means
    mean_slope, (slope_lo, slope_hi), slope_boot = bootstrap_mean_ci(slopes, B=B_boot, alpha=alpha, seed=seed)
    mean_r, (r_lo, r_hi), r_boot, r_ci_z = bootstrap_mean_ci_fisher_r(
        rs, B=B_boot, alpha=alpha, seed=(seed+1 if seed is not None else None)
    )

    # Descriptive distribution intervals (not CIs on mean)
    slope_d_lo, slope_d_hi = distribution_quantiles(slopes, alpha=alpha)
    r_d_lo, r_d_hi = distribution_quantiles(rs, alpha=alpha)

    # Permutation nulls & p-values
    null_slopes, null_mean_r = permutation_null(curv, ent, B=B_perm, extreme_selection=extreme_selection, seed=seed)
    p_slope_two = permutation_pvalues(mean_slope, null_slopes, two_sided=True)
    p_r_two     = permutation_pvalues(mean_r,     null_mean_r, two_sided=True)

    # Summary
    print("\n=== Per-sentence means (after selection) ===")
    print(f"Mean slope: {mean_slope.item():.4f}  (bootstrap {int((1-alpha)*100)}% CI: [{slope_lo.item():.4f}, {slope_hi.item():.4f}])")
    print(f"Mean r    : {mean_r.item():.4f}  (bootstrap {int((1-alpha)*100)}% CI: [{r_lo.item():.4f}, {r_hi.item():.4f}])")
    print("\nPer-sentence distribution (central interval)")
    print(f"Slope {int((1-alpha)*100)}% interval: [{slope_d_lo.item():.4f}, {slope_d_hi.item():.4f}]")
    print(f"r     {int((1-alpha)*100)}% interval: [{r_d_lo.item():.4f}, {r_d_hi.item():.4f}]")
    print("\nPermutation tests on mean effects (selection mirrored in null)")
    print(f"Mean slope: p(two-sided) = {p_slope_two:.4g}")
    print(f"Mean r    : p(two-sided) = {p_r_two:.4g}")

    # Package results
    results = {
        "per_sentence": {"slopes": slopes, "r": rs},
        "mean": {
            "slope": {"estimate": mean_slope, "ci": (slope_lo, slope_hi), "boot": slope_boot},
            "r":     {"estimate": mean_r,     "ci": (r_lo,    r_hi),      "boot": r_boot, "ci_z": r_ci_z},
        },
        "distribution_intervals": {"slope": (slope_d_lo, slope_d_hi), "r": (r_d_lo, r_d_hi)},
        "permutation": {
            "null_mean_slopes": null_slopes,
            "null_mean_r": null_mean_r,
            "p_slope_two_sided": p_slope_two,
            "p_r_two_sided": p_r_two,
        },
        "selection": extreme_selection
    }

    # Optional diagnostic plots
    if make_plots:
        plt.figure(); plt.hist(slopes.cpu().numpy(), bins=30)
        plt.axvline(mean_slope.item(), linestyle='-', label='mean', linewidth=1)
        plt.axvline(slope_lo.item(), linestyle='--', label='mean CI', linewidth=1)
        plt.axvline(slope_hi.item(), linestyle='--', linewidth=1)
        plt.axvline(0, color='k', linestyle=':', linewidth=1)
        plt.title("Per-sentence slopes"); plt.legend(); plt.xlabel("Slope (curv → ent)"); plt.ylabel("Count"); plt.show()

        plt.figure(); plt.hist(rs.cpu().numpy(), bins=30)
        plt.axvline(mean_r.item(), linestyle='-', label='mean (Fisher-z)', linewidth=1)
        plt.axvline(r_lo.item(), linestyle='--', label='mean CI', linewidth=1)
        plt.axvline(r_hi.item(), linestyle='--', linewidth=1)
        plt.axvline(0, color='k', linestyle=':', linewidth=1)
        plt.title("Per-sentence Pearson r"); plt.legend(); plt.xlabel("r"); plt.ylabel("Count"); plt.show()

    return results


# ---------- importance reweighting ----------

def weighted_pearson_r(x: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Weighted Pearson correlation. x, y, w are 1-D tensors of same length."""
    eps = 1e-12
    w = w / w.sum()
    mx = (w * x).sum()
    my = (w * y).sum()
    dx = x - mx
    dy = y - my
    cov = (w * dx * dy).sum()
    sx = torch.sqrt((w * dx ** 2).sum())
    sy = torch.sqrt((w * dy ** 2).sum())
    return cov / (sx * sy + eps)


def partial_pearson_r(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Pearson r(x, y | z) — correlation after regressing out z."""
    z_c = z - z.mean()
    denom = (z_c ** 2).sum() + 1e-12
    rx = x - z_c * (x * z_c).sum() / denom
    ry = y - z_c * (y * z_c).sum() / denom
    return _slope_and_r(rx, ry)[1]


def weighted_partial_pearson_r(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Weighted partial correlation: r(x, y | z) with importance weights."""
    w_n = w / w.sum()
    mz = (w_n * z).sum()
    dz = z - mz
    denom = (w_n * dz**2).sum() + 1e-12
    beta_x = (w_n * x * dz).sum() / denom
    beta_y = (w_n * y * dz).sum() / denom
    return weighted_pearson_r(x - beta_x * dz, y - beta_y * dz, w)


def _load_delta_curv_ent(
    model_name: str,
    data_name: str,
    perturbation_type: str,
    perturb_layer: int,
    perturb_token: int,
    perturb_magnitude: float,
    num_pcs: int,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    layer_k: int = 0,
    normalize_by_diff: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    Load experiment results and return (delta_curv, delta_ent, delta_norms, delta_distances).

    delta_norms and delta_distances are None if not available (old experiments).
    Refactored from duplicated logic in get_correlation_ci.
    Raises FileNotFoundError if data is missing.
    """
    result = load_experiment_result(
        output_dir, model_name, data_name, perturbation_type,
        perturb_layer, perturb_token, perturb_magnitude, num_pcs,
        normalize_by_diff=normalize_by_diff,
    )

    entropies = result["entropies"]

    if layer_k == 0:
        curvatures = result["curvatures"]
    else:
        alc = result.get("all_layer_curvatures")
        if alc is None:
            raise KeyError(f"layer_k={layer_k} requested but result has no all_layer_curvatures")
        curvatures = alc[:, :, layer_k, :]

    if isinstance(entropies, np.ndarray):
        entropies = torch.tensor(entropies)
    if isinstance(curvatures, np.ndarray):
        curvatures = torch.tensor(curvatures)

    ent = entropies[:, :, perturb_token + 1].float()
    curv = curvatures[:, :, 3:5].mean(dim=-1).float()

    # Subtract original curvatures
    base_path = _data_dir()
    with open(f"{base_path}/{data_name}/{model_name}_curvatures.pkl", "rb") as f:
        original_curvatures = pickle.load(f)

    n_samples = curv.shape[1]
    original_context_curvatures = np.array([
        np.mean(original_curvatures[i][perturb_layer + layer_k][perturb_token - 2:perturb_token])
        for i in range(n_samples)
    ])
    curv = curv - np.expand_dims(original_context_curvatures, axis=0)

    # Subtract original entropies
    with open(f"{base_path}/{data_name}/{model_name}_entropies.pkl", "rb") as f:
        original_entropies = pickle.load(f)

    original_context_entropies = np.array([original_entropies[i][perturb_token + 1] for i in range(n_samples)])
    ent = ent - np.expand_dims(original_context_entropies, axis=0)

    # Ensure tensors
    if not isinstance(curv, torch.Tensor):
        curv = torch.tensor(curv).float()
    if not isinstance(ent, torch.Tensor):
        ent = torch.tensor(ent).float()

    # Load confound variables if available
    delta_norms = None
    delta_distances = None
    if "pre_norms" in result and result["pre_norms"] is not None:
        pre_n = result["pre_norms"]
        post_n = result["post_norms"]
        if isinstance(pre_n, np.ndarray):
            pre_n = torch.tensor(pre_n)
        if isinstance(post_n, np.ndarray):
            post_n = torch.tensor(post_n)
        delta_norms = (post_n - pre_n).float()

    if "pre_distances" in result and result["pre_distances"] is not None:
        pre_d = result["pre_distances"]
        post_d = result["post_distances"]
        if isinstance(pre_d, np.ndarray):
            pre_d = torch.tensor(pre_d)
        if isinstance(post_d, np.ndarray):
            post_d = torch.tensor(post_d)
        delta_distances = (post_d - pre_d).float()
        if torch.isnan(delta_distances).any():
            delta_distances = None

    return curv.float(), ent.float(), delta_norms, delta_distances


def build_reference_distribution(
    model_name: str,
    data_name: str,
    perturb_layers: List[int],
    perturb_tokens,
    perturb_magnitudes,
    num_pcs_list=None,
    num_bins: int = 50,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    layer_k: int = 0,
    normalize_by_diff: bool = True,
    reweight_by: str = "curv",
    perturbation_types: Optional[List[str]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Build the reference |delta_curv| or |delta_ent| distribution pooled across
    specified perturbation types, layers, and all (token, magnitude, num_pcs)
    combinations.

    Args:
        perturb_tokens: int or list of ints
        perturb_magnitudes: float or list of floats
        num_pcs_list: int or list of ints (used for non-rand/prev types)
        num_bins: number of histogram bins
        reweight_by: "curv" to use |delta_curv|, "ent" to use |delta_ent|
        perturbation_types: list of perturbation types to include in reference.
            Defaults to ["rand"] for backward compatibility.

    Returns:
        (bin_edges, ref_density) where bin_edges has shape (num_bins+1,)
        and ref_density has shape (num_bins,).
    """
    assert reweight_by in ("curv", "ent"), f"reweight_by must be 'curv' or 'ent', got '{reweight_by}'"

    if perturbation_types is None:
        perturbation_types = ["rand"]

    # Normalize to lists
    if not isinstance(perturb_tokens, (list, tuple)):
        perturb_tokens = [perturb_tokens]
    if not isinstance(perturb_magnitudes, (list, tuple)):
        perturb_magnitudes = [perturb_magnitudes]
    if num_pcs_list is None:
        num_pcs_list = [0]
    if not isinstance(num_pcs_list, (list, tuple)):
        num_pcs_list = [num_pcs_list]

    all_abs_vals = []
    for ptype in perturbation_types:
        for layer in perturb_layers:
            for token in perturb_tokens:
                for mag in perturb_magnitudes:
                    for pcs in num_pcs_list:
                        pcs_use = 0 if ptype in ("rand", "prev") else pcs
                        try:
                            curv, ent, _, _ = _load_delta_curv_ent(
                                model_name, data_name, ptype, layer,
                                token, mag, pcs_use,
                                output_dir=output_dir,
                                layer_k=layer_k,
                                normalize_by_diff=normalize_by_diff,
                            )
                            vals = ent if reweight_by == "ent" else curv
                            all_abs_vals.append(vals.abs().reshape(-1))
                        except FileNotFoundError:
                            continue
                        except (EOFError, Exception) as exc:
                            print(f"  [build_reference_distribution] WARNING: skipping {ptype} layer={layer} "
                                  f"token={token} mag={mag} pcs={pcs_use}: {type(exc).__name__}: {exc}")
                            continue

    if not all_abs_vals:
        raise RuntimeError(f"No data found for types={perturbation_types} at any (layer, token, magnitude) "
                           f"— cannot build reference distribution.")

    pooled = torch.cat(all_abs_vals)
    # Remove non-finite values
    pooled = pooled[torch.isfinite(pooled)]

    bin_edges = torch.linspace(pooled.min().item(), pooled.max().item(), steps=num_bins + 1)
    counts = torch.histc(pooled, bins=num_bins, min=bin_edges[0].item(), max=bin_edges[-1].item())
    # Normalize to density
    ref_density = counts / counts.sum()

    return bin_edges, ref_density


def compute_importance_weights(
    abs_curv: torch.Tensor,
    bin_edges: torch.Tensor,
    ref_density: torch.Tensor,
    max_weight_ratio: float = 10.0,
) -> torch.Tensor:
    """
    Compute per-perturbation importance weights so that the |delta_curv|
    distribution matches the reference.

    Args:
        abs_curv: |delta_curv| values, shape (P,) — one value per perturbation
                  (already averaged or selected across sentences as needed).
        bin_edges: shape (num_bins+1,) from build_reference_distribution.
        ref_density: shape (num_bins,) from build_reference_distribution.
        max_weight_ratio: clamp ratio to [1/max, max].

    Returns:
        weights tensor same shape as abs_curv.
    """
    num_bins = ref_density.shape[0]
    # Assign each value to a bin
    # torch.bucketize returns index in [0, num_bins]; clamp to valid range
    bin_idx = torch.bucketize(abs_curv, bin_edges[1:-1])  # [0, num_bins-1]
    bin_idx = bin_idx.clamp(0, num_bins - 1)

    # Compute type density from histogram
    type_counts = torch.histc(abs_curv, bins=num_bins,
                              min=bin_edges[0].item(), max=bin_edges[-1].item())
    type_density = type_counts / type_counts.sum()

    # Density ratio per bin
    eps = 1e-12
    ratio = ref_density / (type_density + eps)

    # Look up per-sample weight
    weights = ratio[bin_idx]

    # Clamp
    weights = weights.clamp(min=1.0 / max_weight_ratio, max=max_weight_ratio)

    return weights


def get_reweighted_correlation(
    model_name: str,
    data_name: str,
    perturbation_types: List[str],
    perturb_layers: List[int],
    perturb_token,
    perturb_magnitude,
    num_pcs,
    normalize_by_diff: bool = True,
    num_weight_bins: int = 50,
    max_weight_ratio: float = 10.0,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    B_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
    verbose: bool = False,
    layer_k: int = 0,
    reweight_by: str = "curv",
    ref_types: Optional[List[str]] = None,
    ref_layers: Optional[List[int]] = None,
    ref_tokens=None,
    ref_magnitudes=None,
    ref_num_pcs=None,
) -> Dict:
    """
    Main entry point for importance-reweighted correlation analysis.

    Reweights each (type, layer)'s perturbations so that the |delta_curv| or
    |delta_ent| distribution matches a common reference distribution.

    Args:
        reweight_by: "curv" to match |ΔC| distribution (default),
                     "ent" to match |ΔH| distribution.
        ref_types: perturbation types for reference distribution (default: ["rand"]).
        ref_layers: layers for reference distribution (default: perturb_layers).
        ref_tokens: tokens for reference (default: perturb_token).
        ref_magnitudes: magnitudes for reference (default: perturb_magnitude).
        ref_num_pcs: num_pcs for reference (default: num_pcs).

    perturb_token, perturb_magnitude, num_pcs can each be a scalar or a list.
    When lists, perturbations from all (token, magnitude, pcs) combos are
    pooled along the perturbation axis for each (type, layer, sentence).

    Returns dict with 'reference' info and 'results' nested by layer then type.
    """
    # Normalize to lists
    if not isinstance(perturb_token, (list, tuple)):
        perturb_token = [perturb_token]
    if not isinstance(perturb_magnitude, (list, tuple)):
        perturb_magnitude = [perturb_magnitude]
    if not isinstance(num_pcs, (list, tuple)):
        num_pcs = [num_pcs]

    # 1. Build reference distribution
    rw_label = "ΔH" if reweight_by == "ent" else "ΔC"
    r_types = ref_types if ref_types is not None else ["rand"]
    r_layers = ref_layers if ref_layers is not None else perturb_layers
    r_tokens = ref_tokens if ref_tokens is not None else perturb_token
    r_mags = ref_magnitudes if ref_magnitudes is not None else perturb_magnitude
    r_pcs = ref_num_pcs if ref_num_pcs is not None else num_pcs
    if verbose:
        print(f"Building reference |{rw_label}| distribution from types={r_types} × layers={list(r_layers)} ...")
    bin_edges, ref_density = build_reference_distribution(
        model_name, data_name, r_layers,
        r_tokens, r_mags,
        num_pcs_list=r_pcs, num_bins=num_weight_bins,
        output_dir=output_dir,
        layer_k=layer_k,
        normalize_by_diff=normalize_by_diff,
        reweight_by=reweight_by,
        perturbation_types=r_types,
    )

    results: Dict = {}

    for layer in perturb_layers:
        results[layer] = {}
        for ptype in perturbation_types:
            # Pool curv/ent across all (token, magnitude, pcs) combos
            curv_parts = []
            ent_parts = []
            dnorm_parts = []
            ddist_parts = []
            for token in perturb_token:
                for mag in perturb_magnitude:
                    for pcs in num_pcs:
                        pcs_use = 0 if ptype in ("rand", "prev") else pcs
                        try:
                            c, e, dn, dd = _load_delta_curv_ent(
                                model_name, data_name, ptype, layer,
                                token, mag, pcs_use,
                                output_dir=output_dir,
                                layer_k=layer_k,
                                normalize_by_diff=normalize_by_diff,
                            )
                            curv_parts.append(c)
                            ent_parts.append(e)
                            if dn is not None:
                                dnorm_parts.append(dn)
                            if dd is not None:
                                ddist_parts.append(dd)
                        except (FileNotFoundError, Exception) as exc:
                            if verbose:
                                print(f"  [{ptype} L{layer} tok={token} mag={mag} pcs={pcs_use}] skipped: {exc}")
                            continue

            if not curv_parts:
                if verbose:
                    print(f"  [{ptype} L{layer}] no data for any param combo, skipping")
                results[layer][ptype] = None
                continue

            # Truncate all parts to the minimum N (num samples) so they can be concatenated
            min_N = min(c.shape[1] for c in curv_parts)
            if any(c.shape[1] != min_N for c in curv_parts):
                if verbose:
                    sizes = [c.shape[1] for c in curv_parts]
                    print(f"  [{ptype} L{layer}] WARNING: mismatched N across param combos {sizes}, "
                          f"truncating to min N={min_N}")
                curv_parts = [c[:, :min_N] for c in curv_parts]
                ent_parts = [e[:, :min_N] for e in ent_parts]
                dnorm_parts = [d[:, :min_N] for d in dnorm_parts]
                ddist_parts = [d[:, :min_N] for d in ddist_parts]

            # Concatenate along perturbation axis (dim=0); all should share N
            curv = torch.cat(curv_parts, dim=0)  # (P_total, N)
            ent = torch.cat(ent_parts, dim=0)

            # Pool confound variables (only if all param combos have them)
            delta_norms = torch.cat(dnorm_parts, dim=0) if len(dnorm_parts) == len(curv_parts) else None
            delta_distances = torch.cat(ddist_parts, dim=0) if len(ddist_parts) == len(curv_parts) else None

            P, N = curv.shape
            print(f"  [{ptype} L{layer}] pooled curv/ent shape: ({P}, {N})  "
                  f"({len(curv_parts)} param combos)")

            # Check for degenerate data
            n_nan_curv = torch.isnan(curv).sum().item()
            n_nan_ent = torch.isnan(ent).sum().item()
            if n_nan_curv > 0 or n_nan_ent > 0:
                print(f"  [{ptype} L{layer}] WARNING: {n_nan_curv} NaN in curv, {n_nan_ent} NaN in ent")

            n_zero_var_curv = (curv.std(dim=0) == 0).sum().item()
            n_zero_var_ent = (ent.std(dim=0) == 0).sum().item()
            if n_zero_var_curv > 0 or n_zero_var_ent > 0:
                print(f"  [{ptype} L{layer}] WARNING: {n_zero_var_curv}/{N} sentences have zero-variance curv, "
                      f"{n_zero_var_ent}/{N} have zero-variance ent")

            # --- unweighted per-sentence r ---
            _, rs_uw = per_sentence_stats(curv, ent)

            if rs_uw.numel() > 0:
                mean_r_uw, (r_lo_uw, r_hi_uw), _, _ = bootstrap_mean_ci_fisher_r(
                    rs_uw, B=B_boot, alpha=alpha, seed=seed,
                )
            else:
                print(f"  [{ptype} L{layer}] WARNING: 0 valid sentences for unweighted r "
                      f"(all {N} sentences produced NaN correlations)")
                mean_r_uw = torch.tensor(float("nan"))
                r_lo_uw = r_hi_uw = torch.tensor(float("nan"))

            # --- weighted per-sentence r ---
            # Compute global type density, then look up per-perturbation weights
            rw_signal = ent if reweight_by == "ent" else curv
            abs_rw_all = rw_signal.abs()  # (P, N)
            num_bins_w = ref_density.shape[0]
            pooled_rw = abs_rw_all.reshape(-1)
            type_counts_w = torch.histc(pooled_rw, bins=num_bins_w,
                                        min=bin_edges[0].item(), max=bin_edges[-1].item())
            type_density_w = type_counts_w / type_counts_w.sum()
            eps_w = 1e-12
            ratio_w = ref_density / (type_density_w + eps_w)
            ratio_w = ratio_w.clamp(min=1.0 / max_weight_ratio, max=max_weight_ratio)

            rs_w = []
            eff_n_fracs = []
            for j in range(N):
                bin_idx_j = torch.bucketize(abs_rw_all[:, j], bin_edges[1:-1]).clamp(0, num_bins_w - 1)
                w_j = ratio_w[bin_idx_j]
                r_val = weighted_pearson_r(curv[:, j], ent[:, j], w_j)
                rs_w.append(r_val)
                # Per-sentence effective sample size
                w_j_norm = w_j / w_j.sum()
                eff_n_fracs.append(1.0 / (w_j_norm ** 2).sum().item() / P)
            rs_w = torch.stack(rs_w)
            eff_n_fracs = torch.tensor(eff_n_fracs)
            n_nan_w = torch.isnan(rs_w).sum().item()
            # Drop NaNs
            valid_mask = ~torch.isnan(rs_w)
            rs_w = rs_w[valid_mask]
            eff_n_fracs = eff_n_fracs[valid_mask]

            if rs_w.numel() > 0:
                if n_nan_w > 0:
                    print(f"  [{ptype} L{layer}] WARNING: {n_nan_w}/{N} sentences produced NaN weighted r (dropped)")
                mean_r_w, (r_lo_w, r_hi_w), _, _ = bootstrap_mean_ci_fisher_r(
                    rs_w, B=B_boot, alpha=alpha,
                    seed=(seed + 1 if seed is not None else None),
                )
            else:
                print(f"  [{ptype} L{layer}] WARNING: 0 valid sentences for weighted r "
                      f"(all {N} produced NaN)")
                mean_r_w = torch.tensor(float("nan"))
                r_lo_w = r_hi_w = torch.tensor(float("nan"))

            # Weight diagnostics (mean across sentences)
            eff_n_frac = eff_n_fracs.mean().item() if eff_n_fracs.numel() > 0 else float("nan")

            # --- partial correlations (controlling for confounds) ---
            partial_norm_entry = None
            partial_dist_entry = None
            partial_norm_rw_entry = None
            partial_dist_rw_entry = None

            if delta_norms is not None:
                rs_pn_uw = []
                rs_pn_w = []
                for j in range(N):
                    r_pn = partial_pearson_r(curv[:, j], ent[:, j], delta_norms[:, j])
                    rs_pn_uw.append(r_pn)
                    bin_idx_j = torch.bucketize(abs_rw_all[:, j], bin_edges[1:-1]).clamp(0, num_bins_w - 1)
                    w_j = ratio_w[bin_idx_j]
                    r_pn_w = weighted_partial_pearson_r(curv[:, j], ent[:, j], delta_norms[:, j], w_j)
                    rs_pn_w.append(r_pn_w)
                rs_pn_uw = torch.stack(rs_pn_uw)
                rs_pn_w = torch.stack(rs_pn_w)
                valid_uw = ~torch.isnan(rs_pn_uw)
                valid_w = ~torch.isnan(rs_pn_w)
                if valid_uw.sum() > 0:
                    mr, (lo, hi), _, _ = bootstrap_mean_ci_fisher_r(
                        rs_pn_uw[valid_uw], B=B_boot, alpha=alpha,
                        seed=seed + 2 if seed is not None else None)
                    partial_norm_entry = {"mean_r": mr.item(), "ci": (lo.item(), hi.item())}
                if valid_w.sum() > 0:
                    mr, (lo, hi), _, _ = bootstrap_mean_ci_fisher_r(
                        rs_pn_w[valid_w], B=B_boot, alpha=alpha,
                        seed=seed + 3 if seed is not None else None)
                    partial_norm_rw_entry = {"mean_r": mr.item(), "ci": (lo.item(), hi.item())}

            if delta_distances is not None:
                rs_pd_uw = []
                rs_pd_w = []
                for j in range(N):
                    r_pd = partial_pearson_r(curv[:, j], ent[:, j], delta_distances[:, j])
                    rs_pd_uw.append(r_pd)
                    bin_idx_j = torch.bucketize(abs_rw_all[:, j], bin_edges[1:-1]).clamp(0, num_bins_w - 1)
                    w_j = ratio_w[bin_idx_j]
                    r_pd_w = weighted_partial_pearson_r(curv[:, j], ent[:, j], delta_distances[:, j], w_j)
                    rs_pd_w.append(r_pd_w)
                rs_pd_uw = torch.stack(rs_pd_uw)
                rs_pd_w = torch.stack(rs_pd_w)
                valid_uw = ~torch.isnan(rs_pd_uw)
                valid_w = ~torch.isnan(rs_pd_w)
                if valid_uw.sum() > 0:
                    mr, (lo, hi), _, _ = bootstrap_mean_ci_fisher_r(
                        rs_pd_uw[valid_uw], B=B_boot, alpha=alpha,
                        seed=seed + 4 if seed is not None else None)
                    partial_dist_entry = {"mean_r": mr.item(), "ci": (lo.item(), hi.item())}
                if valid_w.sum() > 0:
                    mr, (lo, hi), _, _ = bootstrap_mean_ci_fisher_r(
                        rs_pd_w[valid_w], B=B_boot, alpha=alpha,
                        seed=seed + 5 if seed is not None else None)
                    partial_dist_rw_entry = {"mean_r": mr.item(), "ci": (lo.item(), hi.item())}

            entry = {
                "unweighted": {
                    "mean_r": mean_r_uw.item(),
                    "ci": (r_lo_uw.item(), r_hi_uw.item()),
                },
                "reweighted": {
                    "mean_r": mean_r_w.item(),
                    "ci": (r_lo_w.item(), r_hi_w.item()),
                },
                "weight_stats": {
                    "eff_n_frac": eff_n_frac,
                },
                "partial_norm": partial_norm_entry,
                "partial_dist": partial_dist_entry,
                "partial_norm_rw": partial_norm_rw_entry,
                "partial_dist_rw": partial_dist_rw_entry,
            }
            results[layer][ptype] = entry

            if verbose:
                print(
                    f"  [{ptype} L{layer}] "
                    f"uw r={entry['unweighted']['mean_r']:.4f} "
                    f"[{entry['unweighted']['ci'][0]:.4f}, {entry['unweighted']['ci'][1]:.4f}] | "
                    f"rw({reweight_by}) r={entry['reweighted']['mean_r']:.4f} "
                    f"[{entry['reweighted']['ci'][0]:.4f}, {entry['reweighted']['ci'][1]:.4f}] | "
                    f"eff_n={eff_n_frac:.2%}"
                )

    return {
        "reference": {
            "bin_edges": bin_edges,
            "density": ref_density,
        },
        "results": results,
    }


def get_reweighted_correlation_by_k(
    model_name: str,
    data_name: str,
    perturbation_types: List[str],
    start_layer: int,
    layers_k: List[int],
    perturb_token,
    perturb_magnitude,
    num_pcs,
    num_weight_bins: int = 50,
    max_weight_ratio: float = 10.0,
    reweight_by: str = "curv",
    output_dir: str = DEFAULT_OUTPUT_DIR,
    B_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
    verbose: bool = False,
    normalize_by_diff: bool = True,
    ref_types: Optional[List[str]] = None,
    ref_layers_k: Optional[List[int]] = None,
    ref_tokens=None,
    ref_magnitudes=None,
    ref_num_pcs=None,
) -> Dict:
    """
    Like get_reweighted_correlation, but sweeps over `layers_k` instead of `perturb_layers`.

    All data comes from a single set of .pkl files perturbed at `start_layer`.
    For each k in `layers_k`, reads all_layer_curvatures[:,:,k,:] as the curvature signal.

    Args:
        ref_types: perturbation types for reference distribution (default: ["rand"]).
        ref_layers_k: layers_k for reference (default: layers_k).
        ref_tokens: tokens for reference (default: perturb_token).
        ref_magnitudes: magnitudes for reference (default: perturb_magnitude).
        ref_num_pcs: num_pcs for reference (default: num_pcs).

    Returns dict with 'reference' info and 'results' nested by k then ptype.
    """
    # Normalize to lists
    if not isinstance(perturb_token, (list, tuple)):
        perturb_token = [perturb_token]
    if not isinstance(perturb_magnitude, (list, tuple)):
        perturb_magnitude = [perturb_magnitude]
    if not isinstance(num_pcs, (list, tuple)):
        num_pcs = [num_pcs]

    r_types = ref_types if ref_types is not None else ["rand"]
    r_layers_k = ref_layers_k if ref_layers_k is not None else layers_k
    r_tokens = ref_tokens if ref_tokens is not None else perturb_token
    r_mags = ref_magnitudes if ref_magnitudes is not None else perturb_magnitude
    r_pcs = ref_num_pcs if ref_num_pcs is not None else num_pcs
    if not isinstance(r_tokens, (list, tuple)):
        r_tokens = [r_tokens]
    if not isinstance(r_mags, (list, tuple)):
        r_mags = [r_mags]
    if not isinstance(r_pcs, (list, tuple)):
        r_pcs = [r_pcs]

    # Build reference distribution, pooling across all k in ref_layers_k
    rw_label = "ΔH" if reweight_by == "ent" else "ΔC"
    if verbose:
        print(f"Building reference |{rw_label}| distribution from types={r_types} × start_layer × k={list(r_layers_k)} ...")
    all_abs_curv_ref = []
    for r_ptype in r_types:
        for k in r_layers_k:
            for token in r_tokens:
                for mag in r_mags:
                    for pcs in r_pcs:
                        pcs_use = 0 if r_ptype in ("rand", "prev") else pcs
                        try:
                            curv_ref, ent_ref, _, _ = _load_delta_curv_ent(
                                model_name, data_name, r_ptype, start_layer,
                                token, mag, pcs_use,
                                output_dir=output_dir,
                                layer_k=k,
                                normalize_by_diff=normalize_by_diff,
                            )
                            vals_ref = ent_ref if reweight_by == "ent" else curv_ref
                            all_abs_curv_ref.append(vals_ref.abs().reshape(-1))
                        except Exception as exc:
                            print(f"  [get_reweighted_correlation_by_k] WARNING: skipping {r_ptype} k={k} "
                                  f"token={token} mag={mag} pcs={pcs_use}: {type(exc).__name__}: {exc}")
                            continue

    if not all_abs_curv_ref:
        raise RuntimeError(f"No data found for types={r_types} at any (k, token, magnitude) "
                           f"— cannot build reference distribution.")

    pooled_ref = torch.cat(all_abs_curv_ref)
    pooled_ref = pooled_ref[torch.isfinite(pooled_ref)]
    bin_edges = torch.linspace(pooled_ref.min().item(), pooled_ref.max().item(), steps=num_weight_bins + 1)
    counts = torch.histc(pooled_ref, bins=num_weight_bins, min=bin_edges[0].item(), max=bin_edges[-1].item())
    ref_density = counts / counts.sum()

    results: Dict = {}

    for k in layers_k:
        results[k] = {}
        for ptype in perturbation_types:
            curv_parts = []
            ent_parts = []
            dnorm_parts = []
            ddist_parts = []
            for token in perturb_token:
                for mag in perturb_magnitude:
                    for pcs in num_pcs:
                        pcs_use = 0 if ptype in ("rand", "prev") else pcs
                        try:
                            c, e, dn, dd = _load_delta_curv_ent(
                                model_name, data_name, ptype, start_layer,
                                token, mag, pcs_use,
                                output_dir=output_dir,
                                layer_k=k,
                                normalize_by_diff=normalize_by_diff,
                            )
                            curv_parts.append(c)
                            ent_parts.append(e)
                            if dn is not None:
                                dnorm_parts.append(dn)
                            if dd is not None:
                                ddist_parts.append(dd)
                        except (FileNotFoundError, KeyError, Exception) as exc:
                            if verbose:
                                print(f"  [{ptype} k={k} tok={token} mag={mag} pcs={pcs_use}] skipped: {exc}")
                            continue

            if not curv_parts:
                if verbose:
                    print(f"  [{ptype} k={k}] no data for any param combo, skipping")
                results[k][ptype] = None
                continue

            # Truncate all parts to the minimum N (num samples) so they can be concatenated
            min_N = min(c.shape[1] for c in curv_parts)
            if any(c.shape[1] != min_N for c in curv_parts):
                if verbose:
                    sizes = [c.shape[1] for c in curv_parts]
                    print(f"  [{ptype} k={k}] WARNING: mismatched N across param combos {sizes}, "
                          f"truncating to min N={min_N}")
                curv_parts = [c[:, :min_N] for c in curv_parts]
                ent_parts = [e[:, :min_N] for e in ent_parts]
                dnorm_parts = [d[:, :min_N] for d in dnorm_parts]
                ddist_parts = [d[:, :min_N] for d in ddist_parts]

            curv = torch.cat(curv_parts, dim=0)
            ent = torch.cat(ent_parts, dim=0)
            delta_norms = torch.cat(dnorm_parts, dim=0) if len(dnorm_parts) == len(curv_parts) else None
            delta_distances = torch.cat(ddist_parts, dim=0) if len(ddist_parts) == len(curv_parts) else None

            P, N = curv.shape
            print(f"  [{ptype} k={k}] pooled curv/ent shape: ({P}, {N})  ({len(curv_parts)} param combos)")

            n_nan_curv = torch.isnan(curv).sum().item()
            n_nan_ent = torch.isnan(ent).sum().item()
            if n_nan_curv > 0 or n_nan_ent > 0:
                print(f"  [{ptype} k={k}] WARNING: {n_nan_curv} NaN in curv, {n_nan_ent} NaN in ent")

            # --- unweighted per-sentence r ---
            _, rs_uw = per_sentence_stats(curv, ent)

            if rs_uw.numel() > 0:
                mean_r_uw, (r_lo_uw, r_hi_uw), _, _ = bootstrap_mean_ci_fisher_r(
                    rs_uw, B=B_boot, alpha=alpha, seed=seed,
                )
            else:
                print(f"  [{ptype} k={k}] WARNING: 0 valid sentences for unweighted r")
                mean_r_uw = torch.tensor(float("nan"))
                r_lo_uw = r_hi_uw = torch.tensor(float("nan"))

            # --- weighted per-sentence r ---
            rw_signal = ent if reweight_by == "ent" else curv
            abs_rw_all = rw_signal.abs()
            num_bins_w = ref_density.shape[0]
            pooled_rw = abs_rw_all.reshape(-1)
            type_counts_w = torch.histc(pooled_rw, bins=num_bins_w,
                                        min=bin_edges[0].item(), max=bin_edges[-1].item())
            type_density_w = type_counts_w / type_counts_w.sum()
            eps_w = 1e-12
            ratio_w = ref_density / (type_density_w + eps_w)
            ratio_w = ratio_w.clamp(min=1.0 / max_weight_ratio, max=max_weight_ratio)

            rs_w = []
            eff_n_fracs = []
            for j in range(N):
                bin_idx_j = torch.bucketize(abs_rw_all[:, j], bin_edges[1:-1]).clamp(0, num_bins_w - 1)
                w_j = ratio_w[bin_idx_j]
                r_val = weighted_pearson_r(curv[:, j], ent[:, j], w_j)
                rs_w.append(r_val)
                w_j_norm = w_j / w_j.sum()
                eff_n_fracs.append(1.0 / (w_j_norm ** 2).sum().item() / P)
            rs_w = torch.stack(rs_w)
            eff_n_fracs = torch.tensor(eff_n_fracs)
            n_nan_w = torch.isnan(rs_w).sum().item()
            valid_mask = ~torch.isnan(rs_w)
            rs_w = rs_w[valid_mask]
            eff_n_fracs = eff_n_fracs[valid_mask]

            if rs_w.numel() > 0:
                if n_nan_w > 0:
                    print(f"  [{ptype} k={k}] WARNING: {n_nan_w}/{N} sentences produced NaN weighted r (dropped)")
                mean_r_w, (r_lo_w, r_hi_w), _, _ = bootstrap_mean_ci_fisher_r(
                    rs_w, B=B_boot, alpha=alpha,
                    seed=(seed + 1 if seed is not None else None),
                )
            else:
                print(f"  [{ptype} k={k}] WARNING: 0 valid sentences for weighted r")
                mean_r_w = torch.tensor(float("nan"))
                r_lo_w = r_hi_w = torch.tensor(float("nan"))

            eff_n_frac = eff_n_fracs.mean().item() if eff_n_fracs.numel() > 0 else float("nan")

            # --- partial correlations (controlling for confounds) ---
            partial_norm_entry = None
            partial_dist_entry = None
            partial_norm_rw_entry = None
            partial_dist_rw_entry = None

            if delta_norms is not None:
                rs_pn_uw = []
                rs_pn_w = []
                for j in range(N):
                    r_pn = partial_pearson_r(curv[:, j], ent[:, j], delta_norms[:, j])
                    rs_pn_uw.append(r_pn)
                    bin_idx_j = torch.bucketize(abs_rw_all[:, j], bin_edges[1:-1]).clamp(0, num_bins_w - 1)
                    w_j = ratio_w[bin_idx_j]
                    r_pn_w = weighted_partial_pearson_r(curv[:, j], ent[:, j], delta_norms[:, j], w_j)
                    rs_pn_w.append(r_pn_w)
                rs_pn_uw = torch.stack(rs_pn_uw)
                rs_pn_w = torch.stack(rs_pn_w)
                valid_uw = ~torch.isnan(rs_pn_uw)
                valid_w = ~torch.isnan(rs_pn_w)
                if valid_uw.sum() > 0:
                    mr, (lo, hi), _, _ = bootstrap_mean_ci_fisher_r(
                        rs_pn_uw[valid_uw], B=B_boot, alpha=alpha,
                        seed=seed + 2 if seed is not None else None)
                    partial_norm_entry = {"mean_r": mr.item(), "ci": (lo.item(), hi.item())}
                if valid_w.sum() > 0:
                    mr, (lo, hi), _, _ = bootstrap_mean_ci_fisher_r(
                        rs_pn_w[valid_w], B=B_boot, alpha=alpha,
                        seed=seed + 3 if seed is not None else None)
                    partial_norm_rw_entry = {"mean_r": mr.item(), "ci": (lo.item(), hi.item())}

            if delta_distances is not None:
                rs_pd_uw = []
                rs_pd_w = []
                for j in range(N):
                    r_pd = partial_pearson_r(curv[:, j], ent[:, j], delta_distances[:, j])
                    rs_pd_uw.append(r_pd)
                    bin_idx_j = torch.bucketize(abs_rw_all[:, j], bin_edges[1:-1]).clamp(0, num_bins_w - 1)
                    w_j = ratio_w[bin_idx_j]
                    r_pd_w = weighted_partial_pearson_r(curv[:, j], ent[:, j], delta_distances[:, j], w_j)
                    rs_pd_w.append(r_pd_w)
                rs_pd_uw = torch.stack(rs_pd_uw)
                rs_pd_w = torch.stack(rs_pd_w)
                valid_uw = ~torch.isnan(rs_pd_uw)
                valid_w = ~torch.isnan(rs_pd_w)
                if valid_uw.sum() > 0:
                    mr, (lo, hi), _, _ = bootstrap_mean_ci_fisher_r(
                        rs_pd_uw[valid_uw], B=B_boot, alpha=alpha,
                        seed=seed + 4 if seed is not None else None)
                    partial_dist_entry = {"mean_r": mr.item(), "ci": (lo.item(), hi.item())}
                if valid_w.sum() > 0:
                    mr, (lo, hi), _, _ = bootstrap_mean_ci_fisher_r(
                        rs_pd_w[valid_w], B=B_boot, alpha=alpha,
                        seed=seed + 5 if seed is not None else None)
                    partial_dist_rw_entry = {"mean_r": mr.item(), "ci": (lo.item(), hi.item())}

            entry = {
                "unweighted": {
                    "mean_r": mean_r_uw.item(),
                    "ci": (r_lo_uw.item(), r_hi_uw.item()),
                },
                "reweighted": {
                    "mean_r": mean_r_w.item(),
                    "ci": (r_lo_w.item(), r_hi_w.item()),
                },
                "weight_stats": {
                    "eff_n_frac": eff_n_frac,
                },
                "partial_norm": partial_norm_entry,
                "partial_dist": partial_dist_entry,
                "partial_norm_rw": partial_norm_rw_entry,
                "partial_dist_rw": partial_dist_rw_entry,
            }
            results[k][ptype] = entry

            if verbose:
                print(
                    f"  [{ptype} k={k}] "
                    f"uw r={entry['unweighted']['mean_r']:.4f} "
                    f"[{entry['unweighted']['ci'][0]:.4f}, {entry['unweighted']['ci'][1]:.4f}] | "
                    f"rw({reweight_by}) r={entry['reweighted']['mean_r']:.4f} "
                    f"[{entry['reweighted']['ci'][0]:.4f}, {entry['reweighted']['ci'][1]:.4f}] | "
                    f"eff_n={eff_n_frac:.2%}"
                )

    return {
        "reference": {
            "bin_edges": bin_edges,
            "density": ref_density,
        },
        "results": results,
    }


def get_correlation_ci(
    model_name: str,
    data_name: str,
    perturbation_type: str,
    perturb_layer: int,
    perturb_token: int,
    perturb_magnitude: float,
    num_pcs: int,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    extreme_selection: Optional[Dict] = None,
    B_boot: int = 2000,
    alpha: float = 0.05,
    seed: Optional[int] = 42,
    verbose: bool = False,
    layer_k: int = 0,
) -> Tuple[float, Tuple[float, float]]:
    """
    Get correlation (r) and confidence interval for a single set of parameters.
    
    Args:
        model_name: Model name (e.g., "gpt2-xl")
        data_name: Data name (e.g., "long_context_deps")
        perturbation_type: Perturbation type ("traj_space", "rand_space", "rand", "prev")
        perturb_layer: Layer to analyze
        perturb_token: Token position
        perturb_magnitude: Perturbation magnitude
        num_pcs: Number of PCs (use 0 for rand/prev types)
        output_dir: Directory containing experiment results
        extreme_selection: Optional dict for extreme curvature selection
        B_boot: Number of bootstrap samples
        alpha: Significance level (default 0.05 for 95% CI)
        seed: Random seed
        verbose: If True, print analysis details
    
    Returns:
        Tuple of (mean_r, (r_lower_ci, r_upper_ci))
        Returns (float('nan'), (float('nan'), float('nan'))) if file not found
    """
    try:
        # Load experiment result
        result = load_experiment_result(
            output_dir, model_name, data_name, perturbation_type,
            perturb_layer, perturb_token, perturb_magnitude, num_pcs
        )
        
        # Extract entropies and curvatures
        entropies = result["entropies"]

        if layer_k == 0:
            curvatures = result["curvatures"]
        else:
            alc = result.get("all_layer_curvatures")
            if alc is None:
                raise KeyError(f"layer_k={layer_k} requested but result has no all_layer_curvatures")
            curvatures = alc[:, :, layer_k, :]

        # Convert to tensors if needed
        if isinstance(entropies, np.ndarray):
            entropies = torch.tensor(entropies)
        if isinstance(curvatures, np.ndarray):
            curvatures = torch.tensor(curvatures)

        # Extract target token entropy and curvature
        target_entropies = entropies[:, :, perturb_token + 1]
        target_curvatures = curvatures[:, :, 3:5].mean(dim=-1)

        #300, 3000
        curv = target_curvatures.float()
        ent = target_entropies.float()

        base_path = _data_dir()
        with open(f"{base_path}/{data_name}/{model_name}_curvatures.pkl", "rb") as f:
            original_curvatures = pickle.load(f)

        original_context_curvatures = []
        for i in range(len(original_curvatures)):
            orig_curv = original_curvatures[i][perturb_layer + layer_k]
            context_curv = np.mean(orig_curv[perturb_token-2:perturb_token])
            original_context_curvatures.append(context_curv)
        original_context_curvatures = np.array(original_context_curvatures)

        curv = curv - np.expand_dims(original_context_curvatures[:curv.shape[1]], axis=0)

        with open(f"{base_path}/{data_name}/{model_name}_entropies.pkl", "rb") as f:
            original_entropies = pickle.load(f)

        n_samples = ent.shape[1]
        keep_mask = torch.ones(n_samples, dtype=torch.bool)
        original_context_entropies = []
        for i in range(n_samples):
            try:
                entropy = original_entropies[i][perturb_token + 1]
                original_context_entropies.append(entropy)
            except Exception:
                keep_mask[i] = False

        if not keep_mask.all():
            failed = (~keep_mask).nonzero(as_tuple=True)[0].tolist()
            print(f"Failed entropy indices (removed): {failed}")
            ent = ent[:, keep_mask]
            curv = curv[:, keep_mask]

        original_context_entropies = np.array(original_context_entropies)
        ent = ent - np.expand_dims(original_context_entropies[:ent.shape[1]], axis=0)

        # Apply extreme selection if requested
        if extreme_selection is not None:
            idx = _select_extreme_indices(curv, **extreme_selection)
            curv_use = _apply_indices(curv, idx)
            ent_use = _apply_indices(ent, idx)
        else:
            curv_use, ent_use = curv, ent
        
        # Compute per-sentence correlations
        slopes, rs = per_sentence_stats(curv_use, ent_use)
        
        # Get bootstrap CI for mean correlation
        mean_r, (r_lo, r_hi), _, _ = bootstrap_mean_ci_fisher_r(
            rs, B=B_boot, alpha=alpha, seed=seed
        )
        
        if verbose:
            print(f"\nLayer {perturb_layer} | {perturbation_type} | r = {mean_r.item():.4f} "
                    f"[{r_lo.item():.4f}, {r_hi.item():.4f}]")
        
        return mean_r.item(), (r_lo.item(), r_hi.item())
        
    except FileNotFoundError:
        if verbose:
            print(f"  Results not found for layer {perturb_layer}")
        return float('nan'), (float('nan'), float('nan'))
    except EOFError as e:
        print(f"  [get_correlation_ci] WARNING: corrupted/truncated result file for "
              f"layer {perturb_layer} ({perturbation_type}): {e}")
        return float('nan'), (float('nan'), float('nan'))
    except Exception as e:
        if verbose:
            print(f"  Error analyzing layer {perturb_layer}: {e}")
        return float('nan'), (float('nan'), float('nan'))

def get_correlation_ci_binned(
    model_name: str,
    data_name: str,
    perturbation_type: str,
    perturb_layer: int,
    perturb_token: int,
    perturb_magnitude: float,
    num_pcs: int,
    *,
    num_bins: int = 5,
    binning: str = "quantile",   # "quantile" or "linear"
    use_abs: bool = True,        # bin on |curv| by default (i.e., magnitude of ΔC)
    output_dir: str = DEFAULT_OUTPUT_DIR,
    extreme_selection: Optional[Dict] = None,
    B_boot: int = 2000,
    alpha: float = 0.05,
    seed: Optional[int] = 42,
    verbose: bool = False,
    layer_k: int = 0,
) -> Dict:
    """
    Bin perturbations by curvature-change magnitude and compute the same mean-r (+ CI)
    within each bin (using per-sentence Fisher-z mean, like get_correlation_ci).

    Returns:
        dict with:
          - "bin_edges": list of floats (len num_bins+1)
          - "bins": list of dicts with r, ci, and bin stats
          - "settings": echo of key settings
    """

    def _per_sentence_stats_masked(curv2d: torch.Tensor, ent2d: torch.Tensor, mask2d: torch.Tensor):
        """
        curv2d, ent2d: [G, N]
        mask2d: [G, N] boolean
        Returns slopes, rs over sentences (NaNs dropped).
        """
        assert curv2d.shape == ent2d.shape == mask2d.shape
        G, N = curv2d.shape
        slopes, rs = [], []
        for i in range(N):
            m = mask2d[:, i]
            if m.sum().item() < 2:
                slopes.append(torch.tensor(float("nan"), device=curv2d.device))
                rs.append(torch.tensor(float("nan"), device=curv2d.device))
                continue
            s, r = _slope_and_r(curv2d[m, i], ent2d[m, i])
            slopes.append(s)
            rs.append(r)
        slopes = torch.stack(slopes)
        rs = torch.stack(rs)
        ok = ~(torch.isnan(slopes) | torch.isnan(rs))
        return slopes[ok], rs[ok], ok  # ok is mask over sentences

    try:
        # ---- load ----
        result = load_experiment_result(
            output_dir, model_name, data_name, perturbation_type,
            perturb_layer, perturb_token, perturb_magnitude, num_pcs
        )

        entropies = result["entropies"]

        if layer_k == 0:
            curvatures = result["curvatures"]
        else:
            alc = result.get("all_layer_curvatures")
            if alc is None:
                raise KeyError(f"layer_k={layer_k} requested but result has no all_layer_curvatures")
            curvatures = alc[:, :, layer_k, :]

        if isinstance(entropies, np.ndarray):
            entropies = torch.tensor(entropies)
        if isinstance(curvatures, np.ndarray):
            curvatures = torch.tensor(curvatures)

        # Target token entropy and curvature (same extraction as your get_correlation_ci)
        ent = entropies[:, :, perturb_token + 1].float()  # [G, N]
        curv = curvatures[:, :, 3:5].mean(dim=-1).float()  # [G, N]

        # Optional extreme selection (applied BEFORE binning; keep consistent with your pipeline)
        if extreme_selection is not None:
            idx = _select_extreme_indices(curv, **extreme_selection)
            curv = _apply_indices(curv, idx)
            ent = _apply_indices(ent, idx)

        # ---- build bin edges ----
        x_for_bins = curv.abs() if use_abs else curv
        x_flat = x_for_bins.reshape(-1)

        # Drop NaNs/Infs just in case
        finite = torch.isfinite(x_flat)
        x_flat = x_flat[finite]
        if x_flat.numel() == 0:
            raise ValueError("No finite curvature values available for binning.")

        if binning == "quantile":
            # num_bins equal-count bins by quantiles
            qs = torch.linspace(0, 1, steps=num_bins + 1, device=x_flat.device, dtype=x_flat.dtype)
            edges = torch.quantile(x_flat, qs)
        elif binning == "linear":
            edges = torch.linspace(x_flat.min(), x_flat.max(), steps=num_bins + 1, device=x_flat.device, dtype=x_flat.dtype)
        else:
            raise ValueError("binning must be 'quantile' or 'linear'.")

        # Ensure strictly increasing edges (quantiles can repeat if many ties)
        # We'll "jitter" repeated edges minimally to keep nonempty intervals.
        edges = edges.clone()
        for i in range(1, len(edges)):
            if edges[i] <= edges[i - 1]:
                edges[i] = edges[i - 1] + torch.tensor(1e-12, device=edges.device, dtype=edges.dtype)

        # ---- compute per-bin stats ----
        bins_out = []
        G, N = curv.shape
        x = x_for_bins  # [G, N]

        for b in range(num_bins):
            lo = edges[b]
            hi = edges[b + 1]

            # right-open except last bin right-closed
            if b < num_bins - 1:
                m = (x >= lo) & (x < hi)
            else:
                m = (x >= lo) & (x <= hi)

            # Per-sentence r within bin
            slopes_b, rs_b, ok_sent = _per_sentence_stats_masked(curv, ent, m)

            if rs_b.numel() == 0:
                # No usable sentences in this bin
                bins_out.append({
                    "bin_index": b,
                    "edge_lo": float(lo.item()),
                    "edge_hi": float(hi.item()),
                    "n_sentences_used": 0,
                    "n_pairs_total": int(m.sum().item()),
                    "mean_r": float("nan"),
                    "r_ci": (float("nan"), float("nan")),
                    "curv_stat": {
                        "min": float("nan"),
                        "max": float("nan"),
                        "mean": float("nan"),
                        "std": float("nan"),
                    },
                    "counts_per_sentence": {
                        "min": 0,
                        "max": 0,
                        "mean": 0.0,
                    },
                })
                continue

            mean_r, (r_lo, r_hi), _, _ = bootstrap_mean_ci_fisher_r(
                rs_b, B=B_boot, alpha=alpha, seed=seed + 17 * (b + 1) if seed is not None else None
            )

            # Bin curvature summary over ALL selected pairs (not just sentences-used)
            x_sel = x[m]
            if x_sel.numel() > 0:
                curv_min = x_sel.min().item()
                curv_max = x_sel.max().item()
                curv_mean = x_sel.mean().item()
                curv_std = x_sel.std(unbiased=True).item() if x_sel.numel() > 1 else float("nan")
            else:
                curv_min = curv_max = curv_mean = curv_std = float("nan")

            counts_per_sentence = m.sum(dim=0)  # [N]
            bins_out.append({
                "bin_index": b,
                "edge_lo": float(lo.item()),
                "edge_hi": float(hi.item()),
                "n_sentences_used": int(ok_sent.sum().item()),
                "n_pairs_total": int(m.sum().item()),
                "mean_r": float(mean_r.item()),
                "r_ci": (float(r_lo.item()), float(r_hi.item())),
                "curv_stat": {
                    "min": float(curv_min),
                    "max": float(curv_max),
                    "mean": float(curv_mean),
                    "std": float(curv_std),
                },
                "counts_per_sentence": {
                    "min": int(counts_per_sentence.min().item()),
                    "max": int(counts_per_sentence.max().item()),
                    "mean": float(counts_per_sentence.float().mean().item()),
                },
            })

            if verbose:
                print(
                    f"[bin {b}] [{lo.item():.4g}, {hi.item():.4g}] "
                    f"pairs={m.sum().item()} sent_used={ok_sent.sum().item()} "
                    f"r={mean_r.item():.4f} [{r_lo.item():.4f}, {r_hi.item():.4f}]"
                )

        return {
            "bin_edges": [float(e.item()) for e in edges],
            "bins": bins_out,
            "settings": {
                "num_bins": num_bins,
                "binning": binning,
                "use_abs": use_abs,
                "B_boot": B_boot,
                "alpha": alpha,
                "seed": seed,
                "extreme_selection": extreme_selection,
            },
        }

    except FileNotFoundError:
        if verbose:
            print("Results not found for requested configuration.")
        return {
            "bin_edges": [],
            "bins": [],
            "settings": {
                "error": "FileNotFoundError",
                "num_bins": num_bins,
                "binning": binning,
                "use_abs": use_abs,
            },
        }
    except (EOFError, Exception) as exc:
        print(f"  [get_correlation_ci_binned] WARNING: corrupted/truncated result file for "
              f"layer {perturb_layer} ({perturbation_type}): {type(exc).__name__}: {exc}")
        return {
            "bin_edges": [],
            "bins": [],
            "settings": {
                "error": type(exc).__name__,
                "num_bins": num_bins,
                "binning": binning,
                "use_abs": use_abs,
            },
        }


def load_and_analyze(
    model_name: str,
    data_name: str,
    perturbation_type: str,
    perturb_layers: List[int],
    perturb_token: int,
    perturb_magnitude: float,
    num_pcs: int,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    extreme_selection: Optional[Dict] = None,
    B_perm: int = 2000,
    B_boot: int = 2000,
    make_plots: bool = False,
    layer_k: int = 0,
) -> Dict:
    """
    Load experiment results and run curvature-entropy analysis for a single perturbation type.
    
    Returns:
        Dict with analysis results for each layer
    """
    if perturbation_type == "prev" or perturbation_type == "rand":
        num_pcs = 0

    results_by_layer = {}
    
    for layer in perturb_layers:
        print(f"\nAnalyzing layer {layer}...")
        try:
            # Load using the new format
            result = load_experiment_result(
                output_dir, model_name, data_name, perturbation_type,
                layer, perturb_token, perturb_magnitude, num_pcs
            )
            
            # Extract entropies and curvatures
            # New format: entropies shape (num_perturbations, num_samples, num_tokens)
            #            curvatures shape (num_perturbations, num_samples, curvature_points)
            entropies = result["entropies"]

            if layer_k == 0:
                curvatures = result["curvatures"]
            else:
                alc = result.get("all_layer_curvatures")
                if alc is None:
                    raise KeyError(f"layer_k={layer_k} requested but result has no all_layer_curvatures")
                curvatures = alc[:, :, layer_k, :]

            # Convert to tensors if needed
            if isinstance(entropies, np.ndarray):
                entropies = torch.tensor(entropies)
            if isinstance(curvatures, np.ndarray):
                curvatures = torch.tensor(curvatures)

            # Extract target token entropy and curvature
            # entropies[:, :, perturb_token+1] -> [num_perturbations, num_samples]
            target_entropies = entropies[:, :, perturb_token + 1]

            # curvatures around the perturbed token (indices 3:5 in buffer window)
            target_curvatures = curvatures[:, :, 3:5].mean(dim=-1)

            curv = target_curvatures.float()
            ent = torch.tensor(target_entropies).float() if not isinstance(target_entropies, torch.Tensor) else target_entropies.float()
            
            # Run analysis
            res = analyze_curvature_entropy(
                curv, ent,
                make_plots=make_plots,
                B_perm=B_perm,
                B_boot=B_boot,
                alpha=0.05,
                seed=42,
                extreme_selection=extreme_selection
            )
            
            results_by_layer[layer] = res
            
        except FileNotFoundError:
            print(f"  Results not found for layer {layer}, skipping...")
            continue
        except (EOFError, Exception) as exc:
            print(f"  WARNING: skipping layer {layer} ({perturbation_type}): "
                  f"{type(exc).__name__}: {exc}")
            continue

    return results_by_layer


def run_sweep_analysis(
    model_name: str,
    data_name: str,
    perturbation_types: List[str],
    perturb_layers: List[int],
    perturb_token: int,
    perturb_magnitudes: List[float],
    num_pcs: int,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    extreme_selection: Optional[Dict] = None,
    B_perm: int = 2000,
    B_boot: int = 2000,
    layer_k: int = 0,
):
    """
    Run analysis across multiple perturbation types, layers, and magnitudes.
    Generates summary plots.
    """
    for ptype in perturbation_types:
        print(f"\n{'='*60}")
        print(f"Perturbation type: {ptype}")
        print(f"{'='*60}")
        
        layer_list = perturb_layers
        mag_list = perturb_magnitudes
        M, L = len(mag_list), len(layer_list)
        
        # Storage arrays
        slope_est = np.zeros((M, L))
        slope_lo = np.zeros((M, L))
        slope_hi = np.zeros((M, L))
        slope_p = np.zeros((M, L))
        
        r_est = np.zeros((M, L))
        r_lo = np.zeros((M, L))
        r_hi = np.zeros((M, L))
        r_p = np.zeros((M, L))
        
        # Collect results
        for mi, mag in enumerate(mag_list):
            for li, layer in enumerate(layer_list):
                try:
                    result = load_experiment_result(
                        output_dir, model_name, data_name, ptype,
                        layer, perturb_token, mag, num_pcs
                    )
                    
                    entropies = result["entropies"]

                    if layer_k == 0:
                        curvatures = result["curvatures"]
                    else:
                        alc = result.get("all_layer_curvatures")
                        if alc is None:
                            raise KeyError(f"layer_k={layer_k} requested but result has no all_layer_curvatures")
                        curvatures = alc[:, :, layer_k, :]

                    if isinstance(entropies, np.ndarray):
                        entropies = torch.tensor(entropies)
                    if isinstance(curvatures, np.ndarray):
                        curvatures = torch.tensor(curvatures)

                    target_entropies = entropies[:, :, perturb_token + 1]
                    target_curvatures = curvatures[:, :, 3:5].mean(dim=-1)

                    curv = target_curvatures.float()
                    ent = target_entropies.float()
                    
                    res = analyze_curvature_entropy(
                        curv, ent,
                        make_plots=False,
                        B_perm=B_perm,
                        B_boot=B_boot,
                        alpha=0.05,
                        seed=42,
                        extreme_selection=extreme_selection
                    )
                    
                    m_slope = res["mean"]["slope"]["estimate"].item()
                    ci_slope = res["mean"]["slope"]["ci"]
                    m_r = res["mean"]["r"]["estimate"].item()
                    ci_r = res["mean"]["r"]["ci"]
                    
                    slope_est[mi, li] = m_slope
                    slope_lo[mi, li] = ci_slope[0].item()
                    slope_hi[mi, li] = ci_slope[1].item()
                    slope_p[mi, li] = res["permutation"]["p_slope_two_sided"]
                    
                    r_est[mi, li] = m_r
                    r_lo[mi, li] = ci_r[0].item()
                    r_hi[mi, li] = ci_r[1].item()
                    r_p[mi, li] = res["permutation"]["p_r_two_sided"]
                    
                except FileNotFoundError:
                    print(f"  Missing: mag={mag}, layer={layer}")
                    slope_est[mi, li] = np.nan
                    slope_lo[mi, li] = np.nan
                    slope_hi[mi, li] = np.nan
                    slope_p[mi, li] = np.nan
                    r_est[mi, li] = np.nan
                    r_lo[mi, li] = np.nan
                    r_hi[mi, li] = np.nan
                    r_p[mi, li] = np.nan
                except (EOFError, Exception) as exc:
                    print(f"  WARNING: skipping mag={mag} layer={layer}: "
                          f"{type(exc).__name__}: {exc}")
                    slope_est[mi, li] = np.nan
                    slope_lo[mi, li] = np.nan
                    slope_hi[mi, li] = np.nan
                    slope_p[mi, li] = np.nan
                    r_est[mi, li] = np.nan
                    r_lo[mi, li] = np.nan
                    r_hi[mi, li] = np.nan
                    r_p[mi, li] = np.nan
        
        # Plot helper
        def overlay_sig_by_ci(x, y, lo, hi, *, y_nudge_frac=0.02, add_stars=False):
            x = np.asarray(x); y = np.asarray(y); lo = np.asarray(lo); hi = np.asarray(hi)
            sig = (lo > 0) | (hi < 0)
            plt.scatter(x[sig], y[sig], s=90, facecolors='none', edgecolors='k', linewidths=1.6, zorder=5)
            if add_stars:
                y_rng = (np.nanmax(y) - np.nanmin(y)) or 1.0
                y_off = y_nudge_frac * y_rng
                for xi, yi, ok in zip(x, y, sig):
                    if ok: plt.text(xi, yi + y_off, "*", ha='center', va='bottom', fontsize=9, color='k')
        
        # ---- Slope plot ----
        x = np.array(layer_list)
        plt.figure(figsize=(7, 4.5))
        for mi, mag in enumerate(mag_list):
            y, lo, hi = slope_est[mi], slope_lo[mi], slope_hi[mi]
            plt.plot(x, y, marker='o', label=f"mag={mag}")
            plt.fill_between(x, lo, hi, alpha=0.2)
            overlay_sig_by_ci(x, y, lo, hi)
        plt.axhline(0, linestyle='--', linewidth=1)
        plt.xlabel("Perturbation layer")
        plt.ylabel("Mean slope (curv → entropy)")
        plt.title(f"{ptype}: Mean slope ± 95% CI")
        plt.legend()
        plt.tight_layout()
        plt.show()
        
        # ---- Pearson r plot ----
        plt.figure(figsize=(7, 4.5))
        for mi, mag in enumerate(mag_list):
            y, lo, hi = r_est[mi], r_lo[mi], r_hi[mi]
            plt.plot(x, y, marker='o', label=f"mag={mag}")
            plt.fill_between(x, lo, hi, alpha=0.2)
            overlay_sig_by_ci(x, y, lo, hi)  # CI excludes 0
        plt.axhline(0, linestyle='--', linewidth=1)
        plt.xlabel("Perturbation layer")
        plt.ylabel("Mean Pearson r")
        plt.title(f"{ptype}: Mean r ± 95% CI (Fisher-z)")
        plt.legend()
        plt.tight_layout()
        plt.show()
        
        # ---- Heatmaps ----
        def heatmap_with_marks(mat, pvals, title, vlabel):
            plt.figure(figsize=(6, 4.5))
            im = plt.imshow(mat, aspect='auto', origin='lower',
                            extent=[min(layer_list)-0.5, max(layer_list)+0.5, -0.5, M-0.5])
            plt.colorbar(im, label=vlabel)
            plt.yticks(ticks=np.arange(M), labels=[f"mag={m}" for m in mag_list])
            plt.xticks(ticks=layer_list, labels=layer_list)
            for mi in range(M):
                for li in range(L):
                    mark = "*" if pvals[mi, li] < 0.05 else ""
                    plt.text(layer_list[li], mi, mark, ha='center', va='center')
            plt.title(title)
            plt.xlabel("Perturbation layer")
            plt.ylabel("Magnitude")
            plt.tight_layout()
            plt.show()
        
        if M > 1:  # Only show heatmaps if multiple magnitudes
            heatmap_with_marks(slope_est, slope_p,
                              title=f"{ptype}: Mean slope by layer × magnitude\n* = p<0.05",
                              vlabel="Mean slope")
            heatmap_with_marks(r_est, r_p,
                              title=f"{ptype}: Mean r by layer × magnitude\n* = p<0.05",
                              vlabel="Mean r")
        
        # ---- Summary table ----
        print(f"\n=== {ptype} Summary (mean ± CI) ===")
        for mi, mag in enumerate(mag_list):
            for li, lay in enumerate(layer_list):
                if not np.isnan(slope_est[mi, li]):
                    print(f"mag={mag}, layer={lay} | slope {slope_est[mi,li]:.3f} "
                          f"[{slope_lo[mi,li]:.3f},{slope_hi[mi,li]:.3f}] p={slope_p[mi,li]:.3f} | "
                          f"r {r_est[mi,li]:.3f} [{r_lo[mi,li]:.3f},{r_hi[mi,li]:.3f}] p={r_p[mi,li]:.3f}")


# ============================================================================
# Linear Model Analysis
# ============================================================================

def load_vectors_and_delta_H(
    model_name: str,
    data_name: str,
    ptype: str,
    layer: int,
    token: int,
    magnitude: float,
    num_pcs: int,
    seed: Optional[int] = None,
    output_dir: str = DEFAULT_OUTPUT_DIR,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Load saved perturbation vectors and compute delta_H for the linear model analysis.

    Args:
        model_name: Short model name (e.g. "pythia-2.8b")
        data_name: Dataset name (e.g. "long_context_deps")
        ptype: Perturbation type
        layer: Perturbation layer
        token: Perturbation token index
        magnitude: Perturbation magnitude
        num_pcs: Number of PCs (0 for rand/prev)
        seed: Seed used when running the experiment (needed for rand/rand_space filenames)
        output_dir: Directory containing experiment results

    Returns:
        vecs:      (P, d_model) for global types, (P, N, d_model) for per-sample types
        delta_H:   (P, N) — change in entropy at token+1 relative to unperturbed baseline
        pre_norms: (P, N) — activation norms before perturbation
    """
    result = load_experiment_result(
        output_dir, model_name, data_name, ptype,
        layer, token, magnitude, num_pcs, seed=seed,
    )

    vecs = result.get("perturbation_vectors")
    if vecs is None:
        raise ValueError(
            f"perturbation_vectors not found in result for "
            f"{model_name}/{data_name}/{ptype}/L{layer}/T{token}/mag{magnitude}. "
            "Re-run with save_perturbation_vectors=True."
        )
    if not isinstance(vecs, torch.Tensor):
        vecs = torch.tensor(vecs)
    vecs = vecs.float()

    # Load perturbed entropies: shape (P, N, T)
    entropies = result["entropies"]
    if isinstance(entropies, np.ndarray):
        entropies = torch.tensor(entropies)
    entropies = entropies.float()

    # Load baseline entropies
    base_path = _data_dir()
    with open(f"{base_path}/{data_name}/{model_name}_entropies.pkl", "rb") as f:
        original_entropies = pickle.load(f)

    N = entropies.shape[1]
    baseline_ent = torch.tensor(
        [original_entropies[i][token + 1] for i in range(N)], dtype=torch.float32
    )  # (N,)

    # delta_H = H_perturbed[:, :, token+1] - H_baseline[token+1]; shape (P, N)
    delta_H = entropies[:, :, token + 1] - baseline_ent.unsqueeze(0)  # (P, N)

    # Load pre_norms
    pre_norms = result.get("pre_norms")
    if pre_norms is None:
        raise ValueError("pre_norms not found in result — cannot normalize delta_H.")
    if isinstance(pre_norms, np.ndarray):
        pre_norms = torch.tensor(pre_norms)
    pre_norms = pre_norms.float()  # (P, N)

    return vecs, delta_H, pre_norms


def within_sample_r2(
    vecs: torch.Tensor,
    delta_H: torch.Tensor,
    pre_norms: torch.Tensor,
    magnitude: float,
    n_folds: int = 5,
    ridge_alphas: Optional[List[float]] = None,
) -> Dict:
    """
    Within-sample k-fold R²: for each sample, split its P perturbations into n_folds
    groups, fit RidgeCV on training perturbations, predict on held-out perturbations.

    Tests: does direction within the subspace linearly predict ΔH for a given token context?

    Args:
        vecs:      (P, d_model) global or (P, N, d_model) per-sample unit vectors
        delta_H:   (P, N)
        pre_norms: (P, N)
        magnitude: perturbation magnitude (used for y normalisation)

    Returns:
        dict with per_sample_r2 (array of N floats), mean_r2, std_r2
    """
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import KFold

    if ridge_alphas is None:
        ridge_alphas = [1e-4, 1e-2, 1.0, 10.0, 100.0]

    P, N = delta_H.shape
    per_sample_vecs = (vecs.dim() == 3)

    # Normalise target: divide by pre_norms * magnitude  (P, N)
    y = (delta_H / (pre_norms * magnitude + 1e-12)).numpy()

    kf = KFold(n_splits=n_folds, shuffle=False)
    per_sample_r2 = []

    for n in tqdm(range(N), desc="Within-sample R²"):
        y_n = y[:, n]  # (P,)
        X_n = vecs[:, n, :].numpy() if per_sample_vecs else vecs.numpy()  # (P, d_model)

        fold_r2s = []
        for train_idx, test_idx in kf.split(X_n):
            clf = RidgeCV(alphas=ridge_alphas)
            clf.fit(X_n[train_idx], y_n[train_idx])
            y_pred = clf.predict(X_n[test_idx])
            ss_res = np.sum((y_n[test_idx] - y_pred) ** 2)
            ss_tot = np.sum((y_n[test_idx] - y_n[test_idx].mean()) ** 2)
            r2 = 1.0 - ss_res / (ss_tot + 1e-12) if ss_tot > 0 else 0.0
            fold_r2s.append(r2)
        per_sample_r2.append(float(np.mean(fold_r2s)))

    per_sample_r2 = np.array(per_sample_r2)
    return {
        "per_sample_r2": per_sample_r2,
        "mean_r2": float(np.mean(per_sample_r2)),
        "std_r2": float(np.std(per_sample_r2)),
    }


def _ridge_primal_gcv_gpu(
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_te: torch.Tensor,
    alphas: List[float],
    device: str = "cuda",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Ridge regression with GCV-based alpha selection via eigendecomposition of XᵀX.

    Efficient in the m >> d regime (e.g. m=160k samples, d=2560 features):
      - XᵀX is only (d, d) so eigendecomposition is O(d³) not O(m³)
      - GCV score for each alpha requires one matrix-vector product O(m·d), no SVD of X
      - All alpha candidates are evaluated from a single eigendecomposition

    GCV(α) = RSS(α) / (1 - d_eff(α)/m)²   where d_eff = Σ λ_k/(λ_k+α)

    Args:
        X_tr: (m, d)  training features
        y_tr: (m,)    training targets
        X_te: (n, d)  test features
        alphas:       list of ridge penalty candidates
    Returns:
        (y_pred (n,), beta (d,))  both on CPU
    """
    X_tr = X_tr.to(device, dtype=torch.float32)
    y_tr = y_tr.to(device, dtype=torch.float32)
    X_te = X_te.to(device, dtype=torch.float32)
    m = X_tr.shape[0]

    XtX = X_tr.T @ X_tr          # (d, d)
    Xty = X_tr.T @ y_tr          # (d,)
    eigvals, V = torch.linalg.eigh(XtX)   # (d,), (d, d)  — semi-definite, so eigh is stable
    p = V.T @ Xty                  # (d,) — Xᵀy in eigenbasis

    best_gcv  = torch.tensor(float('inf'), device=device)
    best_beta = torch.zeros(XtX.shape[0], device=device)

    for alpha in alphas:
        a = torch.tensor(alpha, dtype=torch.float32, device=device)
        beta     = V @ (p / (eigvals + a))   # (d,)
        residual = y_tr - X_tr @ beta         # (m,)
        rss      = residual.pow(2).sum()
        d_eff    = (eigvals / (eigvals + a)).sum()
        gcv      = rss / ((1.0 - d_eff / m).pow(2) + 1e-12)
        if gcv < best_gcv:
            best_gcv  = gcv
            best_beta = beta

    y_pred = X_te @ best_beta
    return y_pred.cpu(), best_beta.cpu()


def cross_sample_r2(
    vecs: torch.Tensor,
    delta_H: torch.Tensor,
    pre_norms: torch.Tensor,
    magnitude: float,
    n_folds: int = 5,
    ridge_alphas: Optional[List[float]] = None,
) -> Dict:
    """
    Cross-sample k-fold R²: split samples (N axis) into n_folds groups. For each fold,
    train on remaining samples (flattening P × N_train into observations), test on held-out.

    Tests: is there a universal entropy-sensitive direction that generalises across token contexts?

    Uses a GPU primal-form ridge with GCV alpha selection when CUDA is available (fast),
    with automatic fallback to sklearn if GPU is unavailable or OOM.

    Args:
        vecs:      (P, d_model) global or (P, N, d_model) per-sample unit vectors
        delta_H:   (P, N)
        pre_norms: (P, N)
        magnitude: perturbation magnitude (for y normalisation)

    Returns:
        dict with per_fold_r2 (list of n_folds floats), mean_r2, std_r2,
        beta (d_model vector from final full fit)
    """
    from sklearn.model_selection import KFold

    if ridge_alphas is None:
        ridge_alphas = [1e-4, 1e-2, 1.0, 10.0, 100.0]

    P, N = delta_H.shape
    per_sample_vecs = (vecs.dim() == 3)

    # Normalise target
    y_t = delta_H / (pre_norms * magnitude + 1e-12)  # (P, N)

    # Build X tensor: (P, N, d_model)
    if per_sample_vecs:
        X_t = vecs                                         # (P, N, d_model)
    else:
        X_t = vecs.unsqueeze(1).expand(-1, N, -1)         # (P, N, d_model) — view

    d = X_t.shape[-1]
    use_gpu = torch.cuda.is_available()

    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    per_fold_r2 = []

    for train_idx, test_idx in tqdm(kf.split(np.arange(N)), desc="Cross-sample R²",
                                    total=n_folds):
        X_tr_t = X_t[:, train_idx, :].reshape(-1, d)   # (P*N_train, d)
        y_tr_t = y_t[:, train_idx].reshape(-1)          # (P*N_train,)
        X_te_t = X_t[:, test_idx,  :].reshape(-1, d)   # (P*N_test, d)
        y_te_t = y_t[:, test_idx].reshape(-1)           # (P*N_test,)

        if use_gpu:
            try:
                y_pred_t, _ = _ridge_primal_gcv_gpu(
                    X_tr_t, y_tr_t, X_te_t, ridge_alphas, device="cuda",
                )
                y_pred = y_pred_t.numpy()
                y_test = y_te_t.numpy()
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower():
                    print(f"  cross_sample_r2: GPU OOM — falling back to sklearn for this fold")
                    torch.cuda.empty_cache()
                    use_gpu = False   # disable GPU for remaining folds too
                else:
                    raise

        if not use_gpu:
            from sklearn.linear_model import RidgeCV
            clf = RidgeCV(alphas=ridge_alphas)
            clf.fit(X_tr_t.numpy(), y_tr_t.numpy())
            y_pred = clf.predict(X_te_t.numpy())
            y_test = y_te_t.numpy()

        ss_res = np.sum((y_test - y_pred) ** 2)
        ss_tot = np.sum((y_test - y_test.mean()) ** 2)
        per_fold_r2.append(1.0 - ss_res / (ss_tot + 1e-12) if ss_tot > 0 else 0.0)

    # Full fit to get beta
    X_full = X_t.reshape(-1, d)
    y_full = y_t.reshape(-1)
    if use_gpu:
        try:
            _, beta_t = _ridge_primal_gcv_gpu(
                X_full, y_full,
                torch.zeros(0, d),   # empty test set — we only need beta
                ridge_alphas, device="cuda",
            )
            beta = beta_t.numpy()
        except RuntimeError:
            torch.cuda.empty_cache()
            use_gpu = False
    if not use_gpu:
        from sklearn.linear_model import RidgeCV
        clf_full = RidgeCV(alphas=ridge_alphas)
        clf_full.fit(X_full.numpy(), y_full.numpy())
        beta = clf_full.coef_

    return {
        "per_fold_r2": per_fold_r2,
        "mean_r2": float(np.mean(per_fold_r2)),
        "std_r2": float(np.std(per_fold_r2)),
        "beta": beta,
    }


def compare_subspace_types(
    model_name: str,
    data_name: str,
    layer: int,
    token: int,
    magnitude: float,
    num_pcs: int,
    perturbation_types: List[str],
    n_folds: int = 5,
    seed: Optional[int] = None,
    ridge_alphas: Optional[List[float]] = None,
    output_dir: str = DEFAULT_OUTPUT_DIR,
) -> Dict:
    """
    Run within_sample_r2 and cross_sample_r2 for each perturbation type.

    Each type is evaluated independently; the null for each is R² = 0.
    `seed` is passed to load_vectors_and_delta_H for all types (relevant for
    rand/rand_space filenames which include _seed{seed}).

    Returns:
        dict keyed by ptype -> {"within": {mean_r2, std_r2},
                                "cross":  {mean_r2, std_r2, per_fold_r2}}
    """
    results = {}

    for ptype in perturbation_types:
        print(f"Running analysis for {ptype}")
        try:
            vecs, delta_H, pre_norms = load_vectors_and_delta_H(
                model_name, data_name, ptype, layer, token, magnitude, num_pcs,
                seed=seed, output_dir=output_dir,
            )
        except (FileNotFoundError, ValueError) as exc:
            print(f"  [{ptype}] skipped: {exc}")
            results[ptype] = None
            continue

        w = within_sample_r2(vecs, delta_H, pre_norms, magnitude,
                              n_folds=n_folds, ridge_alphas=ridge_alphas)
        c = cross_sample_r2(vecs, delta_H, pre_norms, magnitude,
                             n_folds=n_folds, ridge_alphas=ridge_alphas)

        results[ptype] = {
            "within": {"mean_r2": w["mean_r2"], "std_r2": w["std_r2"]},
            "cross":  {"mean_r2": c["mean_r2"], "std_r2": c["std_r2"],
                       "per_fold_r2": c["per_fold_r2"]},
        }

    return results


if __name__ == "__main__":
    # ---- Configuration ----
    model_name = "EleutherAI/pythia-2.8b"
    data_name = "long_context_deps"
    
    # Perturbation types to analyze (new naming convention)
    perturbation_types = ["traj_space"]  # Options: "traj_space", "rand_space", "rand", "prev"
    
    perturb_layers = [15]  # Layers to analyze
    perturb_token = 49
    perturb_magnitudes = [0.1]  # Magnitudes to analyze
    num_pcs = 5  # Number of PCs (use 0 for rand/prev types)
    
    # Analysis settings
    extreme_selection = None  # e.g., {"mode": "tails_topk", "k": 50}
    B_perm = 10  # Number of permutations (increase for final analysis)
    B_boot = 1000
    
    output_dir = DEFAULT_OUTPUT_DIR
    
    # ---- Run analysis ----
    run_sweep_analysis(
        model_name=model_name,
        data_name=data_name,
        perturbation_types=perturbation_types,
        perturb_layers=perturb_layers,
        perturb_token=perturb_token,
        perturb_magnitudes=perturb_magnitudes,
        num_pcs=num_pcs,
        output_dir=output_dir,
        extreme_selection=extreme_selection,
        B_perm=B_perm,
        B_boot=B_boot,
    )


# ============================================================================
# ΔH Distribution Matching for Rank Correlations
# ============================================================================

def make_rank_corr_specs(
    ptypes: List[str],
    layers: List[int],
    token: int,
    magnitude,
    num_pcs: int,
) -> List[dict]:
    """Generate a list of spec dicts from cartesian product of ptypes × layers × magnitudes."""
    if not isinstance(magnitude, (list, tuple)):
        magnitude = [magnitude]
    specs = []
    for ptype in ptypes:
        for layer in layers:
            for mag in magnitude:
                pcs = 0 if ptype in ("rand", "prev") else num_pcs
                specs.append({
                    "ptype": ptype, "layer": layer, "token": token,
                    "magnitude": mag, "num_pcs": pcs,
                })
    return specs


def build_delta_h_reference_distribution(
    model_name: str,
    data_name: str,
    base_specs: List[dict],
    num_bins: int = 50,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    normalize_by_diff: bool = False,
    no_normalization: bool = False,
    top_k: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Build the reference |ΔH| distribution from rank correlation results
    specified by base_specs.

    Args:
        base_specs: list of dicts with keys: ptype, layer, token, magnitude, num_pcs
        num_bins: number of histogram bins

    Returns:
        (bin_edges, ref_density) where bin_edges has shape (num_bins+1,)
        and ref_density has shape (num_bins,).
    """
    all_abs_dh = []
    for spec in base_specs:
        try:
            result = load_rank_correlation_result(
                output_dir, model_name, data_name,
                spec["ptype"], spec["layer"], spec["token"],
                spec["magnitude"], spec["num_pcs"],
                normalize_by_diff=normalize_by_diff,
                no_normalization=no_normalization,
                top_k=top_k,
            )
            dh = result.get("delta_entropies")
            if dh is None:
                print(f"  [build_delta_h_reference] WARNING: no delta_entropies in "
                      f"{spec['ptype']} L{spec['layer']}, skipping")
                continue
            if isinstance(dh, np.ndarray):
                dh = torch.tensor(dh)
            all_abs_dh.append(dh.abs().reshape(-1))
        except FileNotFoundError as exc:
            print(f"  [build_delta_h_reference] file not found: {spec['ptype']} "
                  f"L{spec['layer']} mag={spec['magnitude']}: {exc}")
            continue
        except Exception as exc:
            print(f"  [build_delta_h_reference] WARNING: skipping {spec['ptype']} "
                  f"L{spec['layer']} mag={spec['magnitude']}: {type(exc).__name__}: {exc}")
            continue

    if not all_abs_dh:
        raise RuntimeError("No data found for any base_spec — cannot build ΔH reference distribution.")

    pooled = torch.cat(all_abs_dh)
    pooled = pooled[torch.isfinite(pooled)]

    bin_edges = torch.linspace(pooled.min().item(), pooled.max().item(), steps=num_bins + 1)
    counts = torch.histc(pooled, bins=num_bins, min=bin_edges[0].item(), max=bin_edges[-1].item())
    ref_density = counts / counts.sum()

    return bin_edges, ref_density


def reweight_rank_correlations(
    model_name: str,
    data_name: str,
    base_specs: List[dict],
    match_specs: List[dict],
    output_dir: str = DEFAULT_OUTPUT_DIR,
    num_bins: int = 50,
    max_weight_ratio: float = 10.0,
    normalize_by_diff: bool = False,
    no_normalization: bool = False,
    top_k: Optional[int] = None,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
    verbose: bool = False,
) -> dict:
    """
    Reweight rank correlations so that the |ΔH| distribution of each match_spec
    matches a common reference built from base_specs.

    Args:
        base_specs: specs for building the reference |ΔH| distribution
        match_specs: specs whose rank correlations will be reweighted
        Other args: same semantics as existing reweighting functions.

    Returns:
        dict keyed by (ptype, layer) with:
          - unweighted: {mean_rho, ci}
          - reweighted: {mean_rho, ci}
          - weight_stats: {eff_n_frac}
    """
    # 1. Build reference ΔH distribution
    if verbose:
        print("Building reference |ΔH| distribution ...")
    bin_edges, ref_density = build_delta_h_reference_distribution(
        model_name, data_name, base_specs,
        num_bins=num_bins, output_dir=output_dir,
        normalize_by_diff=normalize_by_diff,
        no_normalization=no_normalization,
        top_k=top_k,
    )

    # Group match_specs by (ptype, layer) so we can pool across magnitudes
    from collections import defaultdict
    grouped = defaultdict(list)
    for spec in match_specs:
        grouped[(spec["ptype"], spec["layer"])].append(spec)

    results = {}

    for key, specs in grouped.items():
        ptype, layer = key

        # Load and pool rhos/dh across all specs (e.g. different magnitudes)
        rhos_parts = []
        dh_parts = []
        has_dh = True
        for spec in specs:
            try:
                result = load_rank_correlation_result(
                    output_dir, model_name, data_name,
                    ptype, layer, spec["token"],
                    spec["magnitude"], spec["num_pcs"],
                    normalize_by_diff=normalize_by_diff,
                    no_normalization=no_normalization,
                    top_k=top_k,
                )
            except Exception as exc:
                if verbose:
                    print(f"  [{ptype} L{layer} mag={spec['magnitude']}] skipped: {exc}")
                continue

            r = result["spearman_rhos"]
            if isinstance(r, np.ndarray):
                r = torch.tensor(r)
            rhos_parts.append(r)

            dh = result.get("delta_entropies")
            if dh is not None:
                if isinstance(dh, np.ndarray):
                    dh = torch.tensor(dh)
                dh_parts.append(dh)
            else:
                has_dh = False

        if not rhos_parts:
            if verbose:
                print(f"  [{ptype} L{layer}] no data found, skipping")
            results[key] = None
            continue

        # Pool along perturbation axis (dim=0)
        min_N = min(r.shape[1] for r in rhos_parts)
        rhos = torch.cat([r[:, :min_N] for r in rhos_parts], dim=0)  # (P_total, N)
        dh = torch.cat([d[:, :min_N] for d in dh_parts], dim=0) if has_dh and dh_parts else None

        P, N = rhos.shape

        # Unweighted: mean over perturbations per sample, then bootstrap over samples
        sample_means_uw = rhos.mean(dim=0)  # (N,)

        if dh is None:
            print(f"  [{ptype} L{layer}] WARNING: no delta_entropies, returning unweighted only")
            mean_uw = sample_means_uw.mean().item()
            np.random.seed(seed)
            ci_lo_uw, ci_hi_uw = _bootstrap_ci_numpy(sample_means_uw.numpy(), n_bootstrap, ci)
            results[key] = {
                "unweighted": {"mean_rho": mean_uw, "ci": (ci_lo_uw, ci_hi_uw)},
                "reweighted": None,
                "weight_stats": {"eff_n_frac": float("nan")},
            }
            continue

        # Reweighted: compute type density globally, then apply per-sample
        abs_dh_all = dh.abs()  # (P, N)
        # Global type density from all (perturbation, sample) pairs
        num_bins = ref_density.shape[0]
        pooled_abs_dh = abs_dh_all.reshape(-1)
        type_counts = torch.histc(pooled_abs_dh, bins=num_bins,
                                  min=bin_edges[0].item(), max=bin_edges[-1].item())
        type_density = type_counts / type_counts.sum()
        eps = 1e-12
        ratio = ref_density / (type_density + eps)
        ratio = ratio.clamp(min=1.0 / max_weight_ratio, max=max_weight_ratio)

        sample_means_rw = torch.zeros(N)
        eff_n_fracs = torch.zeros(N)

        for j in range(N):
            # Look up per-perturbation weight from global ratio
            bin_idx = torch.bucketize(abs_dh_all[:, j], bin_edges[1:-1]).clamp(0, num_bins - 1)
            w_j = ratio[bin_idx]
            w_j_norm = w_j / w_j.sum()
            sample_means_rw[j] = (w_j_norm * rhos[:, j]).sum()
            eff_n_fracs[j] = 1.0 / (w_j_norm ** 2).sum().item() / P

        # Bootstrap CIs over samples
        np.random.seed(seed)
        mean_uw = sample_means_uw.mean().item()
        ci_lo_uw, ci_hi_uw = _bootstrap_ci_numpy(sample_means_uw.numpy(), n_bootstrap, ci)

        mean_rw = sample_means_rw.mean().item()
        ci_lo_rw, ci_hi_rw = _bootstrap_ci_numpy(sample_means_rw.numpy(), n_bootstrap, ci)

        eff_n_frac = eff_n_fracs.mean().item()

        results[key] = {
            "unweighted": {"mean_rho": mean_uw, "ci": (ci_lo_uw, ci_hi_uw)},
            "reweighted": {"mean_rho": mean_rw, "ci": (ci_lo_rw, ci_hi_rw)},
            "weight_stats": {"eff_n_frac": eff_n_frac},
        }

        if verbose:
            print(
                f"  [{ptype} L{layer}] ({len(rhos_parts)} mag combos, P={P}) "
                f"uw ρ={mean_uw:.4f} [{ci_lo_uw:.4f}, {ci_hi_uw:.4f}] | "
                f"rw ρ={mean_rw:.4f} [{ci_lo_rw:.4f}, {ci_hi_rw:.4f}] | "
                f"eff_n={eff_n_frac:.2%}"
            )

    return {
        "reference": {"bin_edges": bin_edges, "density": ref_density},
        "results": results,
    }


def _bootstrap_ci_numpy(data: np.ndarray, n_bootstrap: int, ci: float) -> Tuple[float, float]:
    """Simple bootstrap CI for the mean of a 1-D numpy array."""
    n = len(data)
    means = np.zeros(n_bootstrap)
    for i in range(n_bootstrap):
        sample = np.random.choice(data, size=n, replace=True)
        means[i] = np.mean(sample)
    alpha = (1 - ci) / 2
    return float(np.percentile(means, alpha * 100)), float(np.percentile(means, (1 - alpha) * 100))


# ============================================================================
# Distribution comparison utilities
# ============================================================================

def _wasserstein_1_equal_n(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """1D Wasserstein-1 distance for equal-length samples along last dim."""
    xs = torch.sort(x, dim=-1).values
    ys = torch.sort(y, dim=-1).values
    return (xs - ys).abs().mean(dim=-1)


def compare_deltaC_distributions(
    dc_type: torch.Tensor,
    dc_rand: torch.Tensor,
    *,
    B_perm: int = 2000,
    B_boot: int = 2000,
    alpha: float = 0.05,
    seed: Optional[int] = 0,
    device: Optional[torch.device] = None,
) -> Dict:
    """Compare per-sample delta-C distributions between a perturbation type and random baseline.

    Args:
        dc_type, dc_rand: (S, N) tensors.

    Returns:
        dict with w1_per_sample, w1_mean, w1_mean_ci, p_perm, null_means, boot_means.
    """
    if device is None:
        device = dc_type.device
    dc_type = dc_type.to(device=device, dtype=torch.float32)
    dc_rand = dc_rand.to(device=device, dtype=torch.float32)
    assert dc_type.shape == dc_rand.shape

    S, N = dc_type.shape
    if seed is not None:
        torch.manual_seed(seed)

    w1_per_sample = _wasserstein_1_equal_n(dc_type, dc_rand)
    w1_mean = w1_per_sample.mean()

    idx_boot = torch.randint(0, S, (B_boot, S), device=device)
    boot_means = w1_per_sample[idx_boot].mean(dim=1)
    lo = torch.quantile(boot_means, alpha / 2)
    hi = torch.quantile(boot_means, 1 - alpha / 2)

    pool = torch.cat([dc_type, dc_rand], dim=1)
    null_means = torch.empty(B_perm, device=device)
    base = torch.arange(2 * N, device=device)

    for b in range(B_perm):
        perm_idx = torch.stack([base[torch.randperm(2 * N, device=device)] for _ in range(S)], dim=0)
        A = pool.gather(dim=1, index=perm_idx[:, :N])
        B_t = pool.gather(dim=1, index=perm_idx[:, N:])
        null_means[b] = _wasserstein_1_equal_n(A, B_t).mean()

    p_perm = (1 + (null_means >= w1_mean).sum().item()) / (B_perm + 1)

    return {
        "w1_per_sample": w1_per_sample.detach().cpu(),
        "w1_mean": float(w1_mean.item()),
        "w1_mean_ci": (float(lo.item()), float(hi.item())),
        "p_perm": float(p_perm),
        "null_means": null_means.detach().cpu(),
        "boot_means": boot_means.detach().cpu(),
    }


def load_curvature_change(
    model_name: str, data_name: str, perturbation_type: str,
    layer: int, token: int, magnitude: float, num_pcs: int,
    output_dir: str = None, extreme_selection: dict = None,
):
    """Load experiment results and compute curvature change relative to baseline."""
    if output_dir is None:
        output_dir = DEFAULT_OUTPUT_DIR
    result = load_experiment_result(
        output_dir, model_name, data_name, perturbation_type,
        layer, token, magnitude, num_pcs,
    )
    curvatures = result["curvatures"]
    context_curvatures = np.mean(curvatures[:, :, 3:5], axis=2).T

    base_path = _data_dir()
    with open(f"{base_path}/{data_name}/{model_name}_curvatures.pkl", "rb") as f:
        original_curvatures = pickle.load(f)
    original_curvatures = original_curvatures[:curvatures.shape[1]]
    original_context_curvatures = np.array([
        np.mean(original_curvatures[i][layer][token-2:token+2])
        for i in range(len(original_curvatures))
    ])
    curve_change = context_curvatures - np.expand_dims(original_context_curvatures, axis=1)

    if extreme_selection is not None:
        k = extreme_selection["k"]
        if extreme_selection["mode"] == "tails_topk":
            idx = np.argpartition(-np.abs(curve_change), k-1, axis=1)[:, :k]
        elif extreme_selection["mode"] == "tails_bottomk":
            idx = np.argpartition(np.abs(curve_change), k-1, axis=1)[:, :k]
        else:
            raise ValueError(f"Unknown mode: {extreme_selection['mode']}")
        row_indices = np.arange(curve_change.shape[0])[:, None]
        curve_change = curve_change[row_indices, idx]
    return curve_change


def load_entropy_change(
    model_name: str, data_name: str, perturbation_type: str,
    layer: int, token: int, magnitude: float, num_pcs: int,
    output_dir: str = None, extreme_selection: dict = None,
):
    """Load experiment results and compute entropy change relative to baseline."""
    if output_dir is None:
        output_dir = DEFAULT_OUTPUT_DIR
    result = load_experiment_result(
        output_dir, model_name, data_name, perturbation_type,
        layer, token, magnitude, num_pcs,
    )
    entropies = result["entropies"][:, :, token]

    base_path = _data_dir()
    with open(f"{base_path}/{data_name}/{model_name}_entropies.pkl", "rb") as f:
        original_entropies = pickle.load(f)
    original_context_entropies = np.array([
        original_entropies[i][token] for i in range(entropies.shape[1])
    ])
    return entropies.T - np.expand_dims(original_context_entropies, axis=1)


def query_experiments(output_dir: str = None, **filters):
    """Query experiment index for matching experiments."""
    import json
    if output_dir is None:
        output_dir = DEFAULT_OUTPUT_DIR
    index_path = os.path.join(output_dir, "experiment_index.json")
    if not os.path.exists(index_path):
        return []
    with open(index_path, "r") as f:
        index = json.load(f)
    experiments = index.get("experiments", [])
    field_mapping = {
        "perturb_token": "token", "perturb_layer": "layer",
        "perturb_magnitude": "magnitude", "perturbation_type": "perturbation_type",
    }
    results = []
    for exp in experiments:
        match = True
        for key, value in filters.items():
            field = field_mapping.get(key, key)
            if field in exp and exp[field] != value:
                match = False
                break
        if match:
            results.append(exp)
    return results


# ============================================================================
# Dose matching
# ============================================================================

@torch.no_grad()
def dose_match_within_sentence(
    dC_ref: torch.Tensor, dH_ref: torch.Tensor,
    dC_alt: torch.Tensor, dH_alt: torch.Tensor,
    *, num_qbins: int = 20, per_bin_cap: Optional[int] = None,
    use_abs: bool = True, seed: int = 0, min_per_sentence: int = 30,
) -> Dict:
    """Dose-match alt to ref by matching per-sentence |delta-C| distributions.

    Returns matched subsets with equal perturbation counts per sentence.
    """
    assert dC_ref.shape[1] == dC_alt.shape[1]
    device = dC_ref.device
    g = torch.Generator(device=device).manual_seed(seed)
    Gref, N = dC_ref.shape
    x_ref_all = dC_ref.abs() if use_abs else dC_ref
    x_alt_all = dC_alt.abs() if use_abs else dC_alt

    q = torch.linspace(0.0, 1.0, steps=num_qbins + 1, device=device, dtype=dC_ref.dtype)
    ref_idx_list, alt_idx_list, kept_sents, k_counts = [], [], [], []

    for i in range(N):
        x_ref = x_ref_all[:, i]
        x_alt = x_alt_all[:, i]
        ref_valid = ~torch.isnan(x_ref)
        alt_valid = ~torch.isnan(x_alt)
        if ref_valid.sum() < num_qbins + 5 or alt_valid.sum() < num_qbins + 5:
            continue

        x_ref_v = x_ref[ref_valid]
        x_alt_v = x_alt[alt_valid]
        ref_ids = torch.nonzero(ref_valid, as_tuple=False).squeeze(1)
        alt_ids = torch.nonzero(alt_valid, as_tuple=False).squeeze(1)
        edges = torch.quantile(x_ref_v, q)

        ref_take, alt_take = [], []
        for b in range(num_qbins):
            lo, hi = edges[b], edges[b + 1]
            if b < num_qbins - 1:
                ref_mask = (x_ref_v >= lo) & (x_ref_v < hi)
                alt_mask = (x_alt_v >= lo) & (x_alt_v < hi)
            else:
                ref_mask = (x_ref_v >= lo) & (x_ref_v <= hi)
                alt_mask = (x_alt_v >= lo) & (x_alt_v <= hi)
            ref_bin = torch.nonzero(ref_mask, as_tuple=False).squeeze(1)
            alt_bin = torch.nonzero(alt_mask, as_tuple=False).squeeze(1)
            if ref_bin.numel() == 0 or alt_bin.numel() == 0:
                continue
            m = min(ref_bin.numel(), alt_bin.numel())
            if per_bin_cap is not None:
                m = min(m, per_bin_cap)
            ref_perm = torch.randperm(ref_bin.numel(), generator=g, device=device)[:m]
            alt_perm = torch.randperm(alt_bin.numel(), generator=g, device=device)[:m]
            ref_take.append(ref_ids[ref_bin[ref_perm]])
            alt_take.append(alt_ids[alt_bin[alt_perm]])

        if not ref_take:
            continue
        ref_take = torch.cat(ref_take)
        alt_take = torch.cat(alt_take)
        K = min(ref_take.numel(), alt_take.numel())
        if K < min_per_sentence:
            continue
        ref_idx_list.append(ref_take[:K])
        alt_idx_list.append(alt_take[:K])
        kept_sents.append(i)
        k_counts.append(K)

    if not kept_sents:
        raise RuntimeError("No sentences survived dose matching.")

    kept_sents = torch.tensor(kept_sents, device=device, dtype=torch.long)
    k_counts = torch.tensor(k_counts, device=device, dtype=torch.long)
    Kmin = int(k_counts.min().item())
    M = kept_sents.numel()

    ref_idx = torch.stack([ref_idx_list[j][:Kmin] for j in range(M)], dim=1)
    alt_idx = torch.stack([alt_idx_list[j][:Kmin] for j in range(M)], dim=1)
    cols = torch.arange(M, device=device).unsqueeze(0).expand(Kmin, M)

    return {
        "dC_ref_m": dC_ref[:, kept_sents][ref_idx, cols],
        "dH_ref_m": dH_ref[:, kept_sents][ref_idx, cols],
        "dC_alt_m": dC_alt[:, kept_sents][alt_idx, cols],
        "dH_alt_m": dH_alt[:, kept_sents][alt_idx, cols],
        "sent_idx": kept_sents, "k_per_sentence": k_counts,
        "K_used": Kmin, "num_qbins": num_qbins, "use_abs": use_abs,
    }


@torch.no_grad()
def coupling_after_dose_match(
    dC_ref, dH_ref, dC_alt, dH_alt, *,
    num_qbins=20, per_bin_cap=None, use_abs=True, seed=0, min_per_sentence=30,
):
    """Dose match alt to ref, then compute per-sentence coupling stats on matched subsets."""
    match = dose_match_within_sentence(
        dC_ref, dH_ref, dC_alt, dH_alt,
        num_qbins=num_qbins, per_bin_cap=per_bin_cap,
        use_abs=use_abs, seed=seed, min_per_sentence=min_per_sentence,
    )
    slopes_ref, r_ref = per_sentence_stats(match["dC_ref_m"], match["dH_ref_m"])
    slopes_alt, r_alt = per_sentence_stats(match["dC_alt_m"], match["dH_alt_m"])
    return match, (slopes_ref, r_ref), (slopes_alt, r_alt)
