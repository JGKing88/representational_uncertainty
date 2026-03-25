#!/usr/bin/env python3
"""CLI for rank correlation experiments."""
import argparse
import os
import torch
import numpy as np
from datetime import datetime
from dataclasses import asdict

from repr_uncertainty.config import ExperimentConfig
from repr_uncertainty.models import get_hooked_model
from repr_uncertainty.data import load_perturbation_data
from repr_uncertainty.perturbation.generators import get_perturbations
from repr_uncertainty.perturbation.rank_correlation import (
    RankCorrelationResult,
    compute_baseline_logit_ranks,
    save_baseline_ranks, load_baseline_ranks,
    save_baseline_entropies, load_baseline_entropies,
    save_rank_correlation_result,
    run_rank_correlation_experiment,
    get_baseline_ranks_filename, get_baseline_entropies_filename,
)
from repr_uncertainty.utils import compute_entropy

torch.set_grad_enabled(False)


def main():
    parser = argparse.ArgumentParser(description="Run rank correlation experiments")
    parser.add_argument("--config", type=str, help="Path to YAML config file")
    parser.add_argument("--top-k", type=int, default=None)
    args = parser.parse_args()

    if args.config:
        cfg = ExperimentConfig.from_yaml(args.config)
    else:
        cfg = ExperimentConfig()

    print(cfg)

    if cfg.seed is not None:
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)

    device = cfg.device if cfg.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer = get_hooked_model(cfg.model_name, device=device, cache_dir=cfg.hf_cache_dir)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id

    _, tokens = load_perturbation_data(cfg.data_name, tokenizer, num_samples=cfg.num_samples)
    rank_token = cfg.perturb_token + 1

    # Compute or load baseline ranks
    baseline_path = os.path.join(cfg.output_dir,
                                 get_baseline_ranks_filename(cfg.model_name, cfg.data_name, rank_token))
    if os.path.exists(baseline_path):
        print(f"Loading baseline ranks from {baseline_path}")
        baseline_ranks = load_baseline_ranks(cfg.model_name, cfg.data_name, rank_token, cfg.output_dir)
    else:
        print("Computing baseline ranks...")
        baseline_ranks = compute_baseline_logit_ranks(model, tokens, rank_token, batch_size=cfg.batch_size)
        save_baseline_ranks(baseline_ranks, cfg.model_name, cfg.data_name, rank_token, cfg.output_dir)

    # Compute or load baseline entropies
    ent_path = os.path.join(cfg.output_dir,
                            get_baseline_entropies_filename(cfg.model_name, cfg.data_name, rank_token))
    if os.path.exists(ent_path):
        baseline_entropies = load_baseline_entropies(cfg.model_name, cfg.data_name, rank_token, cfg.output_dir)
    else:
        print("Computing baseline entropies...")
        logits = model.run_with_hooks(tokens.to(device), return_type="logits").detach().cpu().float()
        probs = torch.softmax(logits[:, rank_token, :], dim=-1)
        baseline_entropies = compute_entropy(probs)
        save_baseline_entropies(baseline_entropies, cfg.model_name, cfg.data_name, rank_token, cfg.output_dir)

    for perturb_layer in cfg.perturb_layers:
        for ptype in cfg.perturbation_types:
            print(f"\nLayer: {perturb_layer}, Type: {ptype}")
            num_pcs = 0 if ptype in ("rand", "prev") else cfg.num_pcs

            perturbations = get_perturbations(
                ptype, model, tokens, model.cfg.d_model,
                perturb_layer, cfg.perturb_token,
                cfg.num_perturbations, num_pcs, cfg.batch_size,
            )

            results = run_rank_correlation_experiment(
                model, tokens, perturbations,
                perturb_layer, cfg.perturb_token,
                baseline_ranks,
                perturb_magnitude=cfg.perturb_magnitude,
                batch_size=cfg.batch_size,
                perturbation_batch_size=cfg.perturbation_batch_size,
                normalize_by_diff=cfg.normalize_by_diff,
                no_normalization=cfg.no_normalization,
                top_k=args.top_k,
                baseline_entropies=baseline_entropies,
            )

            result = RankCorrelationResult(
                config=asdict(cfg),
                model_name=cfg.model_name,
                data_name=cfg.data_name,
                perturbation_type=ptype,
                perturb_layer=perturb_layer,
                perturb_token=cfg.perturb_token,
                perturb_magnitude=cfg.perturb_magnitude,
                timestamp=datetime.now().isoformat(),
                num_pcs=num_pcs,
                spearman_rhos=results["spearman_rhos"],
                delta_entropies=results.get("delta_entropies"),
            )
            save_rank_correlation_result(result, cfg.output_dir, top_k=args.top_k)

    print("\nRank correlation experiments complete!")


if __name__ == "__main__":
    main()
