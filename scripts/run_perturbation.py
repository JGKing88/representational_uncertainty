#!/usr/bin/env python3
"""CLI for running perturbation experiments."""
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
from repr_uncertainty.perturbation.experiment import run_perturbation_experiment, ExperimentResult
from repr_uncertainty.perturbation.persistence import (
    get_result_filename, save_experiment_result, update_experiment_index,
)

torch.set_grad_enabled(False)


def main():
    parser = argparse.ArgumentParser(description="Run perturbation experiments")
    parser.add_argument("--config", type=str, help="Path to YAML config file")
    parser.add_argument("--skip-existing", action="store_true", help="Skip experiments with existing results")
    # Allow CLI overrides
    parser.add_argument("--model-name", type=str)
    parser.add_argument("--data-name", type=str)
    parser.add_argument("--output-dir", type=str)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--num-perturbations", type=int)
    parser.add_argument("--perturb-magnitude", type=float)
    args = parser.parse_args()

    # Build config
    overrides = {k: v for k, v in vars(args).items()
                 if v is not None and k not in ("config", "skip_existing")}
    # Convert CLI arg names (kebab) to field names (snake)
    overrides = {k.replace("-", "_"): v for k, v in overrides.items()}

    if args.config:
        cfg = ExperimentConfig.from_yaml(args.config, **overrides)
    else:
        cfg = ExperimentConfig(**overrides)

    print(cfg)

    if cfg.seed is not None:
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)

    device = cfg.device if cfg.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading model: {cfg.model_name}")
    model, tokenizer = get_hooked_model(cfg.model_name, device=device, cache_dir=cfg.hf_cache_dir)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id

    print(f"Loading data: {cfg.data_name}")
    sentences, tokens = load_perturbation_data(cfg.data_name, tokenizer, num_samples=cfg.num_samples)
    if cfg.seq_length is not None:
        tokens = tokens[:, :cfg.seq_length]
    print(f"Tokens shape: {tokens.shape}")

    for perturb_layer in cfg.perturb_layers:
        for ptype in cfg.perturbation_types:
            print(f"\n{'='*60}")
            print(f"Layer: {perturb_layer}, Type: {ptype}")
            print(f"{'='*60}")

            num_pcs = 0 if ptype in ("rand", "prev") else cfg.num_pcs
            filename = get_result_filename(
                cfg.model_name, cfg.data_name, ptype,
                perturb_layer, cfg.perturb_token, cfg.perturb_magnitude, num_pcs,
                normalize_by_diff=cfg.normalize_by_diff,
                no_normalization=cfg.no_normalization,
            )
            filepath = os.path.join(cfg.output_dir, filename)
            if os.path.exists(filepath) and args.skip_existing:
                print(f"  Skipping (exists: {filename})")
                continue

            # Generate perturbations
            perturbations = get_perturbations(
                ptype, model, tokens, model.cfg.d_model,
                perturb_layer, cfg.perturb_token,
                cfg.num_perturbations, num_pcs,
                cfg.batch_size, n_diffs=cfg.traj_n_diffs,
            )

            # Run experiment
            results = run_perturbation_experiment(
                model, tokens, perturbations,
                perturb_layer, cfg.perturb_token,
                perturb_magnitude=cfg.perturb_magnitude,
                batch_size=cfg.batch_size,
                perturbation_batch_size=cfg.perturbation_batch_size,
                buffer=cfg.buffer,
                collect_all_layer_curvatures=cfg.collect_all_layer_curvatures,
                return_perturbation_vectors=True,
                normalize_by_diff=cfg.normalize_by_diff,
                no_normalization=cfg.no_normalization,
            )

            # Save
            result = ExperimentResult(
                config=asdict(cfg),
                model_name=cfg.model_name,
                data_name=cfg.data_name,
                perturbation_type=ptype,
                perturb_layer=perturb_layer,
                perturb_token=cfg.perturb_token,
                perturb_magnitude=cfg.perturb_magnitude,
                num_pcs=num_pcs,
                timestamp=datetime.now().isoformat(),
                entropies=results["entropies"],
                klds=results["klds"],
                curvatures=results["curvatures"],
                pre_norms=results["pre_norms"],
                post_norms=results["post_norms"],
                pre_distances=results["pre_distances"],
                post_distances=results["post_distances"],
                all_layer_curvatures=results.get("all_layer_curvatures"),
                all_layer_norms=results.get("all_layer_norms"),
                all_layer_distances=results.get("all_layer_distances"),
                perturbation_vectors=results.get("perturbation_vectors"),
            )
            save_experiment_result(result, cfg.output_dir)
            update_experiment_index(cfg.output_dir, result)

    print("\nExperiments complete!")


if __name__ == "__main__":
    main()
