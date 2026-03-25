"""Save/load experiment results and experiment index."""
import os
import json
import time
import pickle
from dataclasses import asdict


def get_result_filename(model_name: str, data_name: str, perturb_type: str,
                        layer: int, token: int, magnitude: float, num_pcs: int,
                        normalize_by_diff: bool = False,
                        no_normalization: bool = False) -> str:
    """Deterministic filename for experiment results."""
    assert not (normalize_by_diff and no_normalization), \
        "normalize_by_diff and no_normalization cannot both be True"
    model_short = model_name.split("/")[-1]
    fname = f"{model_short}_{data_name}_{perturb_type}_layer{layer}_token{token}_mag{magnitude}_pcs{num_pcs}"
    if normalize_by_diff:
        fname += "_diffnorm"
    if no_normalization:
        fname += "_nonorm"
    return fname + ".pkl"


def save_experiment_result(result, output_dir: str) -> str:
    """Save experiment result to a deterministic filename."""
    num_pcs = result.num_pcs if result.num_pcs is not None else 0
    config = result.config if isinstance(result.config, dict) else {}
    normalize_by_diff = config.get("normalize_by_diff", False)
    no_normalization = config.get("no_normalization", False)

    filename = get_result_filename(
        result.model_name, result.data_name, result.perturbation_type,
        result.perturb_layer, result.perturb_token, result.perturb_magnitude, num_pcs,
        normalize_by_diff=normalize_by_diff, no_normalization=no_normalization,
    )
    filepath = os.path.join(output_dir, filename)
    os.makedirs(output_dir, exist_ok=True)
    with open(filepath, "wb") as f:
        pickle.dump(asdict(result), f)
    print(f"Saved: {filepath}")
    return filepath


def load_experiment_result(output_dir: str, model_name: str, data_name: str,
                           perturb_type: str, layer: int, token: int,
                           magnitude: float, num_pcs: int,
                           normalize_by_diff: bool = False,
                           no_normalization: bool = False) -> dict:
    """Load result using the same parameters used to create it."""
    if perturb_type in ("prev", "rand"):
        num_pcs = 0
    filename = get_result_filename(
        model_name, data_name, perturb_type, layer, token, magnitude, num_pcs,
        normalize_by_diff=normalize_by_diff, no_normalization=no_normalization,
    )
    filepath = os.path.join(output_dir, filename)
    with open(filepath, "rb") as f:
        return pickle.load(f)


def update_experiment_index(output_dir: str, result):
    """Append experiment metadata to JSON index for easy discovery."""
    index_path = os.path.join(output_dir, "experiment_index.json")

    num_pcs = result.num_pcs if result.num_pcs is not None else 0
    config = result.config if isinstance(result.config, dict) else {}
    normalize_by_diff = config.get("normalize_by_diff", False)
    no_normalization = config.get("no_normalization", False)

    entry = {
        "filename": get_result_filename(
            result.model_name, result.data_name, result.perturbation_type,
            result.perturb_layer, result.perturb_token, result.perturb_magnitude, num_pcs,
            normalize_by_diff=normalize_by_diff, no_normalization=no_normalization,
        ),
        "model_name": result.model_name,
        "data_name": result.data_name,
        "perturbation_type": result.perturbation_type,
        "layer": result.perturb_layer,
        "token": result.perturb_token,
        "magnitude": result.perturb_magnitude,
        "num_pcs": num_pcs,
        "timestamp": result.timestamp,
    }

    if os.path.exists(index_path):
        try:
            with open(index_path, "r") as f:
                index = json.load(f)
        except json.JSONDecodeError:
            backup_path = f"{index_path}.corrupted_backup_{int(time.time())}"
            print(f"Warning: experiment_index.json corrupted. Backing up to {backup_path}")
            os.rename(index_path, backup_path)
            index = {"experiments": []}
    else:
        index = {"experiments": []}

    # Update existing or append
    existing_idx = None
    for i, exp in enumerate(index["experiments"]):
        if exp["filename"] == entry["filename"]:
            existing_idx = i
            break

    if existing_idx is not None:
        index["experiments"][existing_idx] = entry
    else:
        index["experiments"].append(entry)

    # Atomic write
    temp_path = index_path + ".tmp"
    try:
        with open(temp_path, "w") as f:
            json.dump(index, f, indent=2)
        os.replace(temp_path, index_path)
    except Exception:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        raise
