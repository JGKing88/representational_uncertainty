"""Feature recording pipeline.

Records entropy, curvature, surprisal, distances, magnitudes, and other features
from transformer hidden states. All functions accept explicit path/device/batch_size
parameters instead of relying on module-level globals.
"""
import os
import pickle
import time
import random

import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm

from ..config import RecordingConfig
from ..models import get_hf_model, get_input_device
from ..data import load_data
from ..utils import normalized, compute_model_curvature
from .subspace import (
    compute_traj_space_basis, compute_act_space_basis,
    compute_rand_space_basis, compute_prev_traj_space_basis,
    compute_subspace_curvature,
)


torch.set_grad_enabled(False)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def safe_pickle_dump(obj, file_path):
    directory = os.path.dirname(file_path)
    if directory and not os.path.exists(directory):
        os.makedirs(directory)
    with open(file_path, "wb") as f:
        pickle.dump(obj, f)


def compute_model_activations(model, indexed_tokens, device, use_tqdm=True, nan_handling="zero"):
    """Get model hidden states for each token sequence.

    Returns:
        all_layers: list of hidden states, each element is a list of (T, d_model) tensors per layer.
    """
    model.eval()
    all_layers = []
    nan_indices = []

    for i in tqdm(range(len(indexed_tokens)), disable=not use_tqdm):
        tokens_tensor = torch.tensor(indexed_tokens[i]).to(device)
        tokens_tensor = tokens_tensor.unsqueeze(0)

        with torch.no_grad():
            outputs = model(tokens_tensor, output_hidden_states=True, output_attentions=False)
            hidden_states = outputs["hidden_states"]
            hidden_states = [x.squeeze(0).cpu() for x in hidden_states]

            has_nan = any(torch.isnan(x).any() for x in hidden_states)
            if has_nan:
                nan_indices.append(i)
                if nan_handling == "raise":
                    raise ValueError(f"NaN detected at sample {i}")
                elif nan_handling == "skip":
                    continue
                elif nan_handling == "zero":
                    hidden_states = [torch.nan_to_num(x, nan=0.0) for x in hidden_states]

        all_layers.append(hidden_states)

    if nan_indices:
        print(f"Warning: NaN values in {len(nan_indices)} samples: "
              f"{nan_indices[:10]}{'...' if len(nan_indices) > 10 else ''}")

    torch.cuda.empty_cache()
    return all_layers


# ---------------------------------------------------------------------------
# Module-level save functions (accept explicit parameters)
# ---------------------------------------------------------------------------

def save_curvatures(model, tokenized_sentences, model_name, data_name,
                    save=True, base_path=".", device="cuda", batch_size=128):
    filepath = f"{base_path}/{data_name}/{model_name}_curvatures.pkl"
    print(f"Saving curvatures to {filepath}")
    new_curvatures = []
    input_ids = tokenized_sentences["input_ids"]
    attention_mask = tokenized_sentences["attention_mask"]

    for i in tqdm(range(0, len(input_ids), batch_size)):
        batch_ids = input_ids[i:i+batch_size].to(device)
        batch_mask = attention_mask[i:i+batch_size].to(device)
        activations = compute_model_activations(model, batch_ids, device, use_tqdm=False)
        curvatures = np.array(compute_model_curvature(activations)["all_layer_curve_all"])
        for sample_idx in range(len(batch_ids)):
            seq_len = batch_mask[sample_idx].sum()
            new_curvatures.append(curvatures[sample_idx, :, :seq_len-2])
        del activations, curvatures
        torch.cuda.empty_cache()

    if save:
        safe_pickle_dump(new_curvatures, filepath)
    return new_curvatures


def save_magnitudes(model, tokenized_sentences, model_name, data_name,
                    save=True, base_path=".", device="cuda", batch_size=128):
    filepath = f"{base_path}/{data_name}/{model_name}_magnitudes.pkl"
    print(f"Saving magnitudes to {filepath}")
    new_means = []
    input_ids = tokenized_sentences["input_ids"]
    attention_mask = tokenized_sentences["attention_mask"]

    for i in tqdm(range(0, len(input_ids), batch_size)):
        batch_ids = input_ids[i:i+batch_size].to(device)
        batch_mask = attention_mask[i:i+batch_size].to(device)
        batch_activations = compute_model_activations(model, batch_ids, device)
        batch_activations = np.array(batch_activations)
        batch_means = np.array([np.linalg.norm(batch_activations[j], axis=-1)
                                for j in range(len(batch_activations))])
        for j in range(len(batch_ids)):
            if i + j < len(input_ids):
                seq_len = batch_mask[j].sum().item()
                new_means.append(batch_means[j, :, :seq_len])
        del batch_activations, batch_means
        torch.cuda.empty_cache()

    if save:
        safe_pickle_dump(new_means, filepath)
    return new_means


def save_means(model, tokenized_sentences, model_name, data_name,
               save=True, base_path=".", device="cuda", batch_size=128):
    filepath = f"{base_path}/{data_name}/{model_name}_means.pkl"
    print(f"Saving means to {filepath}")
    new_means = []
    input_ids = tokenized_sentences["input_ids"]
    attention_mask = tokenized_sentences["attention_mask"]

    for i in tqdm(range(0, len(input_ids), batch_size)):
        batch_ids = input_ids[i:i+batch_size].to(device)
        batch_mask = attention_mask[i:i+batch_size].to(device)
        batch_activations = compute_model_activations(model, batch_ids, device)
        batch_activations = np.array(batch_activations)
        batch_means = np.array([np.mean(batch_activations[j], axis=-1)
                                for j in range(len(batch_activations))])
        for j in range(len(batch_ids)):
            if i + j < len(input_ids):
                seq_len = batch_mask[j].sum().item()
                new_means.append(batch_means[j, :, :seq_len])
        del batch_activations, batch_means
        torch.cuda.empty_cache()

    if save:
        safe_pickle_dump(new_means, filepath)
    return new_means


def save_distances(model, tokenized, model_name, data_name,
                   save=True, base_path=".", device="cuda", batch_size=128):
    filepath = f"{base_path}/{data_name}/{model_name}_distances.pkl"
    print(f"Saving distances to {filepath}")
    final_distances = []
    input_ids = tokenized["input_ids"]
    attention_mask = tokenized["attention_mask"]

    for i in tqdm(range(0, len(input_ids), batch_size)):
        batch_ids = input_ids[i:i+batch_size].to(device)
        batch_mask = attention_mask[i:i+batch_size].to(device)
        batch_activations = compute_model_activations(model, batch_ids, device)
        batch_activations = np.array(batch_activations)
        difference_vectors = batch_activations[:, :, 1:] - batch_activations[:, :, :-1]
        distances = np.linalg.norm(difference_vectors, axis=-1)
        for j in range(len(batch_ids)):
            if i + j < len(input_ids):
                seq_len = batch_mask[j].sum().item()
                final_distances.append(distances[j, :, :seq_len-1])

    if save:
        safe_pickle_dump(final_distances, filepath)
    return final_distances


def save_surprisals(model, tokenized, model_name, data_name,
                    save=True, base_path=".", device="cuda", batch_size=128):
    filepath = f"{base_path}/{data_name}/{model_name}_surprisals.pkl"
    print(f"Saving surprisals to {filepath}")
    model.eval()
    surprisals = []
    input_ids = tokenized["input_ids"]
    attention_mask = tokenized["attention_mask"]
    input_device = get_input_device(model)

    with torch.no_grad():
        for i in tqdm(range(0, len(input_ids), batch_size)):
            batch_ids = input_ids[i:i+batch_size].to(input_device)
            batch_mask = attention_mask[i:i+batch_size].to(input_device)
            outputs = model(input_ids=batch_ids, attention_mask=batch_mask)
            logits = outputs.logits.float()
            log_probs = torch.log_softmax(logits, dim=-1)

            for j in range(batch_ids.size(0)):
                seq_len = batch_mask[j].sum()
                next_token_log_probs = log_probs[j, :seq_len-1]
                next_tokens = batch_ids[j, 1:seq_len]
                surprisal = -torch.gather(next_token_log_probs, 1, next_tokens.unsqueeze(-1)).squeeze(-1)
                surprisals.append(surprisal.cpu().numpy())

            del outputs, logits, log_probs
            torch.cuda.empty_cache()

    n_bad = sum(1 for s in surprisals if not np.all(np.isfinite(s)))
    if n_bad > 0:
        print(f"WARNING: {n_bad}/{len(surprisals)} samples have non-finite surprisals")

    if save:
        safe_pickle_dump(surprisals, filepath)
    return surprisals


def save_entropies(model, tokenized, model_name, data_name, alpha=None,
                   save=True, base_path=".", device="cuda", batch_size=128):
    suffix = f"_renyi_{alpha}_entropies" if alpha is not None else "_entropies"
    filepath = f"{base_path}/{data_name}/{model_name}{suffix}.pkl"
    print(f"Saving entropies to {filepath}")

    model.eval()
    entropies = []
    input_ids = tokenized["input_ids"]
    attention_mask = tokenized["attention_mask"]
    input_device = get_input_device(model)

    for i in tqdm(range(0, len(input_ids), batch_size)):
        batch_ids = input_ids[i:i+batch_size].to(input_device)
        batch_mask = attention_mask[i:i+batch_size].to(input_device)

        with torch.no_grad():
            outputs = model(input_ids=batch_ids, attention_mask=batch_mask)
            logits = outputs.logits.float()
            probs = torch.softmax(logits, dim=-1)
            if alpha is not None and alpha != 1:
                entropy = (1 / (1 - alpha)) * torch.log(torch.sum(probs ** alpha, dim=-1))
            else:
                log_probs = torch.log_softmax(logits, dim=-1)
                entropy = -torch.sum(probs * log_probs, dim=-1)

            for j in range(batch_ids.size(0)):
                seq_len = batch_mask[j].sum().item()
                entropies.append(entropy[j, :seq_len].detach().cpu().numpy())

            del outputs, logits, probs, entropy
        torch.cuda.empty_cache()

    n_bad = sum(1 for e in entropies if not np.all(np.isfinite(e)))
    if n_bad > 0:
        print(f"WARNING: {n_bad}/{len(entropies)} samples have non-finite entropies")

    if save:
        safe_pickle_dump(entropies, filepath)
    return entropies


def save_embedding_entropies(model, tokenized, model_name, data_name,
                             layer_idx=0, save=True, base_path=".",
                             device="cuda", batch_size=128):
    filepath = f"{base_path}/{data_name}/{model_name}_embedding_entropies_layer{layer_idx}_noln.pkl"
    model.eval()
    entropies = []

    if "pythia" in model_name:
        unembedding = model.embed_out
    elif "gpt2" in model_name:
        unembedding = model.lm_head
    elif "opt" in model_name:
        unembedding = model.lm_head
    else:
        raise ValueError(f"Model {model_name} not supported for embedding entropies")

    input_ids = tokenized["input_ids"]
    attention_mask = tokenized["attention_mask"]
    input_device = get_input_device(model)

    for i in tqdm(range(0, len(input_ids), batch_size)):
        batch_ids = input_ids[i:i+batch_size].to(input_device)
        batch_mask = attention_mask[i:i+batch_size].to(input_device)

        with torch.no_grad():
            batch_embeddings = model(input_ids=batch_ids, attention_mask=batch_mask,
                                     output_hidden_states=True)
            batch_embeddings = batch_embeddings.hidden_states[layer_idx]
            batch_logits = unembedding(batch_embeddings).float()
            probs = torch.softmax(batch_logits, dim=-1)
            log_probs = torch.log_softmax(batch_logits, dim=-1)
            entropy = -torch.sum(probs * log_probs, dim=-1)

            for j in range(batch_ids.size(0)):
                seq_len = batch_mask[j].sum().item()
                entropies.append(entropy[j, :seq_len].detach().cpu().numpy())

            del batch_embeddings, batch_logits, probs, log_probs, entropy
            torch.cuda.empty_cache()

    if save:
        safe_pickle_dump(entropies, filepath)
    return entropies


def save_layer_activations(model, tokenized, model_name, data_name,
                           layer_idx=0, save=True, base_path=".",
                           device="cuda", batch_size=128):
    filepath = f"{base_path}/{data_name}/{model_name}_layer{layer_idx}_activations.pkl"
    print(f"Saving layer activations to {filepath}")
    embeddings = []
    input_device = get_input_device(model)

    for i in tqdm(range(0, len(tokenized["input_ids"]), batch_size)):
        batch_ids = tokenized["input_ids"][i:i+batch_size].to(input_device)
        batch_mask = tokenized["attention_mask"][i:i+batch_size].to(input_device)
        batch_activations = compute_model_activations(model, batch_ids, input_device)
        for j in range(len(batch_ids)):
            embeddings.append(batch_activations[j][layer_idx][:batch_mask[j].sum().item()])

    if save:
        safe_pickle_dump(embeddings, filepath)
    return embeddings


def save_subspace_curvatures(model, tokenized_sentences, model_name, data_name,
                              subspace_type="traj_space", num_pcs=5,
                              save=True, base_path=".", device="cuda", batch_size=128):
    suffix = f"subspace_curvatures_{subspace_type}_k{num_pcs}"
    filepath = f"{base_path}/{data_name}/{model_name}_{suffix}.pkl"
    print(f"Saving {suffix} to {filepath}")

    input_ids = tokenized_sentences["input_ids"]
    attention_mask = tokenized_sentences["attention_mask"]
    num_samples = len(input_ids)

    # Determine number of layers from a probe forward pass
    probe = input_ids[:1].to(device)
    with torch.no_grad():
        probe_out = model(probe, output_hidden_states=True)
    num_layers = len(probe_out.hidden_states)
    d_model_size = probe_out.hidden_states[0].shape[-1]
    del probe_out
    torch.cuda.empty_cache()

    rand_bases = None
    if subspace_type == "rand_space":
        rand_bases = [compute_rand_space_basis(d_model_size, num_pcs) for _ in range(num_layers)]

    if subspace_type not in ("traj_space", "act_space", "rand_space", "prev_traj_space"):
        raise ValueError(f"Unknown subspace_type: {subspace_type}")

    all_curvatures = []
    for i in tqdm(range(0, num_samples, batch_size), desc=f"Subspace curvature ({subspace_type})"):
        batch_ids = input_ids[i:i+batch_size].to(device)
        batch_mask = attention_mask[i:i+batch_size].to(device)
        batch_acts = compute_model_activations(model, batch_ids, device, use_tqdm=False)
        actual_batch_size = len(batch_acts)

        layer_curvatures = []
        for layer_idx in range(num_layers):
            layer_stack = torch.stack([batch_acts[s][layer_idx] for s in range(actual_batch_size)])
            if subspace_type == "traj_space":
                basis = compute_traj_space_basis(layer_stack, num_pcs)
            elif subspace_type == "act_space":
                basis = compute_act_space_basis(layer_stack, num_pcs)
            elif subspace_type == "rand_space":
                basis = rand_bases[layer_idx]
            elif subspace_type == "prev_traj_space":
                basis = compute_prev_traj_space_basis(layer_stack, num_pcs)
            curvs = compute_subspace_curvature(layer_stack.float(), basis.float())
            layer_curvatures.append(curvs)

        layer_curvatures = np.array(layer_curvatures)
        for j in range(actual_batch_size):
            seq_len = batch_mask[j].sum().item()
            sample_curvs = layer_curvatures[:, j, :seq_len-2]
            all_curvatures.append(sample_curvs)

        del batch_acts, layer_curvatures
        torch.cuda.empty_cache()

    if save:
        safe_pickle_dump(all_curvatures, filepath)
    return all_curvatures


def save_continuation_entropy(model, tokenizer, tokenized,
                               model_name, data_name, target_token,
                               beam_width=50, depth=3, sample_size=3,
                               verbose=False, display_sample_size=3,
                               save=True, base_path="."):
    filepath = (f"{base_path}/{data_name}/{model_name}_continuation_entropy_"
                f"{target_token}_{beam_width}_{depth}_{sample_size}.pkl")
    print(f"Saving continuation entropy to {filepath}")

    model.eval()
    dev = next(model.parameters()).device
    input_ids = tokenized["input_ids"][:sample_size]
    attention_mask = tokenized["attention_mask"][:sample_size]

    start_time = time.time()
    times_per_seq = []
    display_sample_size = min(display_sample_size, len(input_ids))
    sample_indices = random.sample(range(len(input_ids)), display_sample_size)
    all_entropies = []

    for i in tqdm(range(len(input_ids)), desc="Sequences"):
        seq_start = time.time()
        prefix_len = attention_mask[i].sum().item()
        if target_token > prefix_len:
            raise ValueError(f"Sequence {i} shorter than target token {target_token}")

        prefix = input_ids[i, :target_token+1].unsqueeze(0).to(dev)
        path_probs = []

        def recurse(cur_prefix, level, prob_so_far, tokens_so_far, probs_so_far, idxs_so_far):
            if level == depth:
                path_probs.append(prob_so_far)
                return
            with torch.no_grad():
                out = model(cur_prefix)
                logits = out.logits[:, -1, :].float()
                probs = torch.softmax(logits, dim=-1)
                top_p, top_t = torch.topk(probs, beam_width, dim=-1)
            for k in range(beam_width):
                tok_id = top_t[0, k].unsqueeze(0).unsqueeze(0)
                p = top_p[0, k].item()
                new_prefix = torch.cat([cur_prefix, tok_id.to(dev)], dim=1)
                recurse(new_prefix, level + 1, prob_so_far * p,
                        tokens_so_far + [tok_id.item()],
                        probs_so_far + [p], idxs_so_far + [k])
                del new_prefix
                torch.cuda.empty_cache()

        recurse(prefix, 0, 1.0, [], [], [])
        probs_tensor = torch.tensor(path_probs, device=dev)
        probs_tensor = probs_tensor / probs_tensor.sum()
        eps = 1e-10
        entropy = -torch.sum(probs_tensor * torch.log(probs_tensor + eps)).item()
        all_entropies.append(entropy)

        times_per_seq.append(time.time() - seq_start)
        if verbose or i % 10 == 0:
            avg = sum(times_per_seq) / len(times_per_seq)
            remaining = avg * (len(input_ids) - i - 1)
            print(f"Seq {i+1} done in {times_per_seq[-1]:.2f}s. Est. rem: {remaining/60:.2f}m")
        del probs_tensor
        torch.cuda.empty_cache()

    total = time.time() - start_time
    print(f"Total time: {total:.2f}s. Avg/seq: {sum(times_per_seq)/len(times_per_seq):.2f}s")

    if save:
        safe_pickle_dump(all_entropies, filepath)
    return all_entropies


def save_pmis(model, tokenized, model_name, data_name,
              save=True, base_path=".", device="cuda", batch_size=128):
    filepath = f"{base_path}/{data_name}/{model_name}_pmis.pkl"
    print(f"Saving PMIs to {filepath}")
    model.eval()
    pmis = []
    input_ids = tokenized["input_ids"]
    attention_mask = tokenized["attention_mask"]
    with open(f"{base_path}/marginal_probs/{model_name}.pkl", "rb") as f:
        marginal_probs = pickle.load(f)
    marginal_probs = torch.tensor(marginal_probs).to(device)

    for i in tqdm(range(0, len(input_ids), batch_size)):
        batch_ids = input_ids[i:i+batch_size].to(device)
        batch_mask = attention_mask[i:i+batch_size].to(device)
        with torch.no_grad():
            outputs = model(input_ids=batch_ids, attention_mask=batch_mask)
            logits = outputs.logits.float()
            probs = torch.softmax(logits, dim=-1)
            pmi = (torch.log(probs) - torch.log(marginal_probs.float())) * probs
            pmi = torch.sum(pmi, dim=-1)
            for j in range(batch_ids.size(0)):
                seq_len = batch_mask[j].sum().item()
                pmis.append(pmi[j, :seq_len].detach().cpu().numpy())
            del outputs, logits, probs
        torch.cuda.empty_cache()

    if save:
        safe_pickle_dump(pmis, filepath)
    return pmis


def save_marginal_probs_on_data(model, tokenized, model_name, data_name,
                                 save=True, base_path=".", batch_size=128):
    filepath = f"{base_path}/{data_name}/{model_name}_marginal_probs.pkl"
    print(f"Saving marginal probs to {filepath}")
    with open(f"{base_path}/marginal_probs/{model_name}.pkl", "rb") as f:
        marginal_probs = pickle.load(f)
    token_marginal_probs = []
    for i in tqdm(range(0, len(tokenized["input_ids"]), batch_size)):
        batch_ids = tokenized["input_ids"][i:i+batch_size].numpy()
        seq_len = tokenized["attention_mask"][i:i+batch_size].sum(dim=1).numpy()
        for j in range(len(batch_ids)):
            token_marginal_probs.append(marginal_probs[batch_ids[j, :seq_len[j]]])
    if save:
        safe_pickle_dump(token_marginal_probs, filepath)
    return token_marginal_probs


def save_embeddings_curvature(model, tokenized, model_name, data_name,
                               save=True, base_path=".", device="cuda", batch_size=128):
    filepath = f"{base_path}/{data_name}/{model_name}_embeddings_curvature.pkl"
    print(f"Saving embeddings curvature to {filepath}")

    if "pythia" in model_name:
        embedding_weight = model.gpt_neox.embed_in
    elif "gpt2" in model_name:
        embedding_weight = model.transformer.wte
    elif "opt" in model_name:
        embedding_weight = model.model.decoder.embed_tokens
    else:
        raise ValueError(f"Model {model_name} not supported for embedding curvature")

    def _calculate_curvature(layer_act):
        sent_act = [torch.diff(x, axis=0).cpu() for x in layer_act]
        sent_act = [normalized(x) for x in sent_act]
        curvature = []
        for vec in sent_act:
            curve = [np.dot(vec[idx, :], vec[idx + 1, :]) for idx in range(vec.shape[0] - 1)]
            curve = np.clip(curve, -1, 1)
            curvature.append(np.arccos(curve))
        return curvature

    curvatures = []
    for i in tqdm(range(0, len(tokenized["input_ids"]), batch_size)):
        batch_ids = tokenized["input_ids"][i:i+batch_size].to(device)
        seq_len = tokenized["attention_mask"][i:i+batch_size].sum(dim=1)
        batch_embeddings = embedding_weight(batch_ids).detach().cpu()
        curves = np.array(_calculate_curvature(batch_embeddings))
        for j in range(len(batch_ids)):
            curvatures.append(curves[j, :seq_len[j]-2])

    if save:
        safe_pickle_dump(curvatures, filepath)
    return curvatures


def compute_discrete_second_differences(trajectory, h=1.0):
    """Compute discrete second differences for a trajectory.

    Args:
        trajectory: (N, d) array of points.
        h: spacing between points.

    Returns:
        smoothness: (N-2,) array of scaled second-difference norms.
    """
    N, d = trajectory.shape
    if N < 3:
        raise ValueError("Trajectory must have at least 3 points.")
    second_diff = (trajectory[2:] - 2 * trajectory[1:-1] + trajectory[:-2]) / (h ** 2)
    norms = np.linalg.norm(second_diff, axis=1)
    n_min = np.min(norms)
    n_max = np.max(norms)
    scaled = []
    for v, norm in zip(second_diff, norms):
        if norm == 0:
            scaled.append(v)
        else:
            s = (norm - n_min) / (n_max - n_min) if n_max > n_min else 0
            scaled.append(s * (v / norm))
    return np.linalg.norm(scaled, axis=1) ** 2


def save_second_differences(model, tokenized_sentences, model_name, data_name,
                             save=True, base_path=".", device="cuda", batch_size=128):
    filepath = f"{base_path}/{data_name}/{model_name}_second_differences.pkl"
    print(f"Saving second differences to {filepath}")
    activations = np.array(compute_model_activations(model, tokenized_sentences["input_ids"], device))
    second_differences = np.zeros((activations.shape[0], activations.shape[1], activations.shape[2]-2))
    for i in range(activations.shape[0]):
        for j in range(activations.shape[1]):
            second_differences[i, j] = compute_discrete_second_differences(activations[i, j])
    if save:
        safe_pickle_dump(second_differences, filepath)
    del activations, second_differences
    torch.cuda.empty_cache()
    return None


def save_sobolev_norms(model, tokenized_sentences, model_name, data_name,
                        save=True, base_path=".", device="cuda", batch_size=128):
    from scipy.interpolate import UnivariateSpline
    from scipy.integrate import cumulative_trapezoid

    def _compute_sobolev_norm_per_position(trajectory, t=None):
        N, d = trajectory.shape
        if t is None:
            t = np.linspace(0, 1, N)
        total_cum_norm = np.zeros(N)
        for j in range(d):
            f = UnivariateSpline(t, trajectory[:, j], s=0)
            f_prime = f.derivative(n=1)
            f_double = f.derivative(n=2)
            integrand = f(t)**2 + f_prime(t)**2 + f_double(t)**2
            cum_integral = cumulative_trapezoid(integrand, t, initial=0)
            total_cum_norm += cum_integral
        return total_cum_norm

    filepath = f"{base_path}/{data_name}/{model_name}_sobolev_norms.pkl"
    print(f"Saving sobolev norms to {filepath}")
    activations = np.array(compute_model_activations(model, tokenized_sentences["input_ids"][:100], device))
    sobolev_norms = np.zeros((activations.shape[0], activations.shape[1], activations.shape[2]))
    for i in tqdm(range(activations.shape[0])):
        for j in range(activations.shape[1]):
            sobolev_norms[i, j] = _compute_sobolev_norm_per_position(activations[i, j])
    if save:
        safe_pickle_dump(sobolev_norms, filepath)
    del activations, sobolev_norms
    torch.cuda.empty_cache()
    return None


def generate_and_save_gen_data(model, model_name, tokenizer, data_name, gen_type,
                                num_samples=5000, max_new_tokens=20,
                                save=True, base_path=".", device="cuda", batch_size=128):
    """Generate continuations from a model and save as tokenized data."""
    from ..data import load_data as _load_data
    sentences, _ = _load_data(data_name, tokenizer, num_samples=num_samples, data_dir=base_path)
    starting_tokens = tokenizer.batch_encode_plus(sentences, padding=True, return_tensors="pt")["input_ids"][:, :5].to(device)
    continuations = []
    for i in tqdm(range(0, num_samples, batch_size)):
        batch = starting_tokens[i:i+batch_size]
        try:
            if gen_type == "beam":
                continuations.append(model.generate(batch, attention_mask=None, max_new_tokens=max_new_tokens,
                                                     return_dict_in_generate=False, num_beams=5,
                                                     pad_token_id=tokenizer.eos_token_id).cpu())
            elif gen_type == "sample":
                continuations.append(model.generate(batch, attention_mask=None, max_new_tokens=max_new_tokens,
                                                     return_dict_in_generate=False, do_sample=True, top_k=50,
                                                     pad_token_id=tokenizer.eos_token_id).cpu())
            elif gen_type == "greedy":
                continuations.append(model.generate(batch, attention_mask=None, max_new_tokens=max_new_tokens,
                                                     return_dict_in_generate=False,
                                                     pad_token_id=tokenizer.eos_token_id).cpu())
        except Exception:
            print(f"Error generating for batch {i}")
        torch.cuda.empty_cache()
    continuations = torch.cat(continuations, dim=0)
    attention_mask = torch.ones_like(continuations)
    tokenized_sentences = {"input_ids": continuations, "attention_mask": attention_mask}
    if save:
        safe_pickle_dump(tokenized_sentences, f"{base_path}/datasets/{model_name}_{data_name}_{gen_type}_gen_data.pkl")
    return tokenized_sentences


def approximate_marginal_token_probabilities(model, tokenizer, model_name,
                                               max_length=30, num_samples=1000,
                                               plot_interval=50, save=True,
                                               base_path=".", device="cuda"):
    """Approximate marginal token probabilities by sampling from the model."""
    vocab_size = model.config.vocab_size
    accumulated_probs = np.zeros(vocab_size)
    total_num_probs = 0

    for i in tqdm(range(num_samples)):
        bos_id = tokenizer.bos_token_id
        input_ids = torch.tensor([bos_id]).unsqueeze(0).to(device)
        try:
            sentence_ids = model.generate(input_ids, max_new_tokens=max_length,
                                           pad_token_id=tokenizer.eos_token_id,
                                           do_sample=True, top_k=1000)
        except Exception:
            continue
        with torch.no_grad():
            logits = model(sentence_ids).logits.float()
            probs = torch.softmax(logits, dim=-1)[0]
        accumulated_probs += probs.sum(dim=0).cpu().numpy()
        total_num_probs += probs.shape[0]
        del sentence_ids, logits, probs
        torch.cuda.empty_cache()

    final_probs = accumulated_probs / total_num_probs
    total_prob = np.sum(final_probs)
    if not np.isclose(total_prob, 1.0, atol=1e-5):
        final_probs = final_probs / total_prob
    if save:
        os.makedirs(f"{base_path}/marginal_probs", exist_ok=True)
        safe_pickle_dump(final_probs, f"{base_path}/marginal_probs/{model_name}.pkl")
    return final_probs


def approximate_bigram_token_probabilities(model, tokenizer, model_name,
                                             max_length=30, num_samples=1000,
                                             plot_interval=50, save=True,
                                             base_path=".", device="cuda"):
    """Approximate bigram probabilities by sampling from the model."""
    vocab_size = model.config.vocab_size
    bigram_counts = np.zeros((vocab_size, vocab_size))
    total_pairs = 0

    for i in tqdm(range(num_samples)):
        bos_id = tokenizer.bos_token_id
        input_ids = torch.tensor([bos_id]).unsqueeze(0).to(device)
        try:
            sentence_ids = model.generate(input_ids, max_new_tokens=max_length,
                                           pad_token_id=tokenizer.eos_token_id,
                                           do_sample=True, top_k=1000)
        except Exception:
            continue
        token_pairs = sentence_ids[0, :-1], sentence_ids[0, 1:]
        for prev_token, next_token in zip(token_pairs[0], token_pairs[1]):
            bigram_counts[prev_token.item(), next_token.item()] += 1
            total_pairs += 1
        del sentence_ids
        torch.cuda.empty_cache()

    bigram_probs = bigram_counts / total_pairs
    if save:
        os.makedirs(f"{base_path}/bigram_probs", exist_ok=True)
        safe_pickle_dump(bigram_probs, f"{base_path}/bigram_probs/{model_name}.pkl")
    return bigram_probs


def save_bigram_probs_on_data(model, tokenized, model_name, data_name,
                                save=True, base_path=".", batch_size=128):
    filepath = f"{base_path}/{data_name}/{model_name}_bigram_probs.pkl"
    with open(f"{base_path}/bigram_probs/{model_name}.pkl", "rb") as f:
        bigram_probs = pickle.load(f)
    token_bigram_probs = []
    for i in tqdm(range(0, len(tokenized["input_ids"]), batch_size)):
        batch_ids = tokenized["input_ids"][i:i+batch_size].numpy()
        seq_len = tokenized["attention_mask"][i:i+batch_size].sum(dim=1).numpy()
        for j in range(len(batch_ids)):
            tokens = batch_ids[j, :seq_len[j]]
            seq_bigram_probs = bigram_probs[tokens[:-1], tokens[1:]]
            seq_bigram_probs = np.nan_to_num(seq_bigram_probs, nan=0)
            token_bigram_probs.append(seq_bigram_probs)
    if save:
        os.makedirs(f"{base_path}/{data_name}", exist_ok=True)
        safe_pickle_dump(token_bigram_probs, filepath)
    return token_bigram_probs


def approximate_token_entropies(model, tokenizer, model_name,
                                  num_samples=1000, max_length=30,
                                  plot_interval=50, save=True,
                                  base_path=".", device="cuda"):
    """Approximate average entropy after seeing each token type by sampling."""
    vocab_size = model.config.vocab_size
    entropy_sums = np.zeros(vocab_size, dtype=np.float64)
    token_counts = np.zeros(vocab_size, dtype=np.int64)
    bos_id = tokenizer.bos_token_id

    model.eval()
    with torch.no_grad():
        for i in tqdm(range(num_samples), desc="Sampling"):
            input_ids = torch.tensor([[bos_id]], device=device)
            try:
                gen_out = model.generate(input_ids, max_new_tokens=max_length,
                                          pad_token_id=tokenizer.eos_token_id,
                                          do_sample=True, top_k=1000,
                                          return_dict_in_generate=True, output_scores=True)
            except Exception:
                continue
            sequences = gen_out.sequences
            scores = gen_out.scores
            if not scores:
                continue
            for idx, step_logits in enumerate(scores):
                logits = step_logits[0].float()
                probs = F.softmax(logits, dim=-1).clamp(min=1e-12)
                entropy = -(probs * torch.log(probs)).sum().item()
                prefix_tok = sequences[0, idx].item()
                entropy_sums[prefix_tok] += entropy
                token_counts[prefix_tok] += 1

    seen_mask = token_counts > 0
    avg_entropies = np.zeros_like(entropy_sums)
    if seen_mask.any():
        avg_entropies[seen_mask] = entropy_sums[seen_mask] / token_counts[seen_mask]
        avg_entropies[~seen_mask] = np.mean(avg_entropies[seen_mask])
    if save:
        os.makedirs(f"{base_path}/token_entropies", exist_ok=True)
        safe_pickle_dump(avg_entropies, f"{base_path}/token_entropies/{model_name}.pkl")
    return avg_entropies


def save_token_entropies_on_data(model, tokenized, model_name, data_name,
                                   save=True, base_path=".", batch_size=128):
    filepath = f"{base_path}/{data_name}/{model_name}_token_entropies.pkl"
    print(f"Saving token entropies to {filepath}")
    with open(f"{base_path}/token_entropies/{model_name}.pkl", "rb") as f:
        token_entropies = pickle.load(f)
    sequence_entropies = []
    for i in tqdm(range(0, len(tokenized["input_ids"]), batch_size)):
        batch_ids = tokenized["input_ids"][i:i+batch_size].numpy()
        seq_len = tokenized["attention_mask"][i:i+batch_size].sum(dim=1).numpy()
        for j in range(len(batch_ids)):
            tokens = batch_ids[j, :seq_len[j]]
            sequence_entropies.append(token_entropies[tokens])
    if save:
        os.makedirs(f"{base_path}/{data_name}", exist_ok=True)
        safe_pickle_dump(sequence_entropies, filepath)
    return sequence_entropies


# ---------------------------------------------------------------------------
# FeatureRecorder class — wraps the above functions with config
# ---------------------------------------------------------------------------

class FeatureRecorder:
    """Object-oriented wrapper for recording feature computations."""

    def __init__(self, config: RecordingConfig):
        self.config = config
        if config.device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(config.device)

    @property
    def _kwargs(self):
        """Common kwargs passed to save_* functions."""
        return dict(
            base_path=self.config.base_path,
            device=self.device,
            batch_size=self.config.batch_size,
        )

    def get_model(self, model_name, untrained=False, step=None):
        return get_hf_model(model_name, device=str(self.device),
                           cache_dir=self.config.hf_cache_dir,
                           untrained=untrained, step=step)

    def load_data(self, data_name, tokenizer, num_samples=None):
        return load_data(data_name, tokenizer, num_samples=num_samples,
                        max_tokens=self.config.max_tokens,
                        max_ctx_length=self.config.max_ctx_length,
                        data_dir=self.config.base_path)

    def _get_model_and_data(self, model_name, data_name, num_samples=None):
        model, tokenizer = self.get_model(model_name)
        _, tokenized = self.load_data(data_name, tokenizer, num_samples=num_samples)
        return model, tokenizer, tokenized

    def save_curvatures(self, model_name, data_name, num_samples=None, save=True):
        model, tokenizer, tokenized = self._get_model_and_data(model_name, data_name, num_samples)
        try:
            return save_curvatures(model, tokenized, model_name, data_name, save=save, **self._kwargs)
        finally:
            del model, tokenizer, tokenized
            torch.cuda.empty_cache()

    def save_magnitudes(self, model_name, data_name, num_samples=None, save=True):
        model, tokenizer, tokenized = self._get_model_and_data(model_name, data_name, num_samples)
        try:
            return save_magnitudes(model, tokenized, model_name, data_name, save=save, **self._kwargs)
        finally:
            del model, tokenizer, tokenized
            torch.cuda.empty_cache()

    def save_means(self, model_name, data_name, num_samples=None, save=True):
        model, tokenizer, tokenized = self._get_model_and_data(model_name, data_name, num_samples)
        try:
            return save_means(model, tokenized, model_name, data_name, save=save, **self._kwargs)
        finally:
            del model, tokenizer, tokenized
            torch.cuda.empty_cache()

    def save_distances(self, model_name, data_name, num_samples=None, save=True):
        model, tokenizer, tokenized = self._get_model_and_data(model_name, data_name, num_samples)
        try:
            return save_distances(model, tokenized, model_name, data_name, save=save, **self._kwargs)
        finally:
            del model, tokenizer, tokenized
            torch.cuda.empty_cache()

    def save_surprisals(self, model_name, data_name, num_samples=None, save=True):
        model, tokenizer, tokenized = self._get_model_and_data(model_name, data_name, num_samples)
        try:
            return save_surprisals(model, tokenized, model_name, data_name, save=save, **self._kwargs)
        finally:
            del model, tokenizer, tokenized
            torch.cuda.empty_cache()

    def save_entropies(self, model_name, data_name, num_samples=None, alpha=None, save=True):
        model, tokenizer, tokenized = self._get_model_and_data(model_name, data_name, num_samples)
        try:
            return save_entropies(model, tokenized, model_name, data_name,
                                  alpha=alpha, save=save, **self._kwargs)
        finally:
            del model, tokenizer, tokenized
            torch.cuda.empty_cache()

    def save_subspace_curvatures(self, model_name, data_name,
                                  subspace_type="traj_space", num_pcs=5,
                                  num_samples=None, save=True):
        model, tokenizer, tokenized = self._get_model_and_data(model_name, data_name, num_samples)
        try:
            return save_subspace_curvatures(model, tokenized, model_name, data_name,
                                             subspace_type=subspace_type, num_pcs=num_pcs,
                                             save=save, **self._kwargs)
        finally:
            del model, tokenizer, tokenized
            torch.cuda.empty_cache()

    def save_continuation_entropy(self, model_name, data_name, target_token,
                                   beam_width=50, depth=3, sample_size=3,
                                   verbose=False, display_sample_size=3,
                                   num_samples=None, save=True):
        model, tokenizer, tokenized = self._get_model_and_data(model_name, data_name, num_samples)
        try:
            return save_continuation_entropy(
                model, tokenizer, tokenized, model_name, data_name, target_token,
                beam_width=beam_width, depth=depth, sample_size=sample_size,
                verbose=verbose, display_sample_size=display_sample_size,
                save=save, base_path=self.config.base_path,
            )
        finally:
            del model, tokenizer, tokenized
            torch.cuda.empty_cache()

    def save_embedding_entropies(self, model_name, data_name, layer_idx=0,
                                  num_samples=None, save=True):
        model, tokenizer, tokenized = self._get_model_and_data(model_name, data_name, num_samples)
        try:
            return save_embedding_entropies(model, tokenized, model_name, data_name,
                                             layer_idx=layer_idx, save=save, **self._kwargs)
        finally:
            del model, tokenizer, tokenized
            torch.cuda.empty_cache()

    def save_layer_activations(self, model_name, data_name, layer_idx=0,
                                num_samples=None, save=True):
        model, tokenizer, tokenized = self._get_model_and_data(model_name, data_name, num_samples)
        try:
            return save_layer_activations(model, tokenized, model_name, data_name,
                                           layer_idx=layer_idx, save=save, **self._kwargs)
        finally:
            del model, tokenizer, tokenized
            torch.cuda.empty_cache()

    def save_pmis(self, model_name, data_name, num_samples=None, save=True):
        model, tokenizer, tokenized = self._get_model_and_data(model_name, data_name, num_samples)
        try:
            return save_pmis(model, tokenized, model_name, data_name, save=save, **self._kwargs)
        finally:
            del model, tokenizer, tokenized
            torch.cuda.empty_cache()

    def save_embeddings_curvature(self, model_name, data_name, num_samples=None, save=True):
        model, tokenizer, tokenized = self._get_model_and_data(model_name, data_name, num_samples)
        try:
            return save_embeddings_curvature(model, tokenized, model_name, data_name,
                                              save=save, **self._kwargs)
        finally:
            del model, tokenizer, tokenized
            torch.cuda.empty_cache()

    def save_marginal_probs_on_data(self, model_name, data_name, num_samples=None, save=True):
        model, tokenizer, tokenized = self._get_model_and_data(model_name, data_name, num_samples)
        try:
            return save_marginal_probs_on_data(model, tokenized, model_name, data_name,
                                                save=save, base_path=self.config.base_path,
                                                batch_size=self.config.batch_size)
        finally:
            del model, tokenizer, tokenized
            torch.cuda.empty_cache()
