# Representational Uncertainty

This project studies how perturbations to transformer residual stream activations affect output entropy and trajectory curvature. The core question: do perturbations along certain subspace directions (e.g., the trajectory subspace defined by PCA on activation differences) cause larger or more predictable changes to output uncertainty than random perturbations?

The pipeline has three stages:

1. **Record features** — extract per-layer curvatures, entropies, surprisals, etc. from transformer hidden states and save them as `.pkl` files.
2. **Run perturbation experiments** — inject perturbation vectors at specific layers/tokens, measure effects on entropy, KL divergence, curvature, and activation norms.
3. **Analyze results** — compute correlations, bootstrap CIs, importance-reweighted comparisons, dose-matched coupling, linear model R², and rank correlations.

---

## Setup

### 1. Install the package

```bash
git clone <repo-url>
cd representational_uncertainty
pip install -e .
```

The `-e` (editable) flag means changes to the source code take effect immediately without reinstalling. If you already have a conda environment with `torch`, `transformer_lens`, `transformers`, etc., this will just register the package — it won't reinstall those dependencies.

### 2. Configure data paths

All data paths are controlled by environment variables so the code has no hardcoded paths. Copy the example and fill in your paths:

```bash
cp .env.example .env
```

Edit `.env`:

```bash
# Directory containing recorded features.
# This is where .pkl files like {model_name}_curvatures.pkl live,
# organized as: {RU_DATA_DIR}/{data_name}/{model_name}_{feature}.pkl
export RU_DATA_DIR=/path/to/data/surprisal_tests

# Directory for perturbation experiment results.
# Experiment .pkl files and experiment_index.json are saved here.
export RU_OUTPUT_DIR=/path/to/perturbation_testing

# HuggingFace model cache (where model weights are downloaded to).
export RU_HF_CACHE=/path/to/hf_cache

# HuggingFace token (required for gated models like Llama).
export HF_TOKEN=hf_...
```

If you don't set these, they default to `./data`, `./data/perturbation_testing`, and the HuggingFace default cache location respectively.

**To activate the paths**, either:
- Add the exports to your `~/.bashrc` (always active), or
- Run `source .env` before running scripts (per-session)

The SLURM scripts (`run_script.sh`, `launch_jupyter.sh`) automatically `source .env`, so if you're submitting jobs via `sbatch`, just having the `.env` file is enough.

### 3. Dataset files

Datasets are loaded from `{RU_DATA_DIR}/datasets/`. The expected files depend on which `data_name` you use:

| `data_name` | Expected file |
|---|---|
| `long_context_deps` | `datasets/long_context_deps.txt` |
| `ud` | `datasets/sentences_ud.pkl` |
| `openweb` | `datasets/openweb_sentences_16.txt` |
| `stories` | `datasets/all_stories.tok` |
| `miniberta` | `datasets/miniberta_sentences_16.pkl` |
| `italian`, `german` | Downloaded from HuggingFace at runtime |

### 4. Verify installation

```bash
pytest tests/ -v
```

---

## Scripts

All scripts live in `scripts/` and are run with `python scripts/<script>.py`. They accept YAML config files and/or command-line overrides.

### `run_perturbation.py` — Main perturbation experiment

Runs the core experiment: for each (layer, perturbation_type) pair, generates perturbation vectors, injects them into the residual stream at a specific token position, and records the effect on output entropy, curvature, KL divergence, and activation norms.

```bash
python scripts/run_perturbation.py --config configs/perturbation_example.yaml
```

**What it does:**
1. Loads a TransformerLens model
2. Loads and tokenizes a dataset
3. For each layer and perturbation type:
   - Generates perturbation vectors (via PCA, random subspace, etc.)
   - Applies each perturbation at the specified token position, scaled by activation norm
   - Runs the forward pass from the perturbation layer onward
   - Records: output entropy, curvature around the perturbed token, KL divergence, pre/post activation norms and distances
4. Saves results as `.pkl` files with deterministic filenames
5. Updates `experiment_index.json` for easy discovery

**CLI overrides** (any config field can be overridden):
```bash
python scripts/run_perturbation.py --config configs/perturbation_example.yaml \
    --model-name gpt2-xl --num-perturbations 200 --skip-existing
```

### `run_recording.py` — Record features from hidden states

Runs a model on a dataset and saves per-layer features (curvatures, entropies, surprisals, etc.) as `.pkl` files. These are prerequisites for the analysis notebooks and for computing baselines in perturbation experiments.

```bash
python scripts/run_recording.py --model-name pythia-2.8b --data-name long_context_deps \
    --features curvatures entropies surprisals distances magnitudes
```

**Options:**
- `--config`: YAML config for `RecordingConfig` (batch size, device, etc.)
- `--features`: Space-separated list of features to record. Available: `curvatures`, `entropies`, `surprisals`, `distances`, `magnitudes`, `means`
- `--num-samples`: Limit number of samples processed

Output files are saved to `{RU_DATA_DIR}/{data_name}/{model_name}_{feature}.pkl`.

### `run_rank_correlation.py` — Rank correlation experiment

Measures how perturbations affect the ordering of logit predictions (Spearman rank correlation with unperturbed baseline). Tests whether perturbations preserve the model's token ranking.

```bash
python scripts/run_rank_correlation.py --config configs/perturbation_example.yaml --top-k 50
```

**What it does:**
1. Computes (or loads cached) baseline logit ranks at `perturb_token + 1`
2. For each perturbation: applies it, computes perturbed logit ranks, measures Spearman rho
3. Optionally restricts correlation to the baseline top-k tokens

---

## Config Reference

Configs are YAML files that map to Python dataclasses. Any field can be set in the YAML or overridden on the command line.

### `ExperimentConfig` (for perturbation and rank correlation experiments)

```yaml
# Model
model_name: "pythia-2.8b"       # Short name (see HF_NAME_DICT in models.py for full list)

# Data
data_name: "long_context_deps"  # Dataset name
num_samples: 5000               # Number of sentences to use (null = all)
seq_length: 55                  # Truncate sequences to this length (null = no truncation)

# Perturbation settings
perturbation_types:             # Which perturbation subspaces to test
  - "traj_space"                #   PCA on activation differences (trajectory subspace)
  - "act_space"                 #   PCA on raw activations
  - "rand_space"                #   Random k-dim orthonormal subspace
  - "rand"                      #   Fully random unit vectors (full d_model space)
  - "prev"                      #   Per-sample: span of two adjacent token differences
  - "prev_traj_space"           #   Per-sample: PCA on all diffs up to perturb_token

perturb_layers: [11, 16]        # Which layers to perturb at
perturb_token: 49               # Token position to perturb
perturb_magnitude: 0.2          # Perturbation scale (delta = vec * ||activation|| * magnitude)
num_perturbations: 100          # Number of perturbation vectors to generate
num_pcs: 5                      # Subspace dimension (for traj_space, act_space, rand_space)

# Normalization variants
normalize_by_diff: false        # If true, scale by ||act[t] - act[t-1]|| instead of ||act[t]||
no_normalization: false         # If true, don't scale by activation norm at all

# Runtime
batch_size: 64                  # Data batch size
perturbation_batch_size: 16     # Number of perturbations processed in parallel
buffer: 5                       # Token window around perturb_token for curvature measurement
device: "cuda"
seed: 42

# Advanced
collect_all_layer_curvatures: true   # Track curvature at every layer after perturbation
save_perturbation_vectors: true      # Save the actual perturbation vectors in the result
traj_n_diffs: null                   # For traj_space: use only N most-recent diffs (null = all)
rank_corr_top_k: null                # For rank correlation: correlate only top-k tokens
```

### `RecordingConfig` (for feature recording)

```yaml
device: "auto"           # "auto", "cuda", or "cpu"
batch_size: 128          # Batch size for forward passes
max_tokens: 30           # Max token length for short-context datasets
max_ctx_length: 1000     # Max context length for long datasets (stories)
```

### Supported Models

The full list of model short names is in `repr_uncertainty/models.py`:

`gpt2-xl`, `pythia-2.8b`, `pythia-6.9b`, `pythia-12b`, `gpt-j-6b`, `gpt-neo-2.7b`, `gpt-neox-20b`, `llama2` (7b), `llama2-13b`, `llama2-70b`, `llama3` (8b), `mistral-7b`, `gemma2` (27b), `gemma3` (4b), `opt-2.7b`, `opt-13b`, `opt-66b`, `falcon-40b`, and chat/instruct variants.

You can also pass any HuggingFace model name directly (e.g., `"EleutherAI/pythia-1.4b"`).

---

## SLURM Usage

Two job scripts are provided (gitignored, create your own from the examples below):

**`run_script.sh`** — submit a perturbation experiment:
```bash
sbatch run_script.sh
```

**`launch_jupyter.sh`** — launch Jupyter Lab on a compute node:
```bash
sbatch launch_jupyter.sh
# Then check jupyter.out for the URL and connect via SSH tunnel
```

Both scripts `source .env` automatically to load your data paths.

---

## Notebooks

All notebooks are in `notebooks/` and use `from repr_uncertainty import ...` — no `sys.path` hacks needed (as long as the package is installed).

### `perturbation_analysis.ipynb`

The main analysis notebook for perturbation experiment results. Includes:
- **Sweep analysis**: correlation between curvature change and entropy change across all layers and perturbation types
- **Reweighted correlation**: importance-reweight perturbations so that the |delta-curvature| or |delta-entropy| distribution matches a common reference (controls for perturbation magnitude confounds)
- **Effective sample fraction**: diagnostic for how much data the reweighting retains

### `linear_model_analysis.ipynb`

Tests whether perturbation direction linearly predicts entropy change. Fits `delta_H / (||a|| * mag) ~ beta^T * (delta / ||delta||)` and measures:
- **Within-sample R²**: does direction predict delta-H for a given token context? (k-fold CV over perturbations)
- **Cross-sample R²**: does the learned beta generalize to new token contexts? (k-fold CV over samples)

High within + low cross = entropy sensitivity is real but idiosyncratic per context. High within + high cross = a universal entropy-sensitive direction exists.

### `rank_correlation.ipynb`

Measures how much perturbations disrupt the model's logit ranking:
- **Spearman rho** between baseline and perturbed logit ranks, across layers
- **Delta-H distribution matching**: reweight rank correlations so all perturbation types have matched entropy effect sizes, isolating the rank-disruption effect

### `correlation_analysis.ipynb`

Analysis of the relationship between trajectory geometry and output uncertainty (without perturbations):
- **Trajectory plots**: mean curvature/distance/magnitude across layers
- **Curvature-entropy prediction**: cross-validated regression of curvature onto entropy, layer by layer
- **Correlation plots**: Pearson r between trajectory measures and entropy across layers

---

## Project Structure

```
representational_uncertainty/
  repr_uncertainty/              # Python package
    __init__.py
    config.py                    # ExperimentConfig, RecordingConfig, AnalysisConfig (YAML support)
    models.py                    # HF_NAME_DICT, get_hooked_model(), get_hf_model()
    data.py                      # load_data(), load_perturbation_data()
    utils.py                     # compute_entropy(), compute_kld(), compute_curvature_from_activations()
    recording/
      subspace.py                # PCA basis computation (traj, act, rand, prev_traj)
      recorder.py                # FeatureRecorder class + all save_* functions
    perturbation/
      hooks.py                   # TransformerLens hook helpers (resid_act_name, forward_from_layer, etc.)
      generators.py              # 6 perturbation types + get_perturbations() dispatcher
      experiment.py              # run_perturbation_experiment(), ExperimentResult
      persistence.py             # Save/load results, experiment_index.json
      rank_correlation.py        # Rank correlation experiment + Spearman rho
    analysis/
      statistical.py             # StatisticalAnalyzer (cross-val regression, correlation)
      perturbation_analysis.py   # Reweighting, bootstrap CIs, permutation tests, dose matching,
                                 #   linear model R², distribution comparison, sweep analysis
    visualization/
      plotting.py                # Visualizer class + plot_reweighted_correlation, plot_eff_n_frac
  scripts/
    run_perturbation.py          # CLI: run perturbation experiments
    run_recording.py             # CLI: record features from hidden states
    run_rank_correlation.py      # CLI: run rank correlation experiments
  notebooks/                     # Analysis notebooks (see above)
  configs/                       # Example YAML configs
  tests/                         # Test suite (43 tests)
  .env.example                   # Template for data path configuration
  setup.py                       # Package installation
  requirements.txt               # Dependencies
```

## Tests

```bash
pytest tests/ -v
```

Tests cover: config loading (YAML, env vars), curvature computation (known geometries), perturbation generators (shapes, norms, subspace rank), hook utilities, result persistence (filenames, save/load round-trip), statistical functions (slope/r, bootstrap CIs), and subspace basis computation (orthonormality, projection idempotency).
