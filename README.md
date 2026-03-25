# Representational Uncertainty

Studying how perturbations to transformer residual stream activations affect output entropy and trajectory curvature.

## Setup

```bash
pip install -e .
```

## Configuration

Data and output paths are configured via environment variables:

| Variable | Default | Description |
|---|---|---|
| `RU_DATA_DIR` | `./data` | Directory for recorded features (entropies, curvatures, etc.) |
| `RU_OUTPUT_DIR` | `./data/perturbation_testing` | Directory for perturbation experiment results |
| `RU_HF_CACHE` | (HuggingFace default) | HuggingFace model cache directory |

Example:
```bash
export RU_DATA_DIR=/path/to/data/surprisal_tests
export RU_OUTPUT_DIR=/path/to/perturbation_testing
export RU_HF_CACHE=/path/to/hf_cache
```

## Running Experiments

### Perturbation experiment
```bash
python scripts/run_perturbation.py --config configs/perturbation_example.yaml
```

### Feature recording
```bash
python scripts/run_recording.py --config configs/recording_example.yaml
```

### Rank correlation experiment
```bash
python scripts/run_rank_correlation.py --config configs/perturbation_example.yaml
```

## Project Structure

```
repr_uncertainty/        # Python package
  models.py              # Model loading (HuggingFace / TransformerLens)
  data.py                # Dataset loading
  config.py              # Configuration dataclasses with YAML support
  utils.py               # Shared utilities (curvature, entropy, etc.)
  recording/             # Feature recording pipeline
  perturbation/          # Perturbation experiments
  analysis/              # Statistical analysis
  visualization/         # Plotting
scripts/                 # CLI entry points
notebooks/               # Analysis notebooks
configs/                 # Example YAML configs
tests/                   # Test suite
```

## Tests

```bash
pytest tests/ -v
```
