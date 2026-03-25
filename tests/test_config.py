"""Tests for configuration loading."""
import os
import tempfile
import yaml
import pytest

from repr_uncertainty.config import ExperimentConfig, RecordingConfig, AnalysisConfig


def test_experiment_config_defaults():
    cfg = ExperimentConfig()
    assert cfg.model_name == "pythia-2.8b"
    assert cfg.perturb_magnitude == 0.1
    assert isinstance(cfg.perturbation_types, list)


def test_experiment_config_from_yaml():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump({"model_name": "gpt2-xl", "num_perturbations": 50}, f)
        f.flush()
        cfg = ExperimentConfig.from_yaml(f.name)
    os.unlink(f.name)
    assert cfg.model_name == "gpt2-xl"
    assert cfg.num_perturbations == 50
    # Other fields should be defaults
    assert cfg.perturb_magnitude == 0.1


def test_experiment_config_yaml_with_overrides():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump({"model_name": "gpt2-xl"}, f)
        f.flush()
        cfg = ExperimentConfig.from_yaml(f.name, model_name="pythia-6.9b")
    os.unlink(f.name)
    assert cfg.model_name == "pythia-6.9b"


def test_experiment_config_to_yaml():
    cfg = ExperimentConfig(model_name="test-model")
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        cfg.to_yaml(f.name)
        loaded = ExperimentConfig.from_yaml(f.name)
    os.unlink(f.name)
    assert loaded.model_name == "test-model"


def test_recording_config_defaults():
    cfg = RecordingConfig()
    assert cfg.batch_size == 128
    assert cfg.max_tokens == 30


def test_analysis_config_defaults():
    cfg = AnalysisConfig()
    assert "gpt2-xl" in cfg.model_names
    assert cfg.predictor_measure == "curvatures"


def test_env_var_data_dir(monkeypatch):
    monkeypatch.setenv("RU_DATA_DIR", "/tmp/test_data")
    cfg = ExperimentConfig()
    # output_dir uses RU_OUTPUT_DIR, but let's verify the env var mechanism works
    from repr_uncertainty.config import _data_dir
    assert _data_dir() == "/tmp/test_data"


def test_env_var_output_dir(monkeypatch):
    monkeypatch.setenv("RU_OUTPUT_DIR", "/tmp/test_output")
    from repr_uncertainty.config import _output_dir
    assert _output_dir() == "/tmp/test_output"
