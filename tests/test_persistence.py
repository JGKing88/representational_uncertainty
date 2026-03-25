"""Tests for result persistence (filenames, save/load)."""
import os
import tempfile
import pickle
import pytest

from repr_uncertainty.perturbation.persistence import get_result_filename, load_experiment_result


def test_filename_deterministic():
    f1 = get_result_filename("pythia-2.8b", "ud", "traj_space", 11, 49, 0.1, 5)
    f2 = get_result_filename("pythia-2.8b", "ud", "traj_space", 11, 49, 0.1, 5)
    assert f1 == f2


def test_filename_strips_org():
    f = get_result_filename("EleutherAI/pythia-2.8b", "ud", "traj_space", 11, 49, 0.1, 5)
    assert "EleutherAI" not in f
    assert "pythia-2.8b" in f


def test_filename_diffnorm_suffix():
    f = get_result_filename("pythia-2.8b", "ud", "traj_space", 11, 49, 0.1, 5,
                           normalize_by_diff=True)
    assert f.endswith("_diffnorm.pkl")


def test_filename_nonorm_suffix():
    f = get_result_filename("pythia-2.8b", "ud", "traj_space", 11, 49, 0.1, 5,
                           no_normalization=True)
    assert f.endswith("_nonorm.pkl")


def test_filename_conflict_assertion():
    with pytest.raises(AssertionError):
        get_result_filename("m", "d", "t", 0, 0, 0.1, 0,
                           normalize_by_diff=True, no_normalization=True)


def test_filename_contains_params():
    f = get_result_filename("pythia-2.8b", "long_context_deps", "act_space", 15, 49, 0.2, 3)
    assert "pythia-2.8b" in f
    assert "long_context_deps" in f
    assert "act_space" in f
    assert "layer15" in f
    assert "token49" in f
    assert "mag0.2" in f
    assert "pcs3" in f


def test_load_nonexistent_raises():
    with pytest.raises(FileNotFoundError):
        load_experiment_result("/nonexistent", "m", "d", "t", 0, 0, 0.1, 0)
