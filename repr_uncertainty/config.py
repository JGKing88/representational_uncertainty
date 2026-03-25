import os
import yaml
from dataclasses import dataclass, field, asdict
from typing import Optional, List, Tuple, Dict, Any, Literal


def _data_dir():
    return os.environ.get("RU_DATA_DIR", os.path.join(".", "data"))


def _output_dir():
    return os.environ.get("RU_OUTPUT_DIR", os.path.join(".", "data", "perturbation_testing"))


def _hf_cache():
    return os.environ.get("RU_HF_CACHE", None)


# ---------------------------------------------------------------------------
# Perturbation experiment config
# ---------------------------------------------------------------------------

@dataclass
class ExperimentConfig:
    model_name: str = "pythia-2.8b"
    data_name: str = "long_context_deps"
    num_samples: int = 5000
    perturbation_types: List[str] = field(default_factory=lambda: ["traj_space"])
    perturb_layers: List[int] = field(default_factory=lambda: [11, 16])
    perturb_token: int = 49
    perturb_magnitude: float = 0.1
    num_perturbations: int = 100
    num_pcs: int = 5
    batch_size: int = 64
    perturbation_batch_size: int = 16
    buffer: int = 5
    output_dir: str = field(default_factory=_output_dir)
    hf_cache_dir: str = field(default_factory=_hf_cache)
    device: str = "cuda"
    seq_length: Optional[int] = None
    seed: Optional[int] = 42
    save_perturbation_vectors: bool = True
    rank_corr_top_k: Optional[int] = None
    collect_all_layer_curvatures: bool = False
    normalize_by_diff: bool = False
    no_normalization: bool = False
    traj_n_diffs: Optional[int] = None

    @classmethod
    def from_yaml(cls, path: str, **overrides) -> "ExperimentConfig":
        with open(path) as f:
            d = yaml.safe_load(f) or {}
        d.update(overrides)
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def to_yaml(self, path: str):
        with open(path, "w") as f:
            yaml.dump(asdict(self), f, default_flow_style=False)


# ---------------------------------------------------------------------------
# Feature recording config
# ---------------------------------------------------------------------------

@dataclass
class RecordingConfig:
    base_path: str = field(default_factory=_data_dir)
    hf_cache_dir: str = field(default_factory=_hf_cache)
    login_token: Optional[str] = None
    device: Literal["auto", "cpu", "cuda"] = "auto"
    batch_size: int = 128
    max_tokens: int = 30
    max_ctx_length: int = 1000

    @classmethod
    def from_yaml(cls, path: str, **overrides) -> "RecordingConfig":
        with open(path) as f:
            d = yaml.safe_load(f) or {}
        d.update(overrides)
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


# ---------------------------------------------------------------------------
# Correlation / analysis config
# ---------------------------------------------------------------------------

@dataclass
class AnalysisConfig:
    base_path: str = field(default_factory=_data_dir)
    data_path: str = field(default_factory=_data_dir)
    buffer: int = 5

    model_names: List[str] = None
    data_name: str = "ud"
    predictor_measure: str = "curvatures"
    response_measure: str = "entropies"
    control_measures: List[Tuple[str, Tuple[int, int]]] = None
    trajectory_measure: str = None

    curve_control_layer: int = 0
    use_embedding: bool = False
    raw_embedding: bool = False
    first_curvature: bool = False
    remove_pos_embedding: bool = False
    target_token: int = None

    scaleyxaxis: bool = True
    base_label: str = "Position Only"
    title: str = ""
    xlabel: str = "Layer"
    ylabel: str = "Pearson's r"
    show_legend: bool = False
    mark_max_r: bool = False
    plot_CI: bool = False
    plot_diff: bool = False
    color_by_coeff: bool = False
    file_title: str = ""

    num_samples: Optional[int] = None
    alpha: Optional[float] = None
    shuffle: bool = False
    untrained: bool = False
    select_straightest: bool = False
    response_subset: Optional[str] = None
    entropy_reduction_info: Optional[Dict[str, Any]] = None

    def __post_init__(self):
        if self.model_names is None:
            self.model_names = ["gpt2-xl", "pythia-2.8b", "opt-2.7b"]

    @classmethod
    def from_yaml(cls, path: str, **overrides) -> "AnalysisConfig":
        with open(path) as f:
            d = yaml.safe_load(f) or {}
        d.update(overrides)
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
