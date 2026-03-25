import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
from transformer_lens import HookedTransformer

HF_NAME_DICT = {
    "gpt2-xl": "gpt2-xl",
    "pythia-12b": "EleutherAI/pythia-12b",
    "pythia-6.9b": "EleutherAI/pythia-6.9b",
    "pythia-2.8b": "EleutherAI/pythia-2.8b",
    "gpt-neox-20b": "EleutherAI/gpt-neox-20b",
    "gpt-j-6b": "EleutherAI/gpt-j-6b",
    "gpt-neo-2.7b": "EleutherAI/gpt-neo-2.7B",
    "llama2": "meta-llama/Llama-2-7b-hf",
    "mistral-7b": "mistralai/Mistral-7B-v0.3",
    "llama3": "meta-llama/Meta-Llama-3-8B",
    "gemma3": "google/gemma-3-4b-pt",
    "gemma2": "google/gemma-2-27b",
    "llama3-instruct": "meta-llama/Llama-3.2-3B-Instruct",
    "llama2-70b": "meta-llama/Llama-2-70b-hf",
    "llama2-13b": "meta-llama/Llama-2-13b-hf",
    "llama2-13b-chat": "meta-llama/Llama-2-13b-chat-hf",
    "llama2-7b-chat": "meta-llama/Llama-2-7b-chat-hf",
    "falcon-40b": "tiiuae/falcon-40b",
    "opt-2.7b": "facebook/opt-2.7b",
    "opt-13b": "facebook/opt-13b",
    "opt-66b": "facebook/opt-66b",
}


def resolve_hf_name(model_name: str) -> str:
    return HF_NAME_DICT.get(model_name, model_name)


def get_hooked_model(model_name: str, device: str = "cuda", cache_dir: str = None):
    """Load a HookedTransformer model for perturbation experiments."""
    cache_dir = cache_dir or os.environ.get("RU_HF_CACHE")
    hf_name = resolve_hf_name(model_name)
    tokenizer = AutoTokenizer.from_pretrained(hf_name, cache_dir=cache_dir)
    model = HookedTransformer.from_pretrained(
        hf_name, tokenizer=tokenizer, cache_dir=cache_dir,
    )
    return model, tokenizer


def get_hf_model(model_name: str, device: str = "cuda", cache_dir: str = None,
                 untrained: bool = False, step: int = None):
    """Load a raw HuggingFace model for feature recording."""
    cache_dir = cache_dir or os.environ.get("RU_HF_CACHE")
    hf_name = resolve_hf_name(model_name)
    tokenizer = AutoTokenizer.from_pretrained(hf_name, cache_dir=cache_dir)

    if untrained:
        model = AutoModelForCausalLM.from_config(
            AutoConfig.from_pretrained(hf_name, cache_dir=cache_dir)
        ).to(device)
    elif torch.cuda.device_count() > 1:
        model = AutoModelForCausalLM.from_pretrained(
            hf_name, device_map="auto", torch_dtype=torch.bfloat16,
            trust_remote_code=True, cache_dir=cache_dir,
            revision=f"step{step}" if step is not None else None,
        )
    else:
        kwargs = {"cache_dir": cache_dir, "torch_dtype": torch.bfloat16}
        if step is not None:
            kwargs["revision"] = f"step{step}"
        model = AutoModelForCausalLM.from_pretrained(hf_name, **kwargs).to(device)

    model.eval()
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id
    return model, tokenizer


def get_input_device(model):
    """Get the correct input device, handling device_map='auto'."""
    if hasattr(model, "hf_device_map"):
        first_device = next(iter(model.hf_device_map.values()))
        if isinstance(first_device, int):
            return f"cuda:{first_device}"
        return first_device
    if hasattr(model, "cfg"):
        return model.cfg.device
    return next(model.parameters()).device
