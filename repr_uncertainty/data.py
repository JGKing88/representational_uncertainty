"""Dataset loading utilities.

All dataset paths are resolved relative to RU_DATA_DIR (env variable, default ./data).
For datasets stored as files within this project, place them under data/datasets/.
"""
import os
import pickle
import torch
from typing import Optional, Tuple, List


def _data_dir():
    return os.environ.get("RU_DATA_DIR", os.path.join(".", "data"))


def load_data(data_name: str, tokenizer, num_samples: Optional[int] = None,
              max_tokens: int = 30, max_ctx_length: int = 1000,
              data_dir: Optional[str] = None):
    """Load a dataset by name and tokenize it.

    Args:
        data_name: One of 'ud', 'long_context_deps', 'openweb', 'stories',
                   'italian', 'german', 'miniberta', or a gen-* variant.
        tokenizer: HuggingFace tokenizer.
        num_samples: Optionally truncate to this many samples.
        max_tokens: Max token length for some datasets.
        max_ctx_length: Max context length for long datasets (stories).
        data_dir: Base data directory. Defaults to RU_DATA_DIR.

    Returns:
        (sentences, tokenized_sentences) where tokenized_sentences is a dict
        with 'input_ids' and 'attention_mask' tensors, or a bare tensor for
        legacy datasets.
    """
    data_dir = data_dir or _data_dir()
    datasets_dir = os.path.join(data_dir, "datasets")

    if data_name == "ud":
        filepath = os.path.join(datasets_dir, "sentences_ud.pkl")
        with open(filepath, "rb") as f:
            sentences = pickle.load(f)
        tokenized_sentences = tokenizer.batch_encode_plus(
            sentences, padding=True, return_tensors="pt"
        )

    elif data_name == "long_context_deps":
        filepath = os.path.join(datasets_dir, "long_context_deps.txt")
        with open(filepath, "r") as f:
            sentences = f.read().strip().split("\n")
        tokenized_sentences = tokenizer.batch_encode_plus(
            sentences, padding=True, return_tensors="pt"
        )

    elif data_name == "openweb":
        filepath = os.path.join(datasets_dir, "openweb_sentences_16.txt")
        with open(filepath, "r") as f:
            sentences = [line.strip() for line in f.readlines()]
        tokenized_sentences = tokenizer.batch_encode_plus(
            sentences, padding=True, return_tensors="pt"
        )

    elif data_name == "stories":
        filepath = os.path.join(datasets_dir, "all_stories.tok")
        sentences = []
        with open(filepath, "r", encoding="utf-8") as f:
            next(f)  # skip header
            current_item = None
            current_words = []
            for line in f:
                word, zone, item = line.rstrip("\n").split()
                if item != current_item:
                    if current_words:
                        sentences.append(" ".join(current_words))
                    current_words = [word]
                    current_item = item
                else:
                    current_words.append(word)
            if current_words:
                sentences.append(" ".join(current_words))
        tokenized_sentences = tokenizer.batch_encode_plus(
            sentences, padding=True, return_tensors="pt"
        )
        tokenized_sentences["input_ids"] = tokenized_sentences["input_ids"][:, :max_ctx_length]
        tokenized_sentences["attention_mask"] = tokenized_sentences["attention_mask"][:, :max_ctx_length]

    elif data_name == "italian":
        from datasets import load_dataset as hf_load_dataset
        ds = hf_load_dataset("DanielSc4/alpaca-cleaned-italian", "it")
        sentences = ds["train"][:2000]["output"]
        tokenized_sentences = tokenizer.batch_encode_plus(
            sentences, padding=True, return_tensors="pt"
        )
        tokenized_sentences["input_ids"] = tokenized_sentences["input_ids"][:, :max_tokens]
        tokenized_sentences["attention_mask"] = tokenized_sentences["attention_mask"][:, :max_tokens]

    elif data_name == "german":
        from datasets import load_dataset as hf_load_dataset
        from transformers import AutoTokenizer as AT
        dataset = hf_load_dataset(
            "philschmid/llama2-german-corpus-tokenized-llama-chunk-4096",
            split="train", streaming=True,
        )
        llama_tokenizer = AT.from_pretrained("meta-llama/Llama-2-7b-hf")
        sentences = []
        for i, example in enumerate(iter(dataset)):
            if i >= 1000:
                break
            sentences.append(llama_tokenizer.decode(example["input_ids"][1:20]))
        tokenized_sentences = tokenizer.batch_encode_plus(
            sentences, padding=True, return_tensors="pt"
        )
        tokenized_sentences["input_ids"] = tokenized_sentences["input_ids"][:, :max_tokens]
        tokenized_sentences["attention_mask"] = tokenized_sentences["attention_mask"][:, :max_tokens]

    elif data_name == "miniberta":
        filepath = os.path.join(datasets_dir, "miniberta_sentences_16.pkl")
        with open(filepath, "rb") as f:
            sentences = pickle.load(f)
        tokenized_sentences = tokenizer.batch_encode_plus(
            sentences, padding=True, return_tensors="pt"
        )

    elif "gen" in data_name:
        filepath = os.path.join(datasets_dir, f"{data_name}_data.pkl")
        with open(filepath, "rb") as f:
            tokenized_sentences = pickle.load(f)
        sentences = [
            tokenizer.decode(tokenized_sentences["input_ids"][i])
            for i in range(len(tokenized_sentences["input_ids"]))
        ]

    else:
        raise ValueError(f"Unknown data_name: {data_name}")

    if num_samples is not None:
        sentences = sentences[:num_samples]
        if isinstance(tokenized_sentences, dict):
            tokenized_sentences["input_ids"] = tokenized_sentences["input_ids"][:num_samples]
            tokenized_sentences["attention_mask"] = tokenized_sentences["attention_mask"][:num_samples]
        else:
            tokenized_sentences = tokenized_sentences[:num_samples]

    return sentences, tokenized_sentences


def load_perturbation_data(data_name: str, tokenizer, num_samples: int = 5000,
                           data_dir: Optional[str] = None):
    """Load and tokenize data for perturbation experiments.

    Simplified version that returns just the token ids tensor.
    """
    sentences, tokenized = load_data(
        data_name, tokenizer, num_samples=num_samples, data_dir=data_dir,
    )
    if isinstance(tokenized, dict):
        token_ids = tokenized["input_ids"]
    else:
        token_ids = tokenized
    return sentences, token_ids
