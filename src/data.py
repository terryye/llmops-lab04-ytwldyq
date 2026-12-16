"""Dataset loading, preparation, and tokenization helpers."""

import json

from .config import MAX_LENGTH

IGNORE_INDEX = -100


def load_dataset(path):
    """Load a JSON list of labeled issue examples."""
    with open(path, encoding="utf-8") as file:
        raw_examples = json.load(file)

    if not isinstance(raw_examples, list):
        raise ValueError(f"{path} must contain a JSON list of examples")

    return [prepare_example(example) for example in raw_examples]


def prepare_example(example):
    """Validate and normalize one issue example."""
    if not isinstance(example, dict):
        raise TypeError("each example must be a dict with 'text' and 'label'")

    normalized = {}
    for field in ("text", "label"):
        value = example.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"example field {field!r} must be a non-empty string")
        normalized[field] = value.strip()

    normalized["label"] = normalized["label"].lower()
    return normalized


def format_prompt(text):
    """Build the prompt the model completes with a label."""
    return f"Issue: {text}\nLabel:"


def tokenize_dataset(dataset, tokenizer):
    """Tokenize prepared examples with a Hugging Face tokenizer.

    Each example becomes a causal language modeling sample of the prompt followed
    by its label. The loss is computed on the label only: prompt and padding
    positions are masked with IGNORE_INDEX.
    """
    eos_token = getattr(tokenizer, "eos_token", None) or ""
    tokenized = []

    for example in dataset:
        example = prepare_example(example)
        prompt = format_prompt(example["text"])
        full_text = f"{prompt} {example['label']}{eos_token}"

        encoded = tokenizer(
            full_text, truncation=True, max_length=MAX_LENGTH, padding="max_length"
        )
        prompt_ids = tokenizer(
            prompt, truncation=True, max_length=MAX_LENGTH, padding=False
        )["input_ids"]

        input_ids = list(encoded["input_ids"])
        attention_mask = list(encoded["attention_mask"])
        labels = [
            token_id if mask and position >= len(prompt_ids) else IGNORE_INDEX
            for position, (token_id, mask) in enumerate(zip(input_ids, attention_mask))
        ]

        tokenized.append(
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
            }
        )

    return tokenized
