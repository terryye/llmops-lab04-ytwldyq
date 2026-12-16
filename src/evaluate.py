"""Evaluation helpers for base and fine-tuned models."""

import logging

from . import config
from .data import format_prompt, load_dataset

logger = logging.getLogger(__name__)

MAX_NEW_TOKENS = 5


def load_finetuned_model(model_name, adapter_path):
    """Load a base model with a saved PEFT adapter."""
    from peft import PeftModel

    from .model import load_base_model, load_tokenizer

    tokenizer = load_tokenizer(adapter_path)
    model = PeftModel.from_pretrained(load_base_model(model_name), adapter_path)
    model.eval()
    return model, tokenizer


def load_base_for_evaluation(model_name):
    """Load the untuned base model for comparison."""
    from .model import load_base_model, load_tokenizer

    model = load_base_model(model_name)
    model.eval()
    return model, load_tokenizer(model_name)


def predict(model, tokenizer, text):
    """Generate a label prediction for one issue."""
    inputs = tokenizer(format_prompt(text), return_tensors="pt")
    outputs = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        pad_token_id=getattr(tokenizer, "eos_token_id", None),
    )

    # Decode only the generated continuation, not the echoed prompt.
    prompt_length = len(inputs["input_ids"][0])
    generated = tokenizer.decode(
        outputs[0][prompt_length:], skip_special_tokens=True
    )

    words = generated.strip().split()
    return words[0].strip(".,:;").lower() if words else ""


def evaluate_model(model, tokenizer, test_data):
    """Calculate total examples, correct predictions, and accuracy.

    A failed prediction is logged and counted as incorrect, so one bad example
    does not abort the whole evaluation run.
    """
    total = len(test_data)
    correct = 0
    failed = 0
    predictions = []

    for example in test_data:
        try:
            prediction = predict(model, tokenizer, example["text"])
        except Exception:
            logger.exception("prediction failed for %r", example["text"])
            failed += 1
            prediction = None

        is_correct = prediction == example["label"].lower()
        correct += int(is_correct)
        predictions.append(
            {
                "text": example["text"],
                "label": example["label"],
                "prediction": prediction,
                "correct": is_correct,
            }
        )

    return {
        "total_examples": total,
        "correct_predictions": correct,
        "failed_predictions": failed,
        "accuracy": correct / total if total else 0.0,
        "predictions": predictions,
    }


def _print_report(name, result):
    print(f"{name}")
    print(
        f"Accuracy: {result['accuracy']:.0%} "
        f"({result['correct_predictions']}/{result['total_examples']})"
    )
    for item in result["predictions"]:
        mark = "ok " if item["correct"] else "bad"
        print(f"  [{mark}] {item['label']:<15} -> {item['prediction']!r}")
    print()


if __name__ == "__main__":
    test_data = load_dataset(config.TEST_PATH)

    base_model, base_tokenizer = load_base_for_evaluation(config.MODEL_NAME)
    _print_report("Base Model", evaluate_model(base_model, base_tokenizer, test_data))

    model, tokenizer = load_finetuned_model(config.MODEL_NAME, config.OUTPUT_DIR)
    _print_report("Fine-Tuned Model", evaluate_model(model, tokenizer, test_data))
