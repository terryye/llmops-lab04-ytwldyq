"""Training pipeline for the LoRA adapter."""

from pathlib import Path

from . import config
from .data import load_dataset, tokenize_dataset
from .model import load_base_model, load_tokenizer, prepare_model_for_training


def create_trainer(model, tokenizer, train_dataset, training_config):
    """Create a Hugging Face Trainer for the prepared dataset."""
    from transformers import Trainer, TrainingArguments

    args = TrainingArguments(
        output_dir=training_config["output_dir"],
        num_train_epochs=training_config["num_epochs"],
        learning_rate=training_config["learning_rate"],
        per_device_train_batch_size=training_config.get(
            "batch_size", config.BATCH_SIZE
        ),
        logging_steps=1,
        save_strategy="no",
        report_to=[],
        use_cpu=True,
    )

    return Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        tokenizer=tokenizer,
    )


def train_model():
    """Load data, prepare a LoRA model, train it, and save the adapter."""
    training_config = config.get_training_config()

    tokenizer = load_tokenizer(training_config["model_name"])
    train_examples = load_dataset(training_config["train_path"])
    train_dataset = tokenize_dataset(train_examples, tokenizer)

    model = prepare_model_for_training(
        load_base_model(training_config["model_name"])
    )
    model.print_trainable_parameters()

    trainer = create_trainer(model, tokenizer, train_dataset, training_config)
    trainer.train()

    output_dir = save_model(model, training_config["output_dir"], tokenizer)
    print(f"Saved LoRA adapter to {output_dir}")
    return output_dir


def save_model(model, output_dir, tokenizer=None):
    """Save the trained adapter and tokenizer artifacts."""
    output_dir = str(output_dir)
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    model.save_pretrained(output_dir)
    if tokenizer is not None:
        tokenizer.save_pretrained(output_dir)

    return output_dir


if __name__ == "__main__":
    train_model()
