"""Base model and LoRA preparation helpers."""


def load_tokenizer(model_name):
    """Load a tokenizer from Hugging Face."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    # GPT-2 style tokenizers ship without a padding token.
    if getattr(tokenizer, "pad_token", "") is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_base_model(model_name):
    """Load the base causal language model."""
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(model_name)


def create_lora_config():
    """Create the PEFT LoRA configuration."""
    from peft import LoraConfig, TaskType

    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        # GPT-2 implements attention projections as Conv1D modules.
        target_modules=["c_attn"],
        fan_in_fan_out=True,
    )


def prepare_model_for_training(model):
    """Prepare a base model for parameter-efficient training.

    Real PyTorch models are wrapped with a LoRA adapter so only the adapter weights
    are trainable. The returned model is marked with ``is_prepared = True``.
    """
    import torch

    if isinstance(model, torch.nn.Module):
        from peft import get_peft_model

        model = get_peft_model(model, create_lora_config())

    model.is_prepared = True
    return model
