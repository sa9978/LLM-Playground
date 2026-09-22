from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_lora_adapter(
    base_model_name,
    adapter_path,
    torch_dtype="auto",
):
    """Load a base causal LM with an unmerged LoRA adapter for inference."""
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)

    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError(
                "The tokenizer needs either a pad token or an EOS token."
            )
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch_dtype,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(
        base_model,
        adapter_path,
        is_trainable=False,
    )
    model.eval()

    return model, tokenizer
