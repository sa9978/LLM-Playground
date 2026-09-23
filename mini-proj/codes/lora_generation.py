"""LoRA-aware generation for the existing GSM8K experiment pipeline."""

from pathlib import Path

from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from .generation import GSM8KGenerator
except ImportError:  # Supports notebook imports after adding codes/ to sys.path.
    from generation import GSM8KGenerator


def load_lora_adapter(
    base_model_name,
    adapter_path,
    torch_dtype="auto",
    device_map="auto",
    **model_kwargs,
):
    """Load a base causal LM and attach an unmerged PEFT LoRA adapter."""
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
        device_map=device_map,
        **model_kwargs,
    )
    model = PeftModel.from_pretrained(
        base_model,
        adapter_path,
        is_trainable=False,
    )
    model.eval()

    # Metadata used by run_lora_experiment when names are not passed again.
    model.lora_base_model_name = base_model_name
    model.lora_adapter_path = str(adapter_path)
    model.lora_adapter_name = Path(str(adapter_path).rstrip("/")).name

    return model, tokenizer


class LoRAGSM8KGenerator(GSM8KGenerator):
    """GSM8K generator whose prompts match the LoRA SFT output schema."""

    _OUTPUT_FORMAT = (
        "Return the response in exactly this structure:\n"
        "<think>\n"
        "reasoning steps\n"
        "</think>\n\n"
        "<answer>\n"
        "final numerical answer\n"
        "</answer>"
    )

    @classmethod
    def _direct_messages(cls, question):
        return [{
            "role": "user",
            "content": (
                "Solve the following math problem. Keep the reasoning concise. "
                f"{cls._OUTPUT_FORMAT}\n\nQuestion: {question}"
            ),
        }]

    @classmethod
    def _cot_messages(cls, question):
        return [{
            "role": "user",
            "content": (
                "Solve the following math problem step by step. "
                f"{cls._OUTPUT_FORMAT}\n\nQuestion: {question}"
            ),
        }]

    @classmethod
    def _least_to_most_solution_messages(cls, question, subproblems):
        return [{
            "role": "user",
            "content": (
                "Solve the subproblems in order, then solve the original math "
                f"problem. {cls._OUTPUT_FORMAT}\n\n"
                f"Original question: {question}\n\n"
                f"Subproblems:\n{subproblems}"
            ),
        }]

    def generate(self, question, method, **kwargs):
        methods = {
            "lora_direct_greedy": self.direct_greedy,
            "lora_cot_greedy": self.cot_greedy,
            "lora_sampling": self.cot_sampling,
            "lora_self_consistency": self.cot_sampling,
            "lora_least_to_most": self.least_to_most,
        }

        try:
            generation_method = methods[method]
        except KeyError as exc:
            raise ValueError(
                f"Unknown LoRA method: {method}. Choose from: "
                + ", ".join(methods)
                + "."
            ) from exc

        return generation_method(question, **kwargs)
