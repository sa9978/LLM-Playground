"""LoRA v2 generation using the exact standard GSM8K prompts."""

try:
    from .generation import GSM8KGenerator
except ImportError:  # Supports notebook imports after adding codes/ to sys.path.
    from generation import GSM8KGenerator


class LoRAGSM8KGeneratorV2(GSM8KGenerator):
    """Generate with LoRA v2 while preserving base-model prompt parity."""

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
                f"Unknown LoRA v2 method: {method}. Choose from: "
                + ", ".join(methods)
                + "."
            ) from exc

        return generation_method(question, **kwargs)


# Allows a one-line class-name change in existing notebooks if preferred.
LoRAGSM8KGenerator = LoRAGSM8KGeneratorV2
