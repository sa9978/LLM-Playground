"""Evaluation for LoRA GSM8K outputs with structured-answer support."""

import os
import re

try:
    from .evaluation import GSM8KEvaluator
except ImportError:  # Supports notebook imports after adding codes/ to sys.path.
    from evaluation import GSM8KEvaluator


class LoRAGSM8KEvaluator(GSM8KEvaluator):
    """Evaluator that prioritizes <answer> tags emitted by LoRA SFT."""

    def __init__(self, *args, adapter_name=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.adapter_name = adapter_name or self.model_name

    @classmethod
    def extract_structured_prediction(cls, text):
        match = re.search(
            r"<answer>\s*\$?\s*([-+]?(?:\d[\d,]*)(?:\.\d+)?)\s*</answer>",
            text,
            flags=re.IGNORECASE | re.DOTALL,
        )
        return cls.normalize_number(match.group(1)) if match else None

    @classmethod
    def extract_strict_prediction(cls, text):
        """Extract in order: answer tag, GSM8K marker, then last number."""
        structured = cls.extract_structured_prediction(text)
        if structured is not None:
            return structured

        marker = super().extract_strict_prediction(text)
        if marker is not None:
            return marker

        numbers = re.findall(
            r"\$?\s*[-+]?(?:\d[\d,]*)(?:\.\d+)?",
            text,
        )
        return cls.normalize_number(numbers[-1]) if numbers else None

    @classmethod
    def extract_flexible_prediction(cls, text):
        return cls.extract_strict_prediction(text)

    def get_results_dir(self):
        model = (
            self.model_name
            .replace("/", "_")
            .replace(" ", "_")
        )
        path = os.path.join(
            self.project_root,
            model,
            "results",
        )
        os.makedirs(path, exist_ok=True)
        return path
