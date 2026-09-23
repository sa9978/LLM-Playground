"""LoRA v2 evaluation with the exact base-model extraction policy."""

import os

try:
    from .evaluation import GSM8KEvaluator
except ImportError:  # Supports notebook imports after adding codes/ to sys.path.
    from evaluation import GSM8KEvaluator


class LoRAGSM8KEvaluatorV2(GSM8KEvaluator):
    """Use base strict, flexible, and model extraction for a fair comparison."""

    def __init__(self, *args, adapter_name=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.adapter_name = adapter_name or self.model_name

    def get_results_dir(self):
        model = self.model_name.replace("/", "_").replace(" ", "_")
        path = os.path.join(self.project_root, model, "results")
        os.makedirs(path, exist_ok=True)
        return path


LoRAGSM8KEvaluator = LoRAGSM8KEvaluatorV2
