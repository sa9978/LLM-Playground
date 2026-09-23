"""V2 wrapper around the existing resumable LoRA experiment runner."""

try:
    from .lora_evaluation_v2 import LoRAGSM8KEvaluatorV2
    from .lora_experiment import run_lora_experiment as _run_lora_experiment
except ImportError:  # Supports notebook imports after adding codes/ to sys.path.
    from lora_evaluation_v2 import LoRAGSM8KEvaluatorV2
    from lora_experiment import run_lora_experiment as _run_lora_experiment


def run_lora_v2_experiment(*args, **kwargs):
    """Run V2 with the same extraction rules as the non-LoRA baseline."""
    kwargs["evaluator_class"] = LoRAGSM8KEvaluatorV2
    return _run_lora_experiment(*args, **kwargs)


run_lora_experiment = run_lora_v2_experiment
