"""Historical-LightEval-compatible GSM8K validation for LoRA V3.

The requested source is commit ea46419a93fb390e8f694f7c6c64c1e684487c9d.
When that SHA cannot be proven from installation metadata, this module accepts
only a 0.6.0.dev0 build after explicit historical-API compatibility checks.
"""

import csv
import hashlib
import importlib.metadata
import inspect
import json
import os
import re
import tempfile
from contextlib import contextmanager
from dataclasses import fields
from pathlib import Path
from types import ModuleType
from typing import TypeVar

import torch
from datasets import DatasetDict


HISTORICAL_LIGHTEVAL_COMMIT = "ea46419a93fb390e8f694f7c6c64c1e684487c9d"
HISTORICAL_LIGHTEVAL_VERSION = "0.6.0.dev0"
HISTORICAL_LIGHTEVAL_MAX_NEW_TOKENS = 256
HISTORICAL_LIGHTEVAL_MODEL_MAX_LENGTH = 2048
LIGHTEVAL_TASK = "custom|gsm8k|5|1"
VALIDATION_PROTOCOL = "historical_lighteval_gsm8k_5shot_v3"

_CSV_FIELDS = [
    "example_id", "question", "gold_answer", "raw_output",
    "parsed_prediction", "correct", "parse_failed", "global_step",
    "num_fewshot", "fewshot_seed", "requested_historical_commit",
    "installed_lighteval_version", "installed_commit_if_known",
    "exact_snapshot_verified", "task",
]


def _safe_name(value):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("._") or "unnamed"


def _dataset_fingerprint(dataset):
    payload = {
        "questions": list(dataset["question"]),
        "answers": list(dataset["answer"]),
    }
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]


def _atomic_write_csv(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, text=True
    )
    try:
        with os.fdopen(descriptor, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=_CSV_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        if os.path.exists(temporary):
            os.remove(temporary)
        raise


def _atomic_write_json(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, text=True
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, default=str)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        if os.path.exists(temporary):
            os.remove(temporary)
        raise


def _require_pinned_lighteval():
    """Accept the requested SHA or a verified 0.6.0.dev0-compatible build."""
    torch_typing_shim_applied = _install_historical_torch_typing_compatibility()
    xxhash_string_shim_applied = _install_historical_xxhash_compatibility()
    install_command = (
        "pip install \"git+https://github.com/huggingface/lighteval.git@"
        f"{HISTORICAL_LIGHTEVAL_COMMIT}\""
    )
    try:
        distribution = importlib.metadata.distribution("lighteval")
    except importlib.metadata.PackageNotFoundError as exc:
        raise ImportError(
            "V3 requires the pinned historical LightEval package. Install it with:\n"
            f"{install_command}"
        ) from exc

    direct_url_text = distribution.read_text("direct_url.json")
    try:
        direct_url = json.loads(direct_url_text) if direct_url_text else {}
    except json.JSONDecodeError:
        direct_url = {}
    installed_commit = direct_url.get("vcs_info", {}).get("commit_id")
    exact_snapshot_verified = installed_commit == HISTORICAL_LIGHTEVAL_COMMIT
    installed_version = distribution.version
    if not exact_snapshot_verified and installed_version != HISTORICAL_LIGHTEVAL_VERSION:
        raise ImportError(
            "V3 requires either the exact historical LightEval SHA or a "
            f"semantically verified {HISTORICAL_LIGHTEVAL_VERSION} build.\n"
            f"Installed version: {installed_version}\n"
            f"Installed commit: {installed_commit or 'unknown'}\n"
            f"Reinstall with:\n{install_command}"
        )

    compatibility_error = _historical_api_compatibility_error()
    if compatibility_error is not None:
        raise ImportError(
            "The installed LightEval package does not expose the historical "
            f"API required by V3: {compatibility_error}\n"
            f"Reinstall with:\n{install_command}"
        )

    return {
        "requested_historical_commit": HISTORICAL_LIGHTEVAL_COMMIT,
        "historical_declared_version": HISTORICAL_LIGHTEVAL_VERSION,
        "installed_lighteval_version": installed_version,
        "lighteval_version": installed_version,
        "installed_commit_if_known": installed_commit,
        "exact_snapshot_verified": exact_snapshot_verified,
        "historical_api_compatibility_verified": True,
        "torch_private_typing_compatibility_shim": torch_typing_shim_applied,
        "xxhash_string_compatibility_shim": xxhash_string_shim_applied,
        "historical_reproducibility_level": (
            "exact_snapshot" if exact_snapshot_verified
            else "verified_0.6.0.dev0_compatible"
        ),
    }


def _install_historical_torch_typing_compatibility():
    """Restore the typing-only symbol removed after historical Torch releases."""
    import torch.utils.data.distributed as distributed_data

    if hasattr(distributed_data, "T_co"):
        return False
    distributed_data.T_co = TypeVar("T_co", covariant=True)
    return True


def _install_historical_xxhash_compatibility():
    """Allow the historical details logger to hash strings on modern xxhash."""
    import xxhash

    current = xxhash.xxh64
    if getattr(current, "_lora_v3_accepts_strings", False):
        return False

    try:
        current("historical-lighteval-probe")
        return False
    except TypeError:
        pass

    def xxh64_compatible(value=b"", *args, **kwargs):
        if isinstance(value, str):
            value = value.encode("utf-8")
        return current(value, *args, **kwargs)

    xxh64_compatible._lora_v3_accepts_strings = True
    xxhash.xxh64 = xxh64_compatible
    return True


def _historical_api_compatibility_error():
    """Return a useful incompatibility description, or None on success."""
    try:
        from lighteval.logging.info_loggers import DetailsLogger
        from lighteval.metrics.metrics import Metrics
        from lighteval.metrics.normalizations import gsm8k_normalizer
        from lighteval.models.base_model import BaseModel
        from lighteval.pipeline import Pipeline, PipelineParameters
        from lighteval.tasks import default_prompts as prompt
        from lighteval.tasks.lighteval_task import LightevalTaskConfig
        from lighteval.tasks.prompt_manager import FewShotSelection, PromptManager
        from lighteval.tasks.registry import Registry

        if not callable(getattr(prompt, "gsm8k", None)):
            return "lighteval.tasks.default_prompts.gsm8k is missing"
        if not callable(gsm8k_normalizer):
            return "lighteval.metrics.normalizations.gsm8k_normalizer is missing"
        if not hasattr(Metrics, "quasi_exact_match_gsm8k"):
            return "Metrics.quasi_exact_match_gsm8k is missing"
        probe_doc = prompt.gsm8k({
            "question": "What is 1 + 1?",
            "answer": "Add the values.\n#### 2",
        })
        if (
            probe_doc.query != "Question: What is 1 + 1?\nAnswer:"
            or probe_doc.choices != [" Add the values.\n#### 2"]
        ):
            return "gsm8k prompt semantics differ from historical 0.6.0.dev0"
        if gsm8k_normalizer("work\n#### 1,234") != "1234":
            return "gsm8k normalizer semantics differ from historical 0.6.0.dev0"
        if Metrics.quasi_exact_match_gsm8k.value.metric_name != "qem":
            return "historical GSM8K metric is not the qem metric"

        task_fields = {field.name for field in fields(LightevalTaskConfig)}
        required_task_fields = {
            "name", "suite", "prompt_function", "hf_repo", "hf_subset",
            "hf_avail_splits", "evaluation_splits", "few_shots_split",
            "few_shots_select", "metric", "generation_size",
            "stop_sequence", "version",
        }
        if missing := required_task_fields - task_fields:
            return f"LightevalTaskConfig fields are missing: {sorted(missing)}"

        pipeline_fields = {field.name for field in fields(PipelineParameters)}
        required_pipeline_fields = {
            "launcher_type", "env_config", "custom_tasks_directory",
            "override_batch_size", "num_fewshot_seeds", "use_chat_template",
        }
        if missing := required_pipeline_fields - pipeline_fields:
            return f"PipelineParameters fields are missing: {sorted(missing)}"
        pipeline_parameters = inspect.signature(Pipeline).parameters
        if not {"tasks", "pipeline_parameters", "evaluation_tracker", "model"}.issubset(
            pipeline_parameters
        ):
            return "Pipeline constructor does not match the historical API"
        if "random_sampling_from_train" not in FewShotSelection.__members__:
            return "historical random_sampling_from_train selection is missing"
        if not callable(getattr(BaseModel, "from_model", None)):
            return "BaseModel.from_model is missing"
        if not callable(getattr(BaseModel, "_init_max_length", None)):
            return "BaseModel cannot initialize a fixed model context limit"
        from_model_source = inspect.getsource(BaseModel.from_model)
        if (
            "model.config.max_length" not in from_model_source
            or "self._init_max_length" not in from_model_source
        ):
            return "BaseModel.from_model cannot derive the historical 2048 limit"
        if "self.model.generate" not in inspect.getsource(BaseModel._generate):
            return "BaseModel generation does not dispatch through self.model"
        greedy_source = inspect.getsource(BaseModel.greedy_until)
        if "self.max_length" not in greedy_source:
            return "LightEval generation does not enforce BaseModel.max_length"
        prompt_source = inspect.getsource(PromptManager._single_turn_context)
        if (
            "self.model.max_length" not in prompt_source
            or "self.task.generation_size" not in prompt_source
        ):
            return "few-shot truncation does not honor context plus generation size"

        detail_fields = {field.name for field in fields(DetailsLogger.Detail)}
        if missing := {"example", "predictions", "gold", "metrics"} - detail_fields:
            return f"LightEval detail fields are missing: {sorted(missing)}"

        module = _custom_task_module()
        registry = Registry(custom_tasks=module)
        if "custom|gsm8k" not in registry.task_registry:
            return "Registry did not load the in-memory custom|gsm8k task"
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"
    return None


def _custom_task_module():
    """Register the official historical GSM8K semantics on custom splits."""
    from lighteval.metrics.metrics import Metrics
    from lighteval.tasks import default_prompts as prompt
    from lighteval.tasks.lighteval_task import LightevalTaskConfig

    module = ModuleType("lora_v3_historical_lighteval_tasks")
    module.__file__ = f"{Path(__file__).resolve()}::<in-memory-gsm8k-task>"
    module.TASKS_TABLE = [
        LightevalTaskConfig(
            name="gsm8k",
            suite=["custom"],
            prompt_function=prompt.gsm8k,
            hf_repo="lora_v3_in_memory_gsm8k",
            hf_subset="main",
            hf_avail_splits=["train", "validation"],
            evaluation_splits=["validation"],
            few_shots_split="train",
            few_shots_select="random_sampling_from_train",
            metric=[Metrics.quasi_exact_match_gsm8k],
            generation_size=HISTORICAL_LIGHTEVAL_MAX_NEW_TOKENS,
            stop_sequence=["Question:", "Question"],
            version=0,
        )
    ]
    return module


@contextmanager
def _in_memory_lighteval_dataset(dataset_dict):
    """Replace only LightEval's Hub loading with the caller's DatasetDict."""
    from lighteval.tasks.lighteval_task import LightevalTask

    original = LightevalTask.load_datasets

    def load_datasets(tasks, dataset_loading_processes):
        del dataset_loading_processes
        for task in tasks:
            task.dataset = dataset_dict

    LightevalTask.load_datasets = staticmethod(load_datasets)
    try:
        yield
    finally:
        LightevalTask.load_datasets = staticmethod(original)


def _model_device(model):
    try:
        return model.get_input_embeddings().weight.device
    except (AttributeError, StopIteration):
        return next(model.parameters()).device


def _lighteval_model(model, tokenizer, model_name, model_max_length):
    """Use LightEval's historical HF adapter with the loaded LoRA model."""
    from lighteval.models.base_model import BaseModel
    from lighteval.utils.utils import EnvConfig

    # This pinned type guard predates PEFT's PeftModelForCausalLM. Initialize
    # from its supported base model, then attach the loaded LoRA model before
    # LightEval constructs or executes any requests.
    base_model = model.get_base_model() if hasattr(model, "get_base_model") else model
    missing = object()
    original_config_max_length = getattr(base_model.config, "max_length", missing)
    base_model.config.max_length = model_max_length
    try:
        adapted = BaseModel.from_model(
            model=base_model,
            env_config=EnvConfig(),
            tokenizer_name=model_name,
            use_chat_template=True,
            add_special_tokens=True,
        )
    finally:
        if original_config_max_length is missing:
            delattr(base_model.config, "max_length")
        else:
            base_model.config.max_length = original_config_max_length
    adapted.model = model
    adapted._tokenizer = tokenizer
    adapted._device = _model_device(model)
    adapted.model_name = _safe_name(model_name)
    model.eval()
    if adapted.model is not model or adapted.tokenizer is not tokenizer:
        raise RuntimeError("LightEval did not retain the supplied PEFT model/tokenizer.")
    if adapted.device != _model_device(model):
        raise RuntimeError("LightEval model device does not match the PEFT model device.")
    if adapted.max_length != model_max_length:
        raise RuntimeError("LightEval did not retain the required model context limit.")
    if tokenizer.model_max_length != model_max_length:
        raise RuntimeError("Evaluation tokenizer does not have the required context limit.")
    return adapted


def _metric_and_details(pipeline):
    task_key = next(
        key for key in pipeline.evaluation_tracker.metrics_logger.metric_aggregated
        if key.startswith("custom|gsm8k|5")
    )
    aggregate = pipeline.evaluation_tracker.metrics_logger.metric_aggregated[
        task_key
    ]
    if "qem" not in aggregate:
        raise RuntimeError(
            f"Historical LightEval did not return its GSM8K qem metric: {aggregate}"
        )
    details = pipeline.evaluation_tracker.details_logger.details[task_key]
    return float(aggregate["qem"]), details


def run_lora_v3_experiment(
    model,
    tokenizer,
    evaluation_dataset,
    fewshot_dataset,
    model_name,
    adapter_or_run_name,
    evaluation_root,
    num_fewshot=5,
    fewshot_seed=42,
    max_new_tokens=256,
    batch_size=1,
    label="Validation",
    global_step=0,
):
    """Run verified historical-compatible LightEval on the held-out split.

    The requested 0.6.0.dev0 API hardcodes RNG seed 42 and samples five
    training demonstrations independently for each shuffled evaluation
    document. It has no safe interrupted resume for this in-memory task.
    """
    if num_fewshot != 5:
        raise ValueError("The historical V3 protocol requires num_fewshot=5.")
    if fewshot_seed != 42:
        raise ValueError(
            "Pinned LightEval hardcodes its request/few-shot RNG seed to 42; "
            "V3 therefore requires fewshot_seed=42."
        )
    if max_new_tokens != HISTORICAL_LIGHTEVAL_MAX_NEW_TOKENS:
        raise ValueError(
            "Historical LightEval GSM8K uses exactly 256 generated tokens."
        )
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    lighteval_installation = _require_pinned_lighteval()
    from lighteval.logging.evaluation_tracker import EvaluationTracker
    from lighteval.metrics.normalizations import gsm8k_normalizer
    from lighteval.pipeline import ParallelismManager, Pipeline, PipelineParameters
    from lighteval.tasks import default_prompts as prompt
    from lighteval.utils.utils import EnvConfig

    evaluation_fingerprint = _dataset_fingerprint(evaluation_dataset)
    fewshot_fingerprint = _dataset_fingerprint(fewshot_dataset)
    output_dir = (
        Path(evaluation_root)
        / _safe_name(model_name.split("/")[-1])
        / _safe_name(adapter_or_run_name)
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{_safe_name(label.lower())}_step-{global_step}.csv"
    metadata_path = output_dir / "metadata.json"

    tracker = EvaluationTracker(
        output_dir=str(output_dir),
        save_details=True,
        push_to_hub=False,
        push_to_tensorboard=False,
    )
    parameters = PipelineParameters(
        launcher_type=ParallelismManager.NONE,
        env_config=EnvConfig(),
        custom_tasks_directory=_custom_task_module(),
        override_batch_size=batch_size,
        num_fewshot_seeds=1,
        use_chat_template=True,
    )
    dataset_dict = DatasetDict({
        "train": fewshot_dataset,
        "validation": evaluation_dataset,
    })

    was_training = model.training
    grad_enabled = torch.is_grad_enabled()
    original_padding_side = tokenizer.padding_side
    original_truncation_side = tokenizer.truncation_side
    original_model_max_length = tokenizer.model_max_length
    original_use_cache = getattr(model.config, "use_cache", None)
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    tokenizer.model_max_length = HISTORICAL_LIGHTEVAL_MODEL_MAX_LENGTH
    if original_use_cache is not None:
        model.config.use_cache = True

    try:
        lighteval_model = _lighteval_model(
            model,
            tokenizer,
            model_name,
            HISTORICAL_LIGHTEVAL_MODEL_MAX_LENGTH,
        )
        with _in_memory_lighteval_dataset(dataset_dict):
            pipeline = Pipeline(
                tasks=LIGHTEVAL_TASK,
                pipeline_parameters=parameters,
                evaluation_tracker=tracker,
                model=lighteval_model,
            )
        pipeline.evaluate()
        accuracy, details = _metric_and_details(pipeline)
    finally:
        torch.set_grad_enabled(grad_enabled)
        tokenizer.padding_side = original_padding_side
        tokenizer.truncation_side = original_truncation_side
        tokenizer.model_max_length = original_model_max_length
        if original_use_cache is not None:
            model.config.use_cache = original_use_cache
        if was_training:
            model.train()

    query_to_index = {}
    for index in range(len(evaluation_dataset)):
        query = prompt.gsm8k(evaluation_dataset[index]).query
        if query in query_to_index:
            raise RuntimeError("Duplicate formatted GSM8K validation queries found.")
        query_to_index[query] = index
    rows = []
    for detail in details:
        for attribute in ("example", "predictions", "gold", "metrics"):
            if not hasattr(detail, attribute):
                raise RuntimeError(
                    f"Historical LightEval detail is missing {attribute!r}."
                )
        if detail.example not in query_to_index:
            raise RuntimeError("Could not map a LightEval detail to its validation row.")
        if not detail.predictions or not detail.gold or "qem" not in detail.metrics:
            raise RuntimeError("Historical LightEval returned an incomplete GSM8K detail.")
        example_id = query_to_index[detail.example]
        prediction = str(detail.predictions[0])
        parsed_prediction = gsm8k_normalizer(prediction).strip()
        rows.append({
            "example_id": example_id,
            "question": evaluation_dataset[example_id]["question"],
            "gold_answer": detail.gold[0],
            "raw_output": prediction,
            "parsed_prediction": (
                "" if parsed_prediction == "[invalid]" else parsed_prediction
            ),
            "correct": bool(detail.metrics["qem"]),
            "parse_failed": parsed_prediction == "[invalid]",
            "global_step": global_step,
            "num_fewshot": num_fewshot,
            "fewshot_seed": fewshot_seed,
            "requested_historical_commit": HISTORICAL_LIGHTEVAL_COMMIT,
            "installed_lighteval_version": lighteval_installation[
                "installed_lighteval_version"
            ],
            "installed_commit_if_known": (
                lighteval_installation["installed_commit_if_known"] or ""
            ),
            "exact_snapshot_verified": lighteval_installation[
                "exact_snapshot_verified"
            ],
            "task": LIGHTEVAL_TASK,
        })
    rows.sort(key=lambda row: row["example_id"])
    _atomic_write_csv(rows, csv_path)

    correct = sum(bool(row["correct"]) for row in rows)
    parsed = sum(not bool(row["parse_failed"]) for row in rows)
    metadata = {
        "validation_protocol": VALIDATION_PROTOCOL,
        **lighteval_installation,
        "lighteval_task": LIGHTEVAL_TASK,
        "model_name": model_name,
        "adapter_or_run_name": adapter_or_run_name,
        "global_step": global_step,
        "num_fewshot": num_fewshot,
        "fewshot_seed": fewshot_seed,
        "fewshot_behavior": (
            "Historical LightEval seed-42 per-target random sampling from train"
        ),
        "fewshot_dataset_fingerprint": fewshot_fingerprint,
        "evaluation_dataset_fingerprint": evaluation_fingerprint,
        "evaluation_examples": len(evaluation_dataset),
        "generation_size": HISTORICAL_LIGHTEVAL_MAX_NEW_TOKENS,
        "model_max_length": HISTORICAL_LIGHTEVAL_MODEL_MAX_LENGTH,
        "model_max_length_enforcement": (
            "historical_lighteval_base_model_plus_tokenizer"
        ),
        "use_chat_template": True,
        "evaluation_backend": "transformers",
        "published_smollm2_backend": "vllm",
        "backend_matches_published_smollm2": False,
        "csv_path": str(csv_path),
        "native_interrupted_resume": False,
    }
    _atomic_write_json(metadata, metadata_path)
    print(f"{label} LightEval CSV: {csv_path}", flush=True)

    return {
        # The primary accuracy is LightEval's own aggregated qem result.
        "accuracy": accuracy,
        "correct": int(correct),
        "parsed": int(parsed),
        "parse_failure_rate": 1.0 - (parsed / len(rows)) if rows else 0.0,
        "n": len(rows),
        "num_fewshot": num_fewshot,
        "fewshot_seed": fewshot_seed,
        "csv_path": str(csv_path),
        **lighteval_installation,
        "lighteval_task": LIGHTEVAL_TASK,
    }


run_lora_experiment = run_lora_v3_experiment
