"""LoRA SFT v3: V2 training with LightEval-aligned 5-shot selection."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from transformers.trainer_utils import EvalLoopOutput, get_last_checkpoint

try:
    from codes.lora_experiment_v3 import (
        HISTORICAL_LIGHTEVAL_MAX_NEW_TOKENS,
        HISTORICAL_LIGHTEVAL_MODEL_MAX_LENGTH,
        HISTORICAL_LIGHTEVAL_VERSION,
        LIGHTEVAL_TASK,
        VALIDATION_PROTOCOL,
        _require_pinned_lighteval,
        run_lora_v3_experiment,
    )
except ImportError:  # Supports notebooks that add codes/ directly to sys.path.
    from lora_experiment_v3 import (
        HISTORICAL_LIGHTEVAL_MAX_NEW_TOKENS,
        HISTORICAL_LIGHTEVAL_MODEL_MAX_LENGTH,
        HISTORICAL_LIGHTEVAL_VERSION,
        LIGHTEVAL_TASK,
        VALIDATION_PROTOCOL,
        _require_pinned_lighteval,
        run_lora_v3_experiment,
    )

try:
    from .train_lora_sft_v2 import (
        DEFAULT_LORA_TARGET_MODULES_V2,
        _CausalLMCollator,
        _GSM8KV2Trainer,
        _generation_accuracy,
        _prepare_output_dir,
        _resolve_training_dtype,
        _sample_dataset,
        _split_training_data,
        _tokenize_gsm8k_split,
        _training_arguments,
    )
except ImportError:  # Supports importing this module outside its package.
    from train_lora_sft_v2 import (
        DEFAULT_LORA_TARGET_MODULES_V2,
        _CausalLMCollator,
        _GSM8KV2Trainer,
        _generation_accuracy,
        _prepare_output_dir,
        _resolve_training_dtype,
        _sample_dataset,
        _split_training_data,
        _tokenize_gsm8k_split,
        _training_arguments,
    )


DEFAULT_LORA_TARGET_MODULES_V3 = DEFAULT_LORA_TARGET_MODULES_V2


def _default_evaluation_root(output_dir):
    """Place V3 CSVs under the project's isolated GSM8K evaluation tree."""
    output_path = Path(output_dir)
    if (
        output_path.parent.name == "adapters"
        and output_path.parent.parent.name == "models"
    ):
        project_root = output_path.parent.parent.parent
    else:
        project_root = output_path.parent
    gsm8k_root = (
        project_root if project_root.name == "GSM8K"
        else project_root / "GSM8K"
    )
    return gsm8k_root / "evaluations" / "lighteval_5shot"


class _V3ProtocolResumeGuard(TrainerCallback):
    """Prevent legacy eval_gsm8k_accuracy values from remaining best."""

    def on_train_begin(self, args, state, control, **kwargs):
        del kwargs
        matching = [
            record for record in state.log_history
            if record.get("eval_gsm8k_protocol") == VALIDATION_PROTOCOL
            and "eval_gsm8k_accuracy" in record
        ]
        candidates = []
        for record in matching:
            step = record.get("step")
            if step is None:
                continue
            checkpoint = Path(args.output_dir) / f"checkpoint-{step}"
            if checkpoint.is_dir():
                candidates.append((record, checkpoint))
        if candidates:
            best_record, best_checkpoint = max(
                candidates, key=lambda item: item[0]["eval_gsm8k_accuracy"]
            )
            state.best_metric = best_record["eval_gsm8k_accuracy"]
            state.best_model_checkpoint = str(best_checkpoint)
        else:
            state.best_metric = None
            state.best_model_checkpoint = None
        return control


class _GSM8KV3Trainer(_GSM8KV2Trainer):
    """V2 Trainer with only checkpoint-selection validation replaced."""

    def __init__(
        self,
        *args,
        fewshot_dataset,
        num_fewshot,
        fewshot_seed,
        evaluation_root,
        model_name,
        adapter_or_run_name,
        validation_max_new_tokens,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.fewshot_dataset = fewshot_dataset
        self.num_fewshot = num_fewshot
        self.fewshot_seed = fewshot_seed
        self.evaluation_root = evaluation_root
        self.evaluation_model_name = model_name
        self.adapter_or_run_name = adapter_or_run_name
        self.validation_max_new_tokens = validation_max_new_tokens

    def evaluation_loop(self, *args, **kwargs):
        metric_key_prefix = kwargs.get("metric_key_prefix", "eval")
        # Call Trainer's implementation directly so V2's generation block is
        # replaced, while the ordinary token-level eval loss stays identical.
        output = super(_GSM8KV2Trainer, self).evaluation_loop(*args, **kwargs)

        if metric_key_prefix != "eval":
            return output

        validation = run_lora_v3_experiment(
            model=self.model,
            tokenizer=self.accuracy_tokenizer,
            evaluation_dataset=self.validation_accuracy_dataset,
            fewshot_dataset=self.fewshot_dataset,
            model_name=self.evaluation_model_name,
            adapter_or_run_name=self.adapter_or_run_name,
            evaluation_root=self.evaluation_root,
            num_fewshot=self.num_fewshot,
            fewshot_seed=self.fewshot_seed,
            max_new_tokens=self.validation_max_new_tokens,
            batch_size=self.accuracy_batch_size,
            label="Validation",
            global_step=self.state.global_step,
        )
        self.lighteval_installation = {
            key: validation[key] for key in (
                "requested_historical_commit",
                "historical_declared_version",
                "installed_lighteval_version",
                "lighteval_version",
                "installed_commit_if_known",
                "exact_snapshot_verified",
                "historical_api_compatibility_verified",
                "historical_reproducibility_level",
                "torch_private_typing_compatibility_shim",
                "xxhash_string_compatibility_shim",
            )
        }

        # Keep V2's training-sample diagnostic unchanged and zero-shot.
        train = _generation_accuracy(
            self.model,
            self.accuracy_tokenizer,
            self.train_accuracy_dataset,
            self.accuracy_max_new_tokens,
            self.accuracy_batch_size,
            "Training sample",
            progress_dir=Path(self.args.output_dir) / "generation_progress",
            global_step=self.state.global_step,
        )

        metrics = dict(output.metrics)
        metrics.update({
            "eval_gsm8k_accuracy": validation["accuracy"],
            "eval_gsm8k_correct": validation["correct"],
            "eval_gsm8k_n": validation["n"],
            "eval_gsm8k_parse_failure_rate": validation[
                "parse_failure_rate"
            ],
            "eval_gsm8k_protocol": VALIDATION_PROTOCOL,
            "train_gsm8k_accuracy": train["accuracy"],
            "train_gsm8k_correct": train["correct"],
            "train_gsm8k_n": train["n"],
            "train_gsm8k_parse_failure_rate": train[
                "parse_failure_rate"
            ],
        })

        return EvalLoopOutput(
            predictions=output.predictions,
            label_ids=output.label_ids,
            metrics=metrics,
            num_samples=output.num_samples,
        )


def train_lora_sft_v3(
    model_name,
    dataset,
    output_dir,
    num_train_epochs=1,
    learning_rate=1e-4,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=16,
    max_seq_length=1024,
    lora_r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    lora_target_modules=None,
    validation_size=500,
    train_accuracy_samples=100,
    validation_accuracy_samples=None,
    accuracy_max_new_tokens=1024,
    accuracy_batch_size=1,
    torch_dtype="auto",
    gradient_checkpointing=True,
    logging_steps=10,
    save_steps=None,
    save_total_limit=3,
    disable_tqdm=False,
    seed=42,
    resume_from_checkpoint=None,
    num_fewshot=5,
    fewshot_seed=42,
    evaluation_root=None,
):
    """Train as in V2; select checkpoints by held-out 5-shot GSM8K EM."""
    output_dir = _prepare_output_dir(output_dir)
    lighteval_installation = _require_pinned_lighteval()

    adapter_only_resume = False
    if resume_from_checkpoint is True:
        latest_checkpoint = get_last_checkpoint(output_dir)
        adapter_files_exist = all(
            os.path.isfile(os.path.join(output_dir, filename))
            for filename in (
                "adapter_config.json",
                "adapter_model.safetensors",
            )
        )
        if latest_checkpoint is not None:
            resume_from_checkpoint = latest_checkpoint
            print(
                f"Automatically resuming from:\n{resume_from_checkpoint}",
                flush=True,
            )
        elif adapter_files_exist:
            resume_from_checkpoint = None
            adapter_only_resume = True
            print(
                "No Trainer checkpoint remains, but a saved adapter was "
                "found; skipping optimization and validating that adapter.",
                flush=True,
            )
        else:
            resume_from_checkpoint = None
            print(
                "No checkpoint or saved adapter was found; starting fresh.",
                flush=True,
            )
    elif resume_from_checkpoint is False:
        resume_from_checkpoint = None
    elif resume_from_checkpoint is not None:
        resume_from_checkpoint = str(
            Path(resume_from_checkpoint).expanduser().resolve()
        )
        if not os.path.isdir(resume_from_checkpoint):
            raise FileNotFoundError(
                "The requested checkpoint directory does not exist:\n"
                f"{resume_from_checkpoint}"
            )

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer requires a pad token or EOS token.")
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    raw_train, raw_validation = _split_training_data(
        dataset, validation_size, seed
    )
    raw_train_accuracy = _sample_dataset(
        raw_train, train_accuracy_samples, seed
    )
    raw_validation_accuracy = _sample_dataset(
        raw_validation, validation_accuracy_samples, seed
    )

    print(
        f"GSM8K split: train={len(raw_train)}, "
        f"validation={len(raw_validation)}",
        flush=True,
    )
    print(
        "Generation accuracy subsets: "
        f"train={len(raw_train_accuracy)}, "
        f"validation={len(raw_validation_accuracy)}",
        flush=True,
    )

    train_dataset = _tokenize_gsm8k_split(
        raw_train, tokenizer, max_seq_length
    )
    validation_dataset = _tokenize_gsm8k_split(
        raw_validation, tokenizer, max_seq_length
    )
    train_loss_dataset = _tokenize_gsm8k_split(
        raw_train_accuracy, tokenizer, max_seq_length
    )

    dtype = _resolve_training_dtype(torch_dtype)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=dtype
    )
    model.config.use_cache = False

    if adapter_only_resume:
        model = PeftModel.from_pretrained(
            model, output_dir, is_trainable=False
        )
    else:
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=(
                lora_target_modules
                if lora_target_modules is not None
                else DEFAULT_LORA_TARGET_MODULES_V3
            ),
            bias="none",
        )
        model = get_peft_model(model, lora_config)

    if gradient_checkpointing and not adapter_only_resume:
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )

    model.print_trainable_parameters()

    save_by_steps = save_steps is not None
    if save_by_steps and save_steps <= 0:
        raise ValueError("save_steps must be positive or None.")

    training_args = _training_arguments(
        output_dir,
        dtype,
        {
            "num_train_epochs": num_train_epochs,
            "learning_rate": learning_rate,
            "per_device_train_batch_size": per_device_train_batch_size,
            "per_device_eval_batch_size": per_device_train_batch_size,
            "gradient_accumulation_steps": gradient_accumulation_steps,
            "logging_strategy": "steps",
            "logging_steps": logging_steps,
            "logging_first_step": True,
            "disable_tqdm": disable_tqdm,
            "save_strategy": "steps" if save_by_steps else "epoch",
            **({"save_steps": save_steps} if save_by_steps else {}),
            "save_total_limit": save_total_limit,
            "load_best_model_at_end": not save_by_steps,
            "metric_for_best_model": "eval_gsm8k_accuracy",
            "greater_is_better": True,
            "report_to": "none",
            "remove_unused_columns": False,
            "bf16": dtype == torch.bfloat16,
            "fp16": dtype == torch.float16,
            "seed": seed,
            "data_seed": seed,
        },
    )

    if num_fewshot != 5:
        raise ValueError("V3 benchmark validation requires num_fewshot=5.")
    # The V2-compatible accuracy_max_new_tokens argument still controls only
    # the legacy zero-shot training-sample diagnostic. Historical LightEval
    # owns validation generation and uses its task's fixed 256-token limit.
    validation_max_new_tokens = HISTORICAL_LIGHTEVAL_MAX_NEW_TOKENS
    evaluator_identity = {
        "exact_snapshot": "exact requested LightEval snapshot",
        "verified_0.6.0.dev0_compatible": (
            "historical LightEval 0.6.0.dev0-compatible evaluation"
        ),
    }[lighteval_installation["historical_reproducibility_level"]]
    print(
        f"V3 validation: {evaluator_identity}, 5-shot, 2048-token context, "
        "256 generated tokens, Transformers/PEFT backend. "
        f"Training-sample diagnostic tokens: {accuracy_max_new_tokens}.",
        flush=True,
    )

    evaluation_root = str(
        Path(evaluation_root).expanduser().resolve()
        if evaluation_root is not None
        else _default_evaluation_root(output_dir)
    )

    trainer = _GSM8KV3Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=_CausalLMCollator(tokenizer),
        accuracy_tokenizer=tokenizer,
        train_accuracy_dataset=raw_train_accuracy,
        validation_accuracy_dataset=raw_validation_accuracy,
        accuracy_max_new_tokens=accuracy_max_new_tokens,
        accuracy_batch_size=accuracy_batch_size,
        fewshot_dataset=raw_train,
        num_fewshot=num_fewshot,
        fewshot_seed=fewshot_seed,
        evaluation_root=evaluation_root,
        model_name=model_name,
        adapter_or_run_name=Path(output_dir).name,
        validation_max_new_tokens=validation_max_new_tokens,
    )
    trainer.add_callback(_V3ProtocolResumeGuard())

    if adapter_only_resume:
        train_result = SimpleNamespace(metrics={
            "train_runtime": 0.0,
            "train_samples_per_second": 0.0,
            "train_steps_per_second": 0.0,
            "train_loss": 0.0,
            "epoch": float(num_train_epochs),
            "resumed_adapter_for_validation": True,
        })
    else:
        train_result = trainer.train(
            resume_from_checkpoint=resume_from_checkpoint
        )

    validation_history = [
        record for record in trainer.state.log_history
        if "eval_gsm8k_accuracy" in record
        and record.get("eval_gsm8k_protocol") == VALIDATION_PROTOCOL
    ]
    if not validation_history:
        print(
            "No completed validation record was found in the checkpoint; "
            "running validation now.",
            flush=True,
        )
        validation_metrics = trainer.evaluate()
    else:
        validation_metrics = max(
            validation_history,
            key=lambda record: record["eval_gsm8k_accuracy"],
        )
    train_loss_metrics = trainer.evaluate(
        eval_dataset=train_loss_dataset,
        metric_key_prefix="train_eval",
    )
    metrics = {
        **train_result.metrics,
        **validation_metrics,
        **train_loss_metrics,
        "train_examples": len(raw_train),
        "validation_examples": len(raw_validation),
        "best_model_checkpoint": trainer.state.best_model_checkpoint,
        "best_validation_accuracy": validation_metrics[
            "eval_gsm8k_accuracy"
        ],
        "validation_protocol": VALIDATION_PROTOCOL,
        "historical_declared_version": HISTORICAL_LIGHTEVAL_VERSION,
        "lighteval_task": LIGHTEVAL_TASK,
        **getattr(
            trainer, "lighteval_installation", lighteval_installation
        ),
        "num_fewshot": num_fewshot,
        "fewshot_seed": fewshot_seed,
        "validation_max_new_tokens": validation_max_new_tokens,
        "model_max_length": HISTORICAL_LIGHTEVAL_MODEL_MAX_LENGTH,
        "model_max_length_enforcement": (
            "historical_lighteval_base_model_plus_tokenizer"
        ),
        "evaluation_backend": "transformers",
        "published_smollm2_backend": "vllm",
        "backend_matches_published_smollm2": False,
        "lora_target_modules": list(
            lora_target_modules
            if lora_target_modules is not None
            else DEFAULT_LORA_TARGET_MODULES_V3
        ),
    }

    model.save_pretrained(output_dir, safe_serialization=True)
    tokenizer.save_pretrained(output_dir)

    metrics_path = Path(output_dir) / "training_metrics_v3.json"
    with metrics_path.open("w", encoding="utf-8") as metrics_file:
        json.dump(metrics, metrics_file, indent=2, default=str)

    trainer.lora_metrics = metrics
    print(f"Saved selected LoRA v3 adapter to:\n{output_dir}")
    print(f"Saved training metrics to:\n{metrics_path}")
    print(f"Best checkpoint: {trainer.state.best_model_checkpoint}")
    print(
        "Best validation accuracy: "
        f"{metrics['best_validation_accuracy']}"
    )
    print(f"Validation protocol: {VALIDATION_PROTOCOL}")

    return trainer


train_lora_sft = train_lora_sft_v3
