"""LoRA SFT v2 for GSM8K with aligned prompts and validation selection."""

import hashlib
import inspect
import json
import os
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from types import SimpleNamespace

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)
from transformers.trainer_utils import EvalLoopOutput, get_last_checkpoint

try:
    from codes.generation import GSM8KGenerator
except ImportError:  # Supports notebooks that add codes/ directly to sys.path.
    from generation import GSM8KGenerator


DEFAULT_LORA_TARGET_MODULES_V2 = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
]


def _prepare_output_dir(output_dir):
    """Mount Google Drive when needed, then create the output directory."""
    resolved_output_dir = Path(output_dir).expanduser().resolve()
    drive_root = Path("/content/drive")

    if resolved_output_dir == drive_root or drive_root in resolved_output_dir.parents:
        if not os.path.ismount(drive_root):
            try:
                from google.colab import drive
            except ImportError as exc:
                raise RuntimeError(
                    "The output directory is on /content/drive, but Google "
                    "Colab's Drive mounting API is unavailable."
                ) from exc

            drive.mount(str(drive_root))

            if not (drive_root / "MyDrive").is_dir():
                raise RuntimeError(
                    "Google Drive mounting did not create /content/drive/MyDrive."
                )

    os.makedirs(resolved_output_dir, exist_ok=True)
    return str(resolved_output_dir)


def _resolve_training_dtype(torch_dtype):
    if torch_dtype != "auto":
        return torch_dtype
    if not torch.cuda.is_available():
        return torch.float32
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def _format_training_example_v2(tokenizer, question, answer):
    """Build the exact inference prompt followed by the original GSM8K answer."""
    messages = GSM8KGenerator._cot_messages(question)
    answer_text = answer.strip()

    if "####" not in answer_text:
        raise ValueError(
            "Each GSM8K answer must contain an explicit "
            "'#### final_answer' marker."
        )

    if getattr(tokenizer, "chat_template", None):
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    else:
        user_content = messages[0]["content"]
        prompt_text = f"User:\n{user_content}\n\nAssistant:\n"
        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=True)

    answer_ids = tokenizer.encode(answer_text, add_special_tokens=False)
    if (
        tokenizer.eos_token_id is not None
        and (not answer_ids or answer_ids[-1] != tokenizer.eos_token_id)
    ):
        answer_ids.append(tokenizer.eos_token_id)

    return prompt_ids, prompt_ids + answer_ids


def _tokenize_gsm8k_split(raw_dataset, tokenizer, max_seq_length):
    def tokenize_example(example):
        prompt_ids, full_ids = _format_training_example_v2(
            tokenizer,
            example["question"],
            example["answer"],
        )
        input_ids = full_ids[:max_seq_length]
        prompt_length = min(len(prompt_ids), len(input_ids))
        labels = list(input_ids)
        labels[:prompt_length] = [-100] * prompt_length

        return {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "labels": labels,
            "was_truncated": len(full_ids) > max_seq_length,
        }

    tokenized = raw_dataset.map(
        tokenize_example,
        remove_columns=raw_dataset.column_names,
        load_from_cache_file=False,
    )

    truncated_count = sum(tokenized["was_truncated"])
    if truncated_count:
        raise ValueError(
            f"{truncated_count} examples exceed max_seq_length="
            f"{max_seq_length}. Increase max_seq_length so reasoning and "
            "final answers are not silently truncated."
        )

    tokenized = tokenized.remove_columns("was_truncated")
    tokenized = tokenized.filter(
        lambda example: any(label != -100 for label in example["labels"]),
        load_from_cache_file=False,
    )

    if len(tokenized) == 0:
        raise ValueError("No trainable examples remain after tokenization.")

    return tokenized


def _split_training_data(dataset, validation_size, seed):
    raw_dataset = dataset["train"] if hasattr(dataset, "keys") else dataset

    if isinstance(validation_size, int):
        if validation_size <= 0 or validation_size >= len(raw_dataset):
            raise ValueError(
                "validation_size must be positive and smaller than the "
                "GSM8K training split."
            )
    elif not 0.0 < validation_size < 1.0:
        raise ValueError("A float validation_size must be between 0 and 1.")

    split = raw_dataset.train_test_split(
        test_size=validation_size,
        seed=seed,
        shuffle=True,
    )
    return split["train"], split["test"]


def _sample_dataset(dataset, sample_count, seed):
    if sample_count is None:
        return dataset
    if sample_count <= 0:
        raise ValueError("Accuracy sample counts must be positive or None.")
    sample_count = min(sample_count, len(dataset))
    return dataset.shuffle(seed=seed).select(range(sample_count))


@dataclass
class _CausalLMCollator:
    tokenizer: object

    def __call__(self, features):
        max_length = max(len(feature["input_ids"]) for feature in features)
        pad_id = self.tokenizer.pad_token_id
        input_ids = []
        attention_masks = []
        labels = []

        for feature in features:
            padding = max_length - len(feature["input_ids"])
            input_ids.append(feature["input_ids"] + [pad_id] * padding)
            attention_masks.append(
                feature["attention_mask"] + [0] * padding
            )
            labels.append(feature["labels"] + [-100] * padding)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(
                attention_masks,
                dtype=torch.long,
            ),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def _normalize_number(value):
    if value is None:
        return None
    value = value.replace(",", "").replace("$", "").strip()
    try:
        decimal_value = Decimal(value)
    except InvalidOperation:
        return None
    if decimal_value == decimal_value.to_integral():
        return str(decimal_value.to_integral())
    return format(decimal_value.normalize(), "f")


def _extract_strict_answer(text):
    match = re.search(
        r"####\s*([-+]?(?:\d[\d,]*)(?:\.\d+)?)",
        text,
    )
    return None if match is None else _normalize_number(match.group(1))


def _model_input_device(model):
    try:
        return model.get_input_embeddings().weight.device
    except (AttributeError, StopIteration):
        return next(model.parameters()).device


def _generation_accuracy(
    model,
    tokenizer,
    raw_dataset,
    max_new_tokens,
    batch_size,
    label,
    progress_dir=None,
    global_step=0,
):
    """Measure exact match, resuming saved per-example generations."""
    total = len(raw_dataset)
    dataset_fingerprint = hashlib.sha256(
        json.dumps(
            {
                "questions": list(raw_dataset["question"]),
                "answers": list(raw_dataset["answer"]),
            },
            ensure_ascii=False,
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:16]

    progress_path = None
    completed_records = {}
    if progress_dir is not None:
        progress_dir = Path(progress_dir)
        progress_dir.mkdir(parents=True, exist_ok=True)
        safe_label = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")
        progress_path = progress_dir / (
            f"{safe_label}_step-{global_step}_n-{total}_"
            f"tokens-{max_new_tokens}_{dataset_fingerprint}.jsonl"
        )
        print(f"{label} progress file: {progress_path}", flush=True)
        if progress_path.is_file():
            with progress_path.open("r", encoding="utf-8") as progress_file:
                for line in progress_file:
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    index = record.get("index")
                    if isinstance(index, int) and 0 <= index < total:
                        completed_records[index] = record

    if completed_records:
        print(
            f"{label} generation: resuming with "
            f"{len(completed_records)}/{total} already completed",
            flush=True,
        )

    was_training = model.training
    original_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    model.eval()

    try:
        pending_indices = [
            index for index in range(total) if index not in completed_records
        ]
        for offset in range(0, len(pending_indices), batch_size):
            indices = pending_indices[offset:offset + batch_size]
            batch = raw_dataset[indices]
            questions = batch["question"]
            gold_answers = batch["answer"]
            prompts = [
                tokenizer.apply_chat_template(
                    GSM8KGenerator._cot_messages(question),
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for question in questions
            ]
            inputs = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
            )
            device = _model_input_device(model)
            if hasattr(inputs, "to"):
                inputs = inputs.to(device)
            else:
                inputs = {
                    key: value.to(device)
                    for key, value in inputs.items()
                }

            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    do_sample=False,
                    max_new_tokens=max_new_tokens,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    use_cache=True,
                )

            prompt_length = inputs["input_ids"].shape[1]
            new_records = []
            for index, output, gold_text in zip(
                indices,
                outputs,
                gold_answers,
            ):
                prediction_text = tokenizer.decode(
                    output[prompt_length:],
                    skip_special_tokens=True,
                )
                prediction = _extract_strict_answer(prediction_text)
                gold = _extract_strict_answer(gold_text)
                record = {
                    "index": index,
                    "prediction": prediction,
                    "gold": gold,
                    "parsed": prediction is not None,
                    "correct": (
                        prediction is not None and prediction == gold
                    ),
                }
                completed_records[index] = record
                new_records.append(record)

            if progress_path is not None:
                with progress_path.open("a", encoding="utf-8") as progress_file:
                    for record in new_records:
                        progress_file.write(json.dumps(record) + "\n")
                    progress_file.flush()

            completed = len(completed_records)
            print(
                f"{label} generation: {completed}/{total}",
                flush=True,
            )
    finally:
        tokenizer.padding_side = original_padding_side
        if was_training:
            model.train()

    correct = sum(
        bool(record["correct"]) for record in completed_records.values()
    )
    parsed = sum(
        bool(record["parsed"]) for record in completed_records.values()
    )
    return {
        "accuracy": correct / total if total else 0.0,
        "correct": int(correct),
        "parsed": int(parsed),
        "parse_failure_rate": 1.0 - (parsed / total) if total else 0.0,
        "n": total,
    }


class _GSM8KV2Trainer(Trainer):
    """Trainer that adds free-generation GSM8K metrics to validation."""

    def __init__(
        self,
        *args,
        accuracy_tokenizer,
        train_accuracy_dataset,
        validation_accuracy_dataset,
        accuracy_max_new_tokens,
        accuracy_batch_size,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.accuracy_tokenizer = accuracy_tokenizer
        self.train_accuracy_dataset = train_accuracy_dataset
        self.validation_accuracy_dataset = validation_accuracy_dataset
        self.accuracy_max_new_tokens = accuracy_max_new_tokens
        self.accuracy_batch_size = accuracy_batch_size

    def evaluation_loop(self, *args, **kwargs):
        metric_key_prefix = kwargs.get("metric_key_prefix", "eval")
        output = super().evaluation_loop(*args, **kwargs)

        if metric_key_prefix != "eval":
            return output

        validation = _generation_accuracy(
            self.model,
            self.accuracy_tokenizer,
            self.validation_accuracy_dataset,
            self.accuracy_max_new_tokens,
            self.accuracy_batch_size,
            "Validation",
            progress_dir=Path(self.args.output_dir) / "generation_progress",
            global_step=self.state.global_step,
        )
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


def _training_arguments(output_dir, dtype, kwargs):
    """Use the evaluation-strategy name supported by the installed version."""
    parameters = inspect.signature(TrainingArguments.__init__).parameters
    strategy_name = (
        "eval_strategy"
        if "eval_strategy" in parameters
        else "evaluation_strategy"
    )
    kwargs[strategy_name] = "epoch"
    return TrainingArguments(output_dir=output_dir, **kwargs)


def train_lora_sft_v2(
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
):
    """Train LoRA v2 and select the best epoch by validation exact match.

    ``resume_from_checkpoint=True`` resumes the newest Trainer checkpoint,
    validates an already-saved adapter when no checkpoint remains, or starts
    fresh when the output directory contains neither.
    """
    output_dir = _prepare_output_dir(output_dir)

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
        dataset,
        validation_size,
        seed,
    )
    raw_train_accuracy = _sample_dataset(
        raw_train,
        train_accuracy_samples,
        seed,
    )
    raw_validation_accuracy = _sample_dataset(
        raw_validation,
        validation_accuracy_samples,
        seed,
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
        raw_train,
        tokenizer,
        max_seq_length,
    )
    validation_dataset = _tokenize_gsm8k_split(
        raw_validation,
        tokenizer,
        max_seq_length,
    )
    train_loss_dataset = _tokenize_gsm8k_split(
        raw_train_accuracy,
        tokenizer,
        max_seq_length,
    )

    dtype = _resolve_training_dtype(torch_dtype)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
    )
    model.config.use_cache = False

    if adapter_only_resume:
        model = PeftModel.from_pretrained(
            model,
            output_dir,
            is_trainable=False,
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
                else DEFAULT_LORA_TARGET_MODULES_V2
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
            # Transformers requires save/eval strategies to match when this is
            # enabled. Step checkpoints are for recovery; the one-epoch V2
            # run still saves its final adapter in output_dir below.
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

    trainer = _GSM8KV2Trainer(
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
    )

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

    # Trainer reloads the best epoch according to eval_gsm8k_accuracy. Reuse
    # its recorded metrics instead of running the full validation generation
    # a second time after training.
    validation_history = [
        record
        for record in trainer.state.log_history
        if "eval_gsm8k_accuracy" in record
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
        "lora_target_modules": list(
            lora_target_modules
            if lora_target_modules is not None
            else DEFAULT_LORA_TARGET_MODULES_V2
        ),
    }

    # The currently loaded model is the selected best adapter, not simply the
    # adapter from the last epoch.
    model.save_pretrained(output_dir, safe_serialization=True)
    tokenizer.save_pretrained(output_dir)

    metrics_path = Path(output_dir) / "training_metrics_v2.json"
    with metrics_path.open("w", encoding="utf-8") as metrics_file:
        json.dump(metrics, metrics_file, indent=2, default=str)

    trainer.lora_metrics = metrics
    print(f"Saved selected LoRA v2 adapter to:\n{output_dir}")
    print(f"Saved training metrics to:\n{metrics_path}")
    print(f"Best checkpoint: {trainer.state.best_model_checkpoint}")
    print(
        "Best validation accuracy: "
        f"{metrics['best_validation_accuracy']}"
    )

    return trainer


# Optional familiar name when importing this v2 module directly.
train_lora_sft = train_lora_sft_v2
