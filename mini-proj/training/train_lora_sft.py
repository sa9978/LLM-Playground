import os
from dataclasses import dataclass
from pathlib import Path

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)


DEFAULT_LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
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


def _format_training_example(tokenizer, question, answer):

    # Split GSM8K answer into reasoning and final answer
    if "####" in answer:
        reasoning, final_answer = answer.split(
            "####",
            1
        )
        reasoning = reasoning.strip()
        final_answer = final_answer.strip()

    else:
        reasoning = answer.strip()
        final_answer = ""

    structured_answer = (
        "<think>\n"
        f"{reasoning}\n"
        "</think>\n\n"
        "<answer>\n"
        f"{final_answer}\n"
        "</answer>"
    )


    user_content = (
        "Solve this math problem:\n\n"
        f"{question}"
    )


    messages = [
        {
            "role": "user",
            "content": user_content,
        }
    ]


    if getattr(tokenizer, "chat_template", None):

        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        prompt_ids = tokenizer.encode(
            prompt_text,
            add_special_tokens=False,
        )

    else:

        prompt = (
            f"User:\n{user_content}\n\n"
            "Assistant:\n"
        )

        prompt_ids = tokenizer.encode(
            prompt,
            add_special_tokens=True,
        )


    answer_ids = tokenizer.encode(
        structured_answer,
        add_special_tokens=False,
    )


    if (
        tokenizer.eos_token_id is not None
        and (
            not answer_ids
            or answer_ids[-1] != tokenizer.eos_token_id
        )
    ):
        answer_ids.append(
            tokenizer.eos_token_id
        )


    full_ids = prompt_ids + answer_ids


    return prompt_ids, full_ids


def _prepare_gsm8k_dataset(
    dataset,
    tokenizer,
    max_seq_length,
):

    train_dataset = dataset["train"]

    def tokenize_example(example):

        prompt_ids, full_ids = _format_training_example(
            tokenizer,
            example["question"],
            example["answer"],
        )

        input_ids = full_ids[:max_seq_length]

        prompt_length = min(
            len(prompt_ids),
            len(input_ids)
        )

        labels = list(input_ids)

        labels[:prompt_length] = [-100] * prompt_length

        return {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "labels": labels,
        }


    dataset = train_dataset.map(
        tokenize_example,
        remove_columns=train_dataset.column_names,
        load_from_cache_file=False,
    )


    dataset = dataset.filter(
        lambda x: any(
            label != -100
            for label in x["labels"]
        ),
        load_from_cache_file=False,
    )

    return dataset


@dataclass
class _CausalLMCollator:

    tokenizer: object

    def __call__(self, features):

        max_length = max(
            len(x["input_ids"])
            for x in features
        )

        pad_id = self.tokenizer.pad_token_id

        input_ids = []
        attention_masks = []
        labels = []

        for x in features:

            padding = max_length - len(
                x["input_ids"]
            )

            input_ids.append(
                x["input_ids"]
                + [pad_id] * padding
            )

            attention_masks.append(
                x["attention_mask"]
                + [0] * padding
            )

            labels.append(
                x["labels"]
                + [-100] * padding
            )


        return {
            "input_ids": torch.tensor(
                input_ids,
                dtype=torch.long
            ),
            "attention_mask": torch.tensor(
                attention_masks,
                dtype=torch.long
            ),
            "labels": torch.tensor(
                labels,
                dtype=torch.long
            ),
        }


def train_lora_sft(
    model_name,
    dataset,
    output_dir,
    num_train_epochs=1,
    learning_rate=2e-4,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    max_seq_length=1024,
    lora_r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    lora_target_modules=None,
    torch_dtype="auto",
    gradient_checkpointing=True,
    logging_steps=10,
    save_strategy="steps",
    save_steps=100,
    save_total_limit=3,
    seed=42,
    resume_from_checkpoint=None,
):

    output_dir = _prepare_output_dir(output_dir)


    tokenizer = AutoTokenizer.from_pretrained(
        model_name
    )

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"


    dtype = _resolve_training_dtype(
        torch_dtype
    )


    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map="auto",
    )

    model.config.use_cache = False


    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=(
            lora_target_modules
            if lora_target_modules
            else DEFAULT_LORA_TARGET_MODULES
        ),
        bias="none",
    )


    model = get_peft_model(
        model,
        lora_config
    )


    if gradient_checkpointing:
        model.enable_input_require_grads()

        model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={
            "use_reentrant": False
        }
        )


    model.print_trainable_parameters()


    train_dataset = _prepare_gsm8k_dataset(
        dataset,
        tokenizer,
        max_seq_length,
    )


    training_args = TrainingArguments(
        output_dir=output_dir,

        num_train_epochs=num_train_epochs,

        learning_rate=learning_rate,

        per_device_train_batch_size=
        per_device_train_batch_size,

        gradient_accumulation_steps=
        gradient_accumulation_steps,

        logging_steps=logging_steps,


        # checkpoint support
        save_strategy=save_strategy,
        save_steps=save_steps,
        save_total_limit=save_total_limit,


        report_to="none",

        remove_unused_columns=False,

        bf16=(dtype == torch.bfloat16),

        fp16=(dtype == torch.float16),

        seed=seed,
    )


    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=_CausalLMCollator(
            tokenizer
        ),
    )


    trainer.train(
        resume_from_checkpoint=resume_from_checkpoint
    )

    checkpoints = sorted(
        Path(output_dir).glob("checkpoint-*"),
        key=lambda path: int(path.name.rsplit("-", 1)[-1]),
    )

    if (
        str(save_strategy).lower().endswith("steps")
        and trainer.state.global_step >= save_steps
        and not checkpoints
    ):
        raise RuntimeError(
            "Training passed the first checkpoint step, but Trainer did not "
            f"write a checkpoint to {output_dir}."
        )


    # Save only LoRA adapter
    model.save_pretrained(
        output_dir,
        safe_serialization=True,
    )

    tokenizer.save_pretrained(
        output_dir
    )


    print(
        f"Saved LoRA adapter to:\n{output_dir}"
    )

    if checkpoints:
        print(
            f"Latest resumable checkpoint:\n{checkpoints[-1]}"
        )

    return trainer
