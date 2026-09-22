import os
from dataclasses import dataclass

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


def _resolve_training_dtype(torch_dtype):
    if torch_dtype != "auto":
        return torch_dtype

    if not torch.cuda.is_available():
        return torch.float32

    if torch.cuda.is_bf16_supported():
        return torch.bfloat16

    return torch.float16


def _format_training_example(tokenizer, question, answer):
    user_content = f"Solve this math problem:\n\n{question}"
    user_messages = [
        {"role": "user", "content": user_content}
    ]

    if getattr(tokenizer, "chat_template", None):
        prompt_text = tokenizer.apply_chat_template(
            user_messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        prompt_ids = tokenizer.encode(
            prompt_text,
            add_special_tokens=False,
        )
    else:
        prompt = f"User:\n{user_content}\n\nAssistant:\n"
        prompt_ids = tokenizer.encode(
            prompt,
            add_special_tokens=True,
        )

    answer_ids = tokenizer.encode(
        answer,
        add_special_tokens=False,
    )

    if (tokenizer.eos_token_id is not None
            and (not answer_ids
                 or answer_ids[-1] != tokenizer.eos_token_id)):
        answer_ids.append(tokenizer.eos_token_id)

    full_ids = list(prompt_ids) + answer_ids

    if not all(isinstance(token_id, int) for token_id in full_ids):
        raise TypeError(
            "Tokenizer preprocessing must produce integer token IDs."
        )

    return list(prompt_ids), list(full_ids)


def _prepare_gsm8k_dataset(dataset, tokenizer, max_seq_length):
    train_dataset = dataset["train"] if hasattr(dataset, "keys") else dataset

    required_columns = {"question", "answer"}
    missing_columns = required_columns.difference(train_dataset.column_names)

    if missing_columns:
        raise ValueError(
            "GSM8K training data is missing required columns: "
            f"{sorted(missing_columns)}"
        )

    def tokenize_example(example):
        prompt_ids, full_ids = _format_training_example(
            tokenizer=tokenizer,
            question=example["question"],
            answer=example["answer"],
        )

        input_ids = full_ids[:max_seq_length]
        prompt_length = min(len(prompt_ids), len(input_ids))
        labels = list(input_ids)
        labels[:prompt_length] = [-100] * prompt_length

        return {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "labels": labels,
        }

    tokenized_dataset = train_dataset.map(
        tokenize_example,
        remove_columns=train_dataset.column_names,
        load_from_cache_file=False,
        desc="Tokenizing GSM8K for LoRA SFT",
    )

    tokenized_dataset = tokenized_dataset.filter(
        lambda example: any(label != -100 for label in example["labels"]),
        load_from_cache_file=False,
        desc="Removing examples whose answer was fully truncated",
    )

    if len(tokenized_dataset) == 0:
        raise ValueError(
            "No trainable examples remain after tokenization. Increase "
            "max_seq_length or inspect the tokenizer's chat template."
        )

    return tokenized_dataset


@dataclass
class _CausalLMCollator:
    tokenizer: object

    def __call__(self, features):
        max_length = max(len(feature["input_ids"]) for feature in features)
        pad_token_id = self.tokenizer.pad_token_id

        input_ids = []
        attention_masks = []
        labels = []

        for feature in features:
            padding_length = max_length - len(feature["input_ids"])
            input_ids.append(
                feature["input_ids"] + [pad_token_id] * padding_length
            )
            attention_masks.append(
                feature["attention_mask"] + [0] * padding_length
            )
            labels.append(
                feature["labels"] + [-100] * padding_length
            )

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(
                attention_masks,
                dtype=torch.long,
            ),
            "labels": torch.tensor(labels, dtype=torch.long),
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
    seed=42,
):
    """Fine-tune a causal LM on GSM8K and save only its LoRA adapter."""
    if not model_name:
        raise ValueError("model_name must be supplied by the caller.")

    if max_seq_length < 1:
        raise ValueError("max_seq_length must be at least 1.")

    os.makedirs(output_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError(
                "The tokenizer needs either a pad token or an EOS token."
            )
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"
    resolved_dtype = _resolve_training_dtype(torch_dtype)

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=resolved_dtype,
    )
    model.config.use_cache = False

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=(
            lora_target_modules
            if lora_target_modules is not None
            else DEFAULT_LORA_TARGET_MODULES
        ),
        bias="none",
    )
    model = get_peft_model(model, lora_config)

    if gradient_checkpointing:
        model.enable_input_require_grads()

    model.print_trainable_parameters()

    train_dataset = _prepare_gsm8k_dataset(
        dataset=dataset,
        tokenizer=tokenizer,
        max_seq_length=max_seq_length,
    )

    use_bf16 = resolved_dtype == torch.bfloat16
    use_fp16 = resolved_dtype == torch.float16
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_train_epochs,
        learning_rate=learning_rate,
        per_device_train_batch_size=per_device_train_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        gradient_checkpointing=gradient_checkpointing,
        logging_steps=logging_steps,
        save_strategy="steps",
        save_steps=100,
        save_total_limit=4,
        report_to="none",
        remove_unused_columns=False,
        bf16=use_bf16,
        fp16=use_fp16,
        seed=seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=_CausalLMCollator(tokenizer),
    )
    trainer.train()

    # PeftModel.save_pretrained writes adapter weights/config, not base weights.
    model.save_pretrained(
        output_dir,
        safe_serialization=True,
    )

    adapter_config_path = os.path.join(output_dir, "adapter_config.json")
    adapter_weights_path = os.path.join(
        output_dir,
        "adapter_model.safetensors",
    )

    if not os.path.exists(adapter_config_path):
        raise RuntimeError("LoRA adapter_config.json was not saved.")

    if not os.path.exists(adapter_weights_path):
        raise RuntimeError("LoRA adapter_model.safetensors was not saved.")

    print(f"Saved LoRA adapter to:\n{output_dir}")
    return trainer
