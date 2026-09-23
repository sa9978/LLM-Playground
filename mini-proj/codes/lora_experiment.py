"""Experiment runners kept separate from the original GSM8K pipeline."""

import csv
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

try:
    from .lora_evaluation import LoRAGSM8KEvaluator
except ImportError:  # Supports notebook imports after adding codes/ to sys.path.
    from lora_evaluation import LoRAGSM8KEvaluator


_METHODS = {
    "lora_direct_greedy",
    "lora_cot_greedy",
    "lora_sampling",
    "lora_self_consistency",
    "lora_least_to_most",
}


def _adapter_name(generator, adapter_path, adapter_name):
    if adapter_name:
        return adapter_name
    path = adapter_path or getattr(generator.model, "lora_adapter_path", None)
    if path:
        return Path(str(path).rstrip("/")).name
    return "lora_adapter"


def _experiment_name(method_name, n_examples, kwargs):
    # The directory already identifies this as LoRA, so filenames stay concise.
    name = method_name.removeprefix("lora_")
    parts = [name]
    for key in ("temperature", "top_p", "n_samples", "max_new_tokens"):
        if key in kwargs:
            parts.append(f"{key}_{kwargs[key]}")
    parts.append(f"examples_{n_examples}")
    return "_".join(parts)


def _read_rows(path):
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["example_id"] = int(row["example_id"])
        for key in (
            "strict_exact_match", "flexible_exact_match", "model_exact_match",
            "strict_parse_failed", "flexible_parse_failed", "model_parse_failed",
        ):
            if key in row:
                row[key] = row[key].lower() == "true"
        for key in ("gold", "strict_prediction", "flexible_prediction", "model_prediction"):
            if row.get(key) == "":
                row[key] = None
    return rows


def _save_rows(rows, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, temporary_path = tempfile.mkstemp(
        prefix=f".{os.path.basename(path)}.", suffix=".tmp",
        dir=os.path.dirname(path), text=True,
    )
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(sorted(rows, key=lambda row: row["example_id"]))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    except Exception:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)
        raise


def run_lora_experiment(
    dataset,
    generator,
    model_name,
    method_name,
    n_examples=50,
    split="test",
    dataset_name="GSM8K",
    save_csv=True,
    force_rerun=False,
    adapter_path=None,
    adapter_name=None,
    project_root="/content/drive/MyDrive/LLM/MiniProject/GSM8K",
    answer_extractor_model=None,
    answer_extractor_tokenizer=None,
    evaluator_class=LoRAGSM8KEvaluator,
    **generation_kwargs,
):
    """Run one LoRA experiment, including resumable self-consistency."""
    if method_name not in _METHODS:
        raise ValueError(
            f"Unknown LoRA method: {method_name}. Choose from: "
            + ", ".join(sorted(_METHODS))
            + "."
        )

    if ((answer_extractor_model is None)
            != (answer_extractor_tokenizer is None)):
        raise ValueError(
            "answer_extractor_model and answer_extractor_tokenizer must be "
            "provided together."
        )

    if answer_extractor_model is generator.model:
        raise ValueError(
            "Do not use the LoRA generation model as the answer extractor. "
            "Pass the same separately loaded base extractor model/tokenizer "
            "used by the non-LoRA experiment."
        )

    if method_name == "lora_self_consistency":
        return _run_self_consistency(
            dataset=dataset, generator=generator, model_name=model_name,
            n_examples=n_examples, split=split, dataset_name=dataset_name,
            save_csv=save_csv, force_rerun=force_rerun,
            adapter_path=adapter_path, adapter_name=adapter_name,
            project_root=project_root,
            answer_extractor_model=answer_extractor_model,
            answer_extractor_tokenizer=answer_extractor_tokenizer,
            evaluator_class=evaluator_class,
            **generation_kwargs,
        )

    experiment_name = _experiment_name(method_name, n_examples, generation_kwargs)
    evaluator = evaluator_class(
        model_name=model_name, method_name=experiment_name,
        dataset_name=dataset_name, project_root=project_root,
        adapter_name=_adapter_name(generator, adapter_path, adapter_name),
        answer_extractor_model=answer_extractor_model,
        answer_extractor_tokenizer=answer_extractor_tokenizer,
    )
    csv_path = os.path.join(evaluator.get_results_dir(), f"{experiment_name}.csv")

    print(f"\nLoRA experiment:\n{experiment_name}")
    if os.path.exists(csv_path) and not force_rerun:
        print(f"Existing result found. Skipping generation:\n{csv_path}")
        evaluator.results = _read_rows(csv_path)
        return evaluator.metrics(), evaluator

    predictions, gold_answers, questions = [], [], []
    for index in range(n_examples):
        example = dataset[split][index]
        predictions.append(generator.generate(
            question=example["question"], method=method_name, **generation_kwargs,
        ))
        gold_answers.append(example["answer"])
        questions.append(example["question"])
        print(f"{index + 1}/{n_examples} completed", flush=True)

    metrics = evaluator.evaluate(predictions, gold_answers, questions)
    if save_csv:
        evaluator.save_csv(filename=f"{experiment_name}.csv")
    return metrics, evaluator


def _run_self_consistency(
    dataset, generator, model_name, n_examples, split, dataset_name,
    save_csv, force_rerun, adapter_path, adapter_name, project_root,
    answer_extractor_model, answer_extractor_tokenizer,
    evaluator_class,
    n_samples=5, temperature=0.7, top_p=0.9, max_new_tokens=1024,
    **unused_kwargs,
):
    if n_samples < 1:
        raise ValueError("n_samples must be at least 1.")
    settings = {
        "temperature": temperature, "top_p": top_p,
        "n_samples": n_samples, "max_new_tokens": max_new_tokens,
    }
    experiment_name = _experiment_name("lora_self_consistency", n_examples, settings)
    evaluator = evaluator_class(
        model_name=model_name, method_name=experiment_name,
        dataset_name=dataset_name, project_root=project_root,
        adapter_name=_adapter_name(generator, adapter_path, adapter_name),
        answer_extractor_model=answer_extractor_model,
        answer_extractor_tokenizer=answer_extractor_tokenizer,
    )
    csv_path = os.path.join(evaluator.get_results_dir(), f"{experiment_name}.csv")
    rows = [] if force_rerun or not os.path.exists(csv_path) else _read_sc_rows(csv_path)
    completed = {row["example_id"] for row in rows}
    if len(completed) >= n_examples:
        evaluator.results = sorted(rows, key=lambda row: row["example_id"])
        return _sc_metrics(evaluator, n_samples), evaluator

    for index in range(n_examples):
        if index in completed:
            continue
        example = dataset[split][index]
        outputs = [generator.generate(
            question=example["question"], method="lora_self_consistency",
            temperature=temperature, top_p=top_p,
            max_new_tokens=max_new_tokens,
        ) for _ in range(n_samples)]
        predictions = [evaluator.extract_strict_prediction(x) for x in outputs]
        counts = Counter(x for x in predictions if x is not None)
        vote_count = max(counts.values(), default=0)
        winners = [x for x, count in counts.items() if count == vote_count]
        tie = len(winners) > 1
        majority = winners[0] if len(winners) == 1 else None
        gold = evaluator.extract_gold(example["answer"])
        rows.append({
            "example_id": index, "question": example["question"], "gold": gold,
            "raw_sample_outputs": json.dumps(outputs, ensure_ascii=False),
            "sample_predictions": json.dumps(predictions),
            "majority_prediction": majority, "vote_count": vote_count,
            "agreement_rate": vote_count / n_samples, "tie": tie,
            "exact_match": majority is not None and majority == gold,
        })
        if save_csv:
            _save_rows(rows, csv_path)
        print(f"{index + 1}/{n_examples} completed", flush=True)

    evaluator.results = sorted(rows, key=lambda row: row["example_id"])
    return _sc_metrics(evaluator, n_samples), evaluator


def _read_sc_rows(path):
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["example_id"] = int(row["example_id"])
        row["vote_count"] = int(row["vote_count"])
        row["agreement_rate"] = float(row["agreement_rate"])
        row["tie"] = row["tie"].lower() == "true"
        row["exact_match"] = row["exact_match"].lower() == "true"
        for key in ("gold", "majority_prediction"):
            row[key] = row[key] or None
    return rows


def _sc_metrics(evaluator, n_samples):
    rows = evaluator.results
    total = len(rows)
    correct = sum(row["exact_match"] for row in rows)
    failures = sum(
        all(value is None for value in json.loads(row["sample_predictions"]))
        for row in rows
    )
    return {
        "dataset": evaluator.dataset_name, "model": evaluator.model_name,
        "method": evaluator.method_name, "n_examples": total,
        "n_total": total, "n_samples": n_samples,
        "accuracy": correct / total if total else 0.0,
        "correct_count": correct, "parse_failure_count": failures,
        "parse_failure_rate": failures / total if total else 0.0,
        "tie_count": sum(row["tie"] for row in rows),
        "tie_rate": sum(row["tie"] for row in rows) / total if total else 0.0,
        "average_agreement_rate": (
            sum(row["agreement_rate"] for row in rows) / total if total else 0.0
        ),
    }
