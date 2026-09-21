import os
import csv
import json
import tempfile
from collections import Counter

from evaluation import GSM8KEvaluator


def _build_experiment_name(
    method_name,
    n_examples,
    generation_kwargs
):
    parts = [method_name]

    if "temperature" in generation_kwargs:
        parts.append(
            f"temp_{generation_kwargs['temperature']}"
        )

    if "top_p" in generation_kwargs:
        parts.append(
            f"top_p_{generation_kwargs['top_p']}"
        )

    if "top_k" in generation_kwargs:
        parts.append(
            f"top_k_{generation_kwargs['top_k']}"
        )

    if "n_samples" in generation_kwargs:
        parts.append(
            f"n_samples_{generation_kwargs['n_samples']}"
        )

    if "max_new_tokens" in generation_kwargs:
        parts.append(
            f"max_tokens_{generation_kwargs['max_new_tokens']}"
        )

    parts.append(
        f"examples_{n_examples}"
    )

    return "_".join(parts)


def _load_existing_results(csv_path):
    results = []

    with open(
        csv_path,
        "r",
        encoding="utf-8"
    ) as f:
        reader = csv.DictReader(f)

        for row in reader:
            if row["example_id"] not in ("", None):
                row["example_id"] = int(
                    row["example_id"]
                )

            for key in [
                "strict_exact_match",
                "flexible_exact_match",
                "model_exact_match",
                "strict_parse_failed",
                "flexible_parse_failed",
                "model_parse_failed",
            ]:
                if key in row:
                    row[key] = (
                        row[key].lower() == "true"
                    )

            for key in [
                "gold",
                "strict_prediction",
                "flexible_prediction",
                "model_prediction",
            ]:
                if key in row and row[key] == "":
                    row[key] = None

            row.setdefault("model_prediction", None)
            row.setdefault("model_exact_match", False)
            row.setdefault("model_parse_failed", True)

            results.append(row)

    return results


def _load_self_consistency_results(csv_path):
    results = []

    with open(
        csv_path,
        "r",
        encoding="utf-8"
    ) as f:
        reader = csv.DictReader(f)

        for row in reader:
            row["example_id"] = int(row["example_id"])
            row["vote_count"] = int(row["vote_count"])
            row["agreement_rate"] = float(row["agreement_rate"])
            row["tie"] = row.get("tie", "false").lower() == "true"
            row["exact_match"] = (
                row["exact_match"].lower() == "true"
            )

            for key in ["gold", "majority_prediction"]:
                if row[key] == "":
                    row[key] = None

            results.append(row)

    return results


_SELF_CONSISTENCY_FIELDS = [
    "example_id",
    "question",
    "gold",
    "raw_sample_outputs",
    "sample_predictions",
    "majority_prediction",
    "vote_count",
    "agreement_rate",
    "tie",
    "exact_match",
]


def _save_self_consistency_checkpoint(results, csv_path):
    """Atomically replace the CSV so an interrupted write stays recoverable."""
    output_dir = os.path.dirname(csv_path)
    os.makedirs(output_dir, exist_ok=True)

    fd, temporary_path = tempfile.mkstemp(
        prefix=f".{os.path.basename(csv_path)}.",
        suffix=".tmp",
        dir=output_dir,
        text=True,
    )

    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=_SELF_CONSISTENCY_FIELDS,
            )
            writer.writeheader()
            writer.writerows(
                sorted(results, key=lambda row: row["example_id"])
            )
            f.flush()
            os.fsync(f.fileno())

        os.replace(temporary_path, csv_path)
    except Exception:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)
        raise


def _majority_vote(predictions):
    """Return an unresolved result when the highest vote count is tied."""
    counts = Counter(
        prediction
        for prediction in predictions
        if prediction is not None
    )

    if not counts:
        return None, 0, False

    vote_count = max(counts.values())
    winners = [
        prediction
        for prediction, count in counts.items()
        if count == vote_count
    ]
    tie = len(winners) > 1

    return (None if tie else winners[0]), vote_count, tie


def _all_samples_failed(row):
    try:
        predictions = json.loads(row["sample_predictions"])
    except (KeyError, TypeError, json.JSONDecodeError):
        return row["majority_prediction"] is None and not row["tie"]

    return all(prediction is None for prediction in predictions)


def _self_consistency_metrics(
    results,
    dataset_name,
    model_name,
    experiment_name,
    n_samples,
    temperature,
    top_p,
):
    n_total = len(results)
    correct = sum(row["exact_match"] for row in results)
    parse_failure_count = sum(
        _all_samples_failed(row) for row in results
    )
    tie_count = sum(row["tie"] for row in results)
    average_agreement_rate = (
        sum(row["agreement_rate"] for row in results) / n_total
        if n_total else 0.0
    )

    return {
        "dataset": dataset_name,
        "model": model_name,
        "method": experiment_name,
        "n_examples": n_total,
        "n_total": n_total,
        "n_samples": n_samples,
        "temperature": temperature,
        "top_p": top_p,
        "accuracy": correct / n_total if n_total else 0.0,
        "correct_count": correct,
        "parse_failure_count": parse_failure_count,
        "parse_failure_rate": (
            parse_failure_count / n_total if n_total else 0.0
        ),
        "tie_count": tie_count,
        "tie_rate": tie_count / n_total if n_total else 0.0,
        "average_agreement_rate": average_agreement_rate,
    }


def run_experiment(
    dataset,
    generator,
    model_name,
    method_name,
    n_examples=50,
    split="test",
    dataset_name="GSM8K",
    save_csv=True,
    force_rerun=False,
    answer_extractor_model=None,
    answer_extractor_tokenizer=None,
    **generation_kwargs
):
    experiment_name = _build_experiment_name(
        method_name=method_name,
        n_examples=n_examples,
        generation_kwargs=generation_kwargs
    )

    print("\nExperiment:")
    print(experiment_name)

    evaluator = GSM8KEvaluator(
        model_name=model_name,
        method_name=experiment_name,
        dataset_name=dataset_name,
        answer_extractor_model=answer_extractor_model,
        answer_extractor_tokenizer=answer_extractor_tokenizer
    )

    results_dir = evaluator.get_results_dir()

    csv_path = os.path.join(
        results_dir,
        f"{experiment_name}.csv"
    )

    if os.path.exists(csv_path) and not force_rerun:
        print("Existing result found.")
        print("Skipping generation:")
        print(csv_path)

        evaluator.results = _load_existing_results(
            csv_path
        )

        metrics = evaluator.metrics()

        return metrics, evaluator

    print("Running generation...")

    predictions = []
    gold_answers = []
    questions = []

    for i in range(n_examples):
        example = dataset[split][i]

        question = example["question"]
        gold_answer = example["answer"]

        if method_name == "least_to_most":
            print(f"Example {i + 1}/{n_examples}", flush=True)

        output = generator.generate(
            question=question,
            method=method_name,
            **generation_kwargs
        )

        predictions.append(output)
        gold_answers.append(gold_answer)
        questions.append(question)

        print(
            f"{i + 1}/{n_examples} completed"
        )

    metrics = evaluator.evaluate(
        predictions=predictions,
        gold_answers=gold_answers,
        questions=questions
    )

    if save_csv:
        evaluator.save_csv(
            filename=f"{experiment_name}.csv"
        )

    return metrics, evaluator


def run_self_consistency_experiment(
    dataset,
    generator,
    model_name,
    n_examples=50,
    split="test",
    dataset_name="GSM8K",
    n_samples=5,
    temperature=0.7,
    top_p=0.9,
    max_new_tokens=1024,
    save_csv=True,
    force_rerun=False,
    answer_extractor_model=None,
    answer_extractor_tokenizer=None,
    verbose=True,
):
    if n_samples < 1:
        raise ValueError("n_samples must be at least 1.")

    experiment_name = (
        f"cot_self_consistency_"
        f"temp_{temperature}_"
        f"top_p_{top_p}_"
        f"n_samples_{n_samples}_"
        f"max_tokens_{max_new_tokens}_"
        f"examples_{n_examples}"
    )

    print("\nExperiment:")
    print(experiment_name)

    evaluator = GSM8KEvaluator(
        model_name=model_name,
        method_name=experiment_name,
        dataset_name=dataset_name,
        answer_extractor_model=answer_extractor_model,
        answer_extractor_tokenizer=answer_extractor_tokenizer,
    )

    results_dir = evaluator.get_results_dir()
    csv_path = os.path.join(results_dir, f"{experiment_name}.csv")

    if os.path.exists(csv_path) and not force_rerun:
        results = _load_self_consistency_results(csv_path)
        completed_ids = {
            row["example_id"] for row in results
        }

        if all(i in completed_ids for i in range(n_examples)):
            print("Existing result found.")
            print("Skipping generation:")
            print(csv_path)

            evaluator.results = sorted(
                results,
                key=lambda row: row["example_id"],
            )
            metrics = _self_consistency_metrics(
                evaluator.results,
                dataset_name,
                model_name,
                experiment_name,
                n_samples,
                temperature,
                top_p,
            )
            return metrics, evaluator

        print(
            f"Resuming with {len(completed_ids)}/{n_examples} "
            "examples completed."
        )
    else:
        results = []
        completed_ids = set()

        if save_csv and force_rerun:
            _save_self_consistency_checkpoint(results, csv_path)

    print("Running self-consistency generation...")
    extract_prediction = (
        evaluator.extract_model_prediction
        if answer_extractor_model is not None
        else evaluator.extract_flexible_prediction
    )

    for i in range(n_examples):
        if i in completed_ids:
            continue

        example = dataset[split][i]
        question = example["question"]
        gold = evaluator.extract_gold(example["answer"])

        if verbose:
            print(
                f"Example {i + 1}/{n_examples}: "
                f"generating {n_samples} samples",
                flush=True,
            )

        raw_samples = []
        sample_predictions = []

        for sample_index in range(n_samples):
            if verbose:
                print(
                    f"  Sample {sample_index + 1}/{n_samples}: generating...",
                    end="",
                    flush=True,
                )

            output = generator.generate(
                question=question,
                method="cot_sampling",
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
            )
            raw_samples.append(output)

            if verbose:
                print(" extracting...", end="", flush=True)

            prediction = extract_prediction(output)
            sample_predictions.append(prediction)

            if verbose:
                print(f" done (prediction={prediction!r})", flush=True)

        majority_prediction, vote_count, tie = _majority_vote(
            sample_predictions
        )

        results.append({
            "example_id": i,
            "question": question,
            "gold": gold,
            "raw_sample_outputs": json.dumps(
                raw_samples,
                ensure_ascii=False,
            ),
            "sample_predictions": json.dumps(sample_predictions),
            "majority_prediction": majority_prediction,
            "vote_count": vote_count,
            "agreement_rate": vote_count / n_samples,
            "tie": tie,
            "exact_match": (
                majority_prediction is not None
                and gold is not None
                and majority_prediction == gold
            ),
        })

        if save_csv:
            _save_self_consistency_checkpoint(results, csv_path)

        print(f"{i + 1}/{n_examples} completed", flush=True)

    evaluator.results = sorted(
        results,
        key=lambda row: row["example_id"],
    )

    if save_csv:
        print(f"Saved results to:\n{csv_path}")

    metrics = _self_consistency_metrics(
        evaluator.results,
        dataset_name,
        model_name,
        experiment_name,
        n_samples,
        temperature,
        top_p,
    )

    return metrics, evaluator
