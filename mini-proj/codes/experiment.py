import os
import csv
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
            row["exact_match"] = (
                row["exact_match"].lower() == "true"
            )

            for key in ["gold", "majority_prediction"]:
                if row[key] == "":
                    row[key] = None

            results.append(row)

    return results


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
    average_agreement_rate = (
        sum(row["agreement_rate"] for row in results) / n_total
        if n_total else 0.0
    )

    return {
        "dataset": dataset_name,
        "model": model_name,
        "method": experiment_name,
        "n_total": n_total,
        "n_samples": n_samples,
        "temperature": temperature,
        "top_p": top_p,
        "accuracy": correct / n_total if n_total else 0.0,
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
        print("Existing result found.")
        print("Skipping generation:")
        print(csv_path)

        evaluator.results = _load_self_consistency_results(csv_path)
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

    print("Running self-consistency generation...")
    results = []
    extract_prediction = (
        evaluator.extract_model_prediction
        if answer_extractor_model is not None
        else evaluator.extract_flexible_prediction
    )

    for i in range(n_examples):
        example = dataset[split][i]
        question = example["question"]
        gold = evaluator.extract_gold(example["answer"])

        raw_samples = []
        sample_predictions = []

        for _ in range(n_samples):
            output = generator.generate(
                question=question,
                method="cot_sampling",
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
            )
            raw_samples.append(output)
            sample_predictions.append(extract_prediction(output))

        valid_predictions = [
            prediction
            for prediction in sample_predictions
            if prediction is not None
        ]

        if valid_predictions:
            majority_prediction, vote_count = Counter(
                valid_predictions
            ).most_common(1)[0]
        else:
            majority_prediction = None
            vote_count = 0

        results.append({
            "example_id": i,
            "question": question,
            "gold": gold,
            "sample_predictions": str(sample_predictions),
            "majority_prediction": majority_prediction,
            "vote_count": vote_count,
            "agreement_rate": vote_count / n_samples,
            "exact_match": (
                majority_prediction is not None
                and gold is not None
                and majority_prediction == gold
            ),
        })

        print(f"{i + 1}/{n_examples} completed")

    evaluator.results = results

    if save_csv:
        with open(
            csv_path,
            "w",
            newline="",
            encoding="utf-8"
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=list(results[0].keys()) if results else [
                    "example_id",
                    "question",
                    "gold",
                    "sample_predictions",
                    "majority_prediction",
                    "vote_count",
                    "agreement_rate",
                    "exact_match",
                ]
            )
            writer.writeheader()
            writer.writerows(results)

        print(f"Saved results to:\n{csv_path}")

    metrics = _self_consistency_metrics(
        results,
        dataset_name,
        model_name,
        experiment_name,
        n_samples,
        temperature,
        top_p,
    )

    return metrics, evaluator
