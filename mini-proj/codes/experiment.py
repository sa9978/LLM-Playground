import os
import csv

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
                "strict_parse_failed",
                "flexible_parse_failed",
            ]:
                row[key] = (
                    row[key].lower() == "true"
                )

            for key in [
                "gold",
                "strict_prediction",
                "flexible_prediction",
            ]:
                if row[key] == "":
                    row[key] = None

            results.append(row)

    return results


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
        dataset_name=dataset_name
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
