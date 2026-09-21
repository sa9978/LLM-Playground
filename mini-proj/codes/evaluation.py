import re
import os
import csv
from decimal import Decimal, InvalidOperation


class GSM8KEvaluator:
    def __init__(
        self,
        model_name,
        method_name,
        dataset_name="GSM8K",
        project_root="/content/drive/MyDrive/LLM/MiniProject"
    ):
        self.results = []
        self.model_name = model_name
        self.method_name = method_name
        self.dataset_name = dataset_name
        self.project_root = project_root

    @staticmethod
    def normalize_number(x):
        if x is None:
            return None

        x = x.replace(",", "").replace("$", "").strip()

        try:
            value = Decimal(x)

            if value == value.to_integral():
                return str(value.to_integral())

            return format(value.normalize(), "f")

        except InvalidOperation:
            return None

    @classmethod
    def extract_gold(cls, answer):
        match = re.search(
            r"####\s*([-+]?(?:\d[\d,]*)(?:\.\d+)?)",
            answer
        )

        if not match:
            return None

        return cls.normalize_number(match.group(1))

    @classmethod
    def extract_strict_prediction(cls, text):
        match = re.search(
            r"####\s*([-+]?(?:\d[\d,]*)(?:\.\d+)?)",
            text
        )

        if not match:
            return None

        return cls.normalize_number(match.group(1))

    @classmethod
    def extract_flexible_prediction(cls, text):
        strict = cls.extract_strict_prediction(text)

        if strict is not None:
            return strict

        numbers = re.findall(
            r"\$?\s*[-+]?(?:\d[\d,]*)(?:\.\d+)?",
            text
        )

        if not numbers:
            return None

        return cls.normalize_number(numbers[-1])

    def add(
        self,
        prediction_text,
        gold_text,
        question=None,
        example_id=None
    ):
        gold = self.extract_gold(gold_text)
        strict_prediction = self.extract_strict_prediction(prediction_text)
        flexible_prediction = self.extract_flexible_prediction(prediction_text)

        result = {
            "example_id": example_id,
            "question": question,
            "raw_prediction": prediction_text,
            "gold": gold,
            "strict_prediction": strict_prediction,
            "flexible_prediction": flexible_prediction,
            "strict_exact_match": (
                strict_prediction is not None
                and gold is not None
                and strict_prediction == gold
            ),
            "flexible_exact_match": (
                flexible_prediction is not None
                and gold is not None
                and flexible_prediction == gold
            ),
            "strict_parse_failed": strict_prediction is None,
            "flexible_parse_failed": flexible_prediction is None,
        }

        self.results.append(result)
        return result

    def evaluate(
        self,
        predictions,
        gold_answers,
        questions=None
    ):
        if len(predictions) != len(gold_answers):
            raise ValueError(
                "predictions and gold_answers must have the same length."
            )

        if questions is not None and len(questions) != len(predictions):
            raise ValueError(
                "questions must have the same length as predictions."
            )

        self.results = []

        for i, (prediction, gold) in enumerate(
            zip(predictions, gold_answers)
        ):
            question = None if questions is None else questions[i]

            self.add(
                prediction_text=prediction,
                gold_text=gold,
                question=question,
                example_id=i
            )

        return self.metrics()

    def metrics(self):
        n = len(self.results)

        if n == 0:
            return {
                "dataset": self.dataset_name,
                "model": self.model_name,
                "method": self.method_name,
                "n_total": 0,
                "strict_exact_match_accuracy": 0.0,
                "flexible_exact_match_accuracy": 0.0,
                "strict_parse_failure_rate": 0.0,
                "flexible_parse_failure_rate": 0.0,
            }

        strict_correct = sum(
            r["strict_exact_match"]
            for r in self.results
        )

        flexible_correct = sum(
            r["flexible_exact_match"]
            for r in self.results
        )

        strict_parse_failures = sum(
            r["strict_parse_failed"]
            for r in self.results
        )

        flexible_parse_failures = sum(
            r["flexible_parse_failed"]
            for r in self.results
        )

        return {
            "dataset": self.dataset_name,
            "model": self.model_name,
            "method": self.method_name,
            "n_total": n,
            "strict_correct": strict_correct,
            "flexible_correct": flexible_correct,
            "strict_exact_match_accuracy": strict_correct / n,
            "flexible_exact_match_accuracy": flexible_correct / n,
            "strict_parse_failures": strict_parse_failures,
            "flexible_parse_failures": flexible_parse_failures,
            "strict_parse_failure_rate": strict_parse_failures / n,
            "flexible_parse_failure_rate": flexible_parse_failures / n,
        }

    def failures(self, mode="flexible"):
        if mode not in {"strict", "flexible"}:
            raise ValueError(
                "mode must be 'strict' or 'flexible'."
            )

        key = f"{mode}_exact_match"

        return [
            result
            for result in self.results
            if not result[key]
        ]

    def get_results_dir(self):
        dataset = (
            self.dataset_name
            .replace("/", "_")
            .replace(" ", "_")
        )

        model = (
            self.model_name
            .replace("/", "_")
            .replace(" ", "_")
        )

        path = os.path.join(
            self.project_root,
            dataset,
            model,
            "results"
        )

        os.makedirs(path, exist_ok=True)
        return path

    def save_csv(self, filename=None):
        if not self.results:
            raise ValueError(
                "No results available. Run evaluate() first."
            )

        output_dir = self.get_results_dir()

        if filename is None:
            method = (
                self.method_name
                .replace("/", "_")
                .replace(" ", "_")
            )

            filename = f"{method}.csv"

        path = os.path.join(
            output_dir,
            filename
        )

        fieldnames = list(self.results[0].keys())

        with open(
            path,
            "w",
            newline="",
            encoding="utf-8"
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=fieldnames
            )

            writer.writeheader()
            writer.writerows(self.results)

        print(f"Saved results to:\n{path}")
        return path
