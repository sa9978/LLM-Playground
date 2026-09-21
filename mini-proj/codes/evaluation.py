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
        project_root="/content/drive/MyDrive/LLM/MiniProject",
        answer_extractor_model=None,
        answer_extractor_tokenizer=None
    ):
        if ((answer_extractor_model is None)
                != (answer_extractor_tokenizer is None)):
            raise ValueError(
                "answer_extractor_model and answer_extractor_tokenizer "
                "must be provided together."
            )

        self.results = []
        self.model_name = model_name
        self.method_name = method_name
        self.dataset_name = dataset_name
        self.project_root = project_root
        self.answer_extractor_model = answer_extractor_model
        self.answer_extractor_tokenizer = answer_extractor_tokenizer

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

    def extract_model_prediction(self, text):
        if self.answer_extractor_model is None:
            return None

        raw_number = re.fullmatch(
            r"\s*\$?\s*([-+]?(?:\d[\d,]*)(?:\.\d+)?)\s*",
            text
        )

        if raw_number:
            return self.normalize_number(raw_number.group(1))

        import torch

        prompt = (
            "Extract the explicit final numerical answer from the response "
            "below. Do not solve the problem, repair the reasoning, or infer "
            "a missing answer. If there is no clear explicit final numerical "
            "answer, output NONE. Otherwise output only the single number, "
            "with no words or explanation.\n\n"
            "Response:\n"
            f"{text}"
        )

        tokenizer = self.answer_extractor_tokenizer
        model = self.answer_extractor_model

        if hasattr(tokenizer, "apply_chat_template"):
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True
            )

        inputs = tokenizer(
            prompt,
            return_tensors="pt"
        )

        if hasattr(inputs, "to"):
            inputs = inputs.to(model.device)
        else:
            inputs = {
                key: value.to(model.device)
                for key, value in inputs.items()
            }

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=16
            )

        prompt_length = inputs["input_ids"].shape[1]
        generated_tokens = outputs[0][prompt_length:]
        extracted_text = tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True
        ).strip()

        extracted_numbers = re.findall(
            r"\$?\s*[-+]?(?:\d[\d,]*)(?:\.\d+)?",
            extracted_text
        )

        if len(extracted_numbers) != 1:
            return None

        extracted_number = self.normalize_number(extracted_numbers[0])
        original_numbers = {
            self.normalize_number(number)
            for number in re.findall(
                r"\$?\s*[-+]?(?:\d[\d,]*)(?:\.\d+)?",
                text
            )
        }

        if (extracted_number is None
                or extracted_number not in original_numbers):
            return None

        return extracted_number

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
        model_prediction = self.extract_model_prediction(prediction_text)

        result = {
            "example_id": example_id,
            "question": question,
            "raw_prediction": prediction_text,
            "gold": gold,
            "strict_prediction": strict_prediction,
            "flexible_prediction": flexible_prediction,
            "model_prediction": model_prediction,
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
            "model_exact_match": (
                model_prediction is not None
                and gold is not None
                and model_prediction == gold
            ),
            "strict_parse_failed": strict_prediction is None,
            "flexible_parse_failed": flexible_prediction is None,
            "model_parse_failed": model_prediction is None,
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
                "strict_correct": 0,
                "flexible_correct": 0,
                "model_correct": 0,
                "strict_exact_match_accuracy": 0.0,
                "flexible_exact_match_accuracy": 0.0,
                "model_exact_match_accuracy": 0.0,
                "strict_parse_failures": 0,
                "flexible_parse_failures": 0,
                "model_parse_failures": 0,
                "strict_parse_failure_rate": 0.0,
                "flexible_parse_failure_rate": 0.0,
                "model_parse_failure_rate": 0.0,
            }

        strict_correct = sum(
            r["strict_exact_match"]
            for r in self.results
        )

        flexible_correct = sum(
            r["flexible_exact_match"]
            for r in self.results
        )

        model_correct = sum(
            r["model_exact_match"]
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

        model_parse_failures = sum(
            r["model_parse_failed"]
            for r in self.results
        )

        return {
            "dataset": self.dataset_name,
            "model": self.model_name,
            "method": self.method_name,
            "n_total": n,
            "strict_correct": strict_correct,
            "flexible_correct": flexible_correct,
            "model_correct": model_correct,
            "strict_exact_match_accuracy": strict_correct / n,
            "flexible_exact_match_accuracy": flexible_correct / n,
            "model_exact_match_accuracy": model_correct / n,
            "strict_parse_failures": strict_parse_failures,
            "flexible_parse_failures": flexible_parse_failures,
            "model_parse_failures": model_parse_failures,
            "strict_parse_failure_rate": strict_parse_failures / n,
            "flexible_parse_failure_rate": flexible_parse_failures / n,
            "model_parse_failure_rate": model_parse_failures / n,
        }

    def failures(self, mode="flexible"):
        if mode not in {"strict", "flexible", "model"}:
            raise ValueError(
                "mode must be 'strict', 'flexible', or 'model'."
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
