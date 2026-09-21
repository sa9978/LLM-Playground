import torch


class GSM8KGenerator:
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer

    def _generate(
        self,
        messages,
        max_new_tokens=256,
        do_sample=False,
        temperature=None,
        top_p=None,
    ):
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt"
        ).to(self.model.device)

        generation_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
        }

        if do_sample:
            if temperature is not None:
                generation_kwargs["temperature"] = temperature
            if top_p is not None:
                generation_kwargs["top_p"] = top_p

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                **generation_kwargs
            )

        generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]

        return self.tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True
        )

    @staticmethod
    def _direct_messages(question):
        return [
            {
                "role": "user",
                "content": (
                    "Solve the following math problem and give only the final "
                    "numerical answer. End your response exactly as:\n"
                    "#### <number>\n\n"
                    f"Question: {question}"
                )
            }
        ]

    @staticmethod
    def _cot_messages(question):
        return [
            {
                "role": "user",
                "content": (
                    "Solve the following math problem with concise step-by-step "
                    "reasoning. At the very end, write the final numerical answer "
                    "exactly as:\n"
                    "#### <number>\n\n"
                    f"Question: {question}"
                )
            }
        ]

    @staticmethod
    def _least_to_most_decomposition_messages(question):
        return [
            {
                "role": "user",
                "content": (
                    "You are solving a math problem. Break this problem into "
                    "smaller easier subproblems that can be solved "
                    "sequentially. List the subproblems only.\n\n"
                    f"Question: {question}"
                )
            }
        ]

    @staticmethod
    def _least_to_most_solution_messages(question, subproblems):
        return [
            {
                "role": "user",
                "content": (
                    "You are solving this problem step by step. Use the "
                    "following subproblems and solve them in order. Show your "
                    "reasoning and provide the final answer in the format "
                    "#### number.\n\n"
                    f"Original question: {question}\n\n"
                    f"Subproblems:\n{subproblems}"
                )
            }
        ]

    def direct_greedy(self, question, max_new_tokens=128):
        return self._generate(
            messages=self._direct_messages(question),
            max_new_tokens=max_new_tokens,
            do_sample=False
        )

    def direct_sampling(
        self,
        question,
        max_new_tokens=128,
        temperature=0.7,
        top_p=0.9,
    ):
        return self._generate(
            messages=self._direct_messages(question),
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p
        )

    def cot_greedy(self, question, max_new_tokens=256):
        return self._generate(
            messages=self._cot_messages(question),
            max_new_tokens=max_new_tokens,
            do_sample=False
        )

    def cot_sampling(
        self,
        question,
        max_new_tokens=256,
        temperature=0.7,
        top_p=0.9,
    ):
        return self._generate(
            messages=self._cot_messages(question),
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p
        )

    def least_to_most(self, question, max_new_tokens=256):
        subproblems = self._generate(
            messages=self._least_to_most_decomposition_messages(question),
            max_new_tokens=max_new_tokens,
            do_sample=False
        )
        print("Decomposition generated", flush=True)

        final_solution = self._generate(
            messages=self._least_to_most_solution_messages(
                question,
                subproblems
            ),
            max_new_tokens=max_new_tokens,
            do_sample=False
        )
        print("Final solution generated", flush=True)

        return final_solution

    def generate(self, question, method, **kwargs):
        if method == "direct_greedy":
            return self.direct_greedy(question, **kwargs)

        if method == "direct_sampling":
            return self.direct_sampling(question, **kwargs)

        if method == "cot_greedy":
            return self.cot_greedy(question, **kwargs)

        if method == "cot_sampling":
            return self.cot_sampling(question, **kwargs)

        if method == "least_to_most":
            return self.least_to_most(question, **kwargs)

        raise ValueError(
            f"Unknown method: {method}. "
            "Choose from: direct_greedy, direct_sampling, "
            "cot_greedy, cot_sampling, least_to_most."
        )
