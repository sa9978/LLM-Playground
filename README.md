# LLM Playground: GSM8K Generation and LoRA Experiments

An experimental notebook and Python utilities for evaluating causal language models on GSM8K and fine-tuning adapters with LoRA. The project explores prompt-based generation (direct, chain-of-thought, sampling, and self-consistency) and successive LoRA training/evaluation utilities.

## What is implemented

- GSM8K generation and answer extraction utilities in `mini-proj/codes/`.
- LoRA supervised fine-tuning helpers in `mini-proj/training/`.
- A V3 evaluation path that records per-example CSV/JSON artifacts and checks compatibility with a historical LightEval protocol.
- A Colab-oriented notebook, `mini-proj/code copy.ipynb`, containing the recorded exploratory runs.

This is research/exploration code, not a packaged training service or a benchmark suite.

## Repository layout

```text
mini-proj/code copy.ipynb       Colab-oriented experiment notebook
mini-proj/codes/                generation, evaluation, and experiment helpers
mini-proj/training/             LoRA SFT and adapter-loading helpers
photos/                         pipeline illustration
```

## Setup and execution

The notebook assumes Google Colab and a Google Drive project layout. It imports the code directory dynamically and writes outputs beneath a Drive path; adapt those paths before running elsewhere.

```bash
git clone https://github.com/sa9978/LLM-Playground.git
cd LLM-Playground
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install torch transformers datasets peft accelerate sentencepiece
```

For V3 evaluation, install the exact LightEval revision required by the code:

```bash
python3 -m pip install "git+https://github.com/huggingface/lighteval.git@ea46419a93fb390e8f694f7c6c64c1e684487c9d"
```

Open `mini-proj/code copy.ipynb` in Colab or Jupyter, set the project/output paths and model name, then run its cells in order. The repository has no command-line entry point or dependency lockfile, so the commands above are a starting environment rather than a verified reproduction.

## Recorded notebook output

The notebook records exploratory runs of `Qwen2.5-1.5B-Instruct` on 50 GSM8K examples. For chain-of-thought greedy generation with a 1,024-token limit, it reports 36/50 (0.72) with the notebook's model-based extraction and 34/50 (0.68) with its flexible extractor. These are small-sample, notebook-specific observations—not a full GSM8K score, a LoRA result, or a comparison against a baseline.

## Provenance and limitations

The repository's original contribution is the experiment orchestration, evaluation/extraction code, LoRA integration, and compatibility checks. It builds on third-party libraries and models, including PyTorch, Hugging Face Transformers, PEFT, Datasets, LightEval, and models downloaded from Hugging Face.

- No `requirements.txt`, lockfile, seed manifest, or hardware/runtime record is tracked.
- Several modules are versioned iterations; the notebook determines which ones are exercised.
- Model weights, datasets, and Drive-based result files are not included.
- Do not commit access tokens, Drive mounts, downloaded model weights, or experiment data containing sensitive prompts.

## Suggested GitHub metadata

**Description:** GSM8K prompting, evaluation, and LoRA fine-tuning experiments for causal language models.

**Topics:** `large-language-models`, `llm-evaluation`, `lora`, `peft`, `gsm8k`, `transformers`, `pytorch`

## References

- [GSM8K](https://arxiv.org/abs/2110.14168)
- [LoRA](https://arxiv.org/abs/2106.09685)
- [Hugging Face PEFT](https://github.com/huggingface/peft)
- [LightEval](https://github.com/huggingface/lighteval)
