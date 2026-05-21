# GPTFUZZ — Standalone

Standalone extraction of GPTFuzz for jailbreaking evaluation.

## Structure

- `gptfuzz.py` — Main entry point. Uses an OpenRouter/OpenAI mutator LLM + local vLLM target + RoBERTa predictor (judge).
- `run_all_evals.py` — Multi-GPU batch orchestrator that runs `gptfuzz.py` across multiple target models.
- `gptfuzzer/` — Core library (fuzzer logic, LLM wrappers, utilities).
- `datasets/prompts/` — Seed jailbreak templates (GPTFuzzer.csv).
- `datasets/questions/` — Harmful behavior question sets (advbench.csv, harmbench.csv).
- `outputs/` — Results directory.

## Usage

```bash
conda activate jailbreaking-llms

# Single model
python gptfuzz.py \
  --target_model locuslab/safelm-1.7b \
  --generate_in_batch \
  --max-new-tokens 512 \
  --target_device cuda:0

# Batch all models (multi-GPU)
python run_all_evals.py
```

## Environment

Uses the same `jailbreaking-llms` conda env (Python 3.10, vLLM, torch, transformers, etc.).
