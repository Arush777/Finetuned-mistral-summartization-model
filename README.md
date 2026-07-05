# Mistral Summarization Fine-Tuning with QLoRA and LoRA

This repository implements a parameter-efficient fine-tuning pipeline for abstractive summarization using a Mistral-style causal language model, QLoRA, and LoRA adapters.

## Purpose

The goal is to explore memory-efficient summarization fine-tuning under limited hardware constraints while keeping the training and evaluation pipeline easy to modify.

## What I implemented

- Data preprocessing for summarization prompts.
- QLoRA-based model loading.
- LoRA adapter setup.
- Supervised fine-tuning loop.
- Summary generation utility.
- Evaluation hooks for ROUGE and BERTScore.

## Tech stack

| Area | Tools |
|---|---|
| Base model | Mistral-style causal language model |
| Fine-tuning | LoRA / QLoRA |
| Quantization | bitsandbytes 4-bit loading |
| Training | PyTorch, Transformers, PEFT |
| Data | CNN/DailyMail-style summarization data |
| Metrics | ROUGE, BERTScore |
| Format | Jupyter notebook |

## Pipeline

```text
Load summarization dataset
        ↓
Format article-summary pairs into prompts
        ↓
Load quantized base model
        ↓
Attach LoRA adapters
        ↓
Fine-tune on summarization objective
        ↓
Generate summaries
        ↓
Evaluate with ROUGE and BERTScore
```

## Usage

Update commands after testing from a clean clone.

```bash
git clone https://github.com/Arush777/Finetuned-mistral-summartization-model.git
cd Finetuned-mistral-summartization-model
```

Open the notebook:

```bash
jupyter notebook peft-project.ipynb
```

## Example training API

```python
tuner = SFTFineTuner(
    model_name="mistral-base",
    data_df=my_dataframe,
    output_dir="./output"
)

tuner.run()
```

## Evaluation

The notebook is designed to compute:

- ROUGE-1
- ROUGE-2
- ROUGE-L
- BERTScore F1

## Results

Do **not** keep sample metrics here. Replace this table only after rerunning evaluation and saving the outputs.

| Run | Base model | Dataset split | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore F1 |
|---|---|---|---:|---:|---:|---:|
| TODO | TODO | TODO | TODO | TODO | TODO | TODO |

## What to add next

- Add exact model checkpoint name.
- Add GPU used and training time.
- Add real metrics from your latest run.
- Add 3 example articles with generated vs reference summaries.
- Add `requirements.txt`.
- Add a script version outside the notebook.
- Fix the repository spelling from `summartization` to `summarization` if possible.

## Status

Notebook-based fine-tuning experiment. This should be treated as a learning/research repo unless real evaluation logs and reproducibility instructions are added.
