# Frozen LLM Embeddings vs TF-IDF on Roman Urdu Sentiment (CPU-only)

Can frozen embeddings from a multilingual encoder or a small LLM beat a plain TF-IDF baseline on noisy, romanised Urdu text, without any GPU or fine-tuning? This repo tests that and reports the result, which is negative.

## Setup
- **Data:** [`community-datasets/roman_urdu`](https://huggingface.co/datasets/community-datasets/roman_urdu): 20,116 sentences (Neutral 8,816 / Positive 6,013 / Negative 5,287).
- **Split:** stratified 70/10/20 (14,080 / 2,012 / 4,024), seed 42.
- **Subset:** a 6,000-row stratified subset (4,200 / 600 / 1,200) with the same scheme, so the 0.5B LLM is affordable on CPU. Compare Qwen only against other rows in the subset setting.
- **Models:**
  - TF-IDF (1-2 grams) + class-weighted Logistic Regression
  - `paraphrase-multilingual-MiniLM-L12-v2`, frozen, mean-pooled, then LogReg or a small MLP head
  - `Qwen2.5-0.5B`, frozen, mean-pooled, then LogReg or a small MLP head
- **Spelling normalisation:** lowercase, strip URLs/mentions, drop punctuation, collapse repeated letters.
- **Hardware:** free Colab CPU runtime, no GPU.

## Results (macro-F1)

![Macro-F1 by model](results_chart.png)

Full test set (4,024 reviews):

| Model | Acc | Macro-F1 |
|---|---|---|
| Fine-tuned DistilBERT (reference, from my earlier project) | 0.664 | 0.653 |
| TF-IDF + LogReg | 0.654 | 0.649 |
| MiniLM frozen + MLP head | 0.587 | 0.577 |
| MiniLM frozen + LogReg | 0.562 | 0.557 |

Subset (1,200 test reviews):

| Model | Acc | Macro-F1 |
|---|---|---|
| TF-IDF + LogReg | 0.588 | 0.584 |
| Qwen2.5-0.5B frozen + MLP head | 0.562 | 0.549 |
| Qwen2.5-0.5B frozen + LogReg | 0.549 | 0.544 |
| MiniLM frozen + MLP head | 0.538 | 0.521 |
| MiniLM frozen + LogReg | 0.522 | 0.513 |

Everything is in [`results.csv`](results.csv).

## Findings
1. TF-IDF matches a fine-tuned DistilBERT on this data (0.649 vs 0.653).
2. Frozen embeddings lose to TF-IDF by 7-9 macro-F1 points on the full set. Pretraining rarely covers inconsistent Roman Urdu spelling.
3. The larger LLM beats the smaller encoder by about 3 points on the same subset, but still loses to TF-IDF.
4. An MLP head beats LogReg by 1-2 points.
5. Spelling normalisation did not help the embedding models (MiniLM 0.551 normalised vs 0.577 raw, full set).
6. Cost: Qwen2.5-0.5B took about 35 min and 4.5 GB RAM to embed 6,000 reviews on CPU; MiniLM took about 7 min and 1.6 GB for 20,116.

## Limitations
- Single seed and single split; differences of about 1 point are within noise.
- The Qwen run uses a 6,000-review subset, so its test set is smaller (1,200) and its numbers are not directly comparable to the full-set rows.
- The DistilBERT reference comes from a separate earlier project, not from this script.
- Frozen mean-pooled embeddings only; no fine-tuning, LoRA or Roman Urdu-specific tokenizer.

## Run
```bash
pip install -r requirements.txt
python roman_urdu_embeddings.py
```
