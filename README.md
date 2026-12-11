# Style-Aware Fashion Recommendation

Term project for **Recommendation Systems** (Atatürk University, Fall 2026).

Top-K next-week purchase recommendation on the
[H&M Personalized Fashion Recommendations](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations)
dataset. We compare Popularity, ItemKNN and LightGCN with a **multimodal LightGCN** that adds
frozen CLIP image/text embeddings to every item, so that new (cold-start) and rarely sold
items can also be recommended. Results are reported separately for warm, long-tail and cold items.

## Setup

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
export PYTHONPATH=src
```

Kaggle access: put your API token in `~/.kaggle/kaggle.json` and accept the competition rules
on the Kaggle page once.

## Pipeline

| Step | Command | Output |
|---|---|---|
| 1. Download CSVs | `python scripts/download_data.py` | `data/raw/` |
| 2. Splits + data analysis | `python scripts/prepare_data.py` | `data/processed/{val,test}`, `results/data_summary.json`, `results/figures/` |
| 3. Images of used articles | `python scripts/download_images.py` | `data/images/` |
| 4. CLIP features | `python scripts/extract_clip.py` | `data/processed/clip_features.parquet` |
| 5. Experiments | `python scripts/run_experiments.py` | `results/metrics_main.json`, `results/results_main.md` |
| 6. Demo | `streamlit run demo/app.py` | web app |

Ablations: `python scripts/run_experiments.py --models mm-image mm-text mm-both-nodrop --tag ablation`

## Project layout

```
src/hmrec/
  config.py              all hyper-parameters
  data/                  loading, time-based split, data analysis, synthetic data
  features/              CLIP feature extraction
  models/                Popularity, ItemKNN, CLIP-KNN, LightGCN (+ multimodal), trainer
  eval/                  P@K, R@K, NDCG@K, coverage; warm / long-tail / cold breakdown
scripts/                 runnable steps of the pipeline
demo/                    Streamlit app with like/dislike feedback
tests/                   pytest suite (runs on synthetic data, no download needed)
report/                  IEEE-format reports
```

## Evaluation protocol

* Last 12 weeks before the target week are used for training; customers need ≥5 purchases.
* `val` split: target = second-to-last week (early stopping); `test` split: target = last week.
* Candidates = items sold in training + items sold in the target week (new arrivals).
* Item groups by training sales: **cold** (0), **long-tail** (1–5), **warm** (>5).

## Tests

```bash
python -m pytest
```
