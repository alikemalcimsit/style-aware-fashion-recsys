# Style-Aware Fashion Recommendation

Term project for **Recommendation Systems** (Atatürk University, Fall 2026).

Top-K next-week purchase recommendation on the
[H&M Personalized Fashion Recommendations](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations)
dataset. Purchase-based models such as LightGCN cannot recommend articles that have never
been sold. We test whether frozen CLIP image and text embeddings fix this, in two ways:

* **MM-LightGCN**: CLIP features are added to every item node of LightGCN, with a
  DropoutNet-style cold-item simulation.
* **Slot hybrid**: LightGCN fills the list and a few slots, chosen on validation, go to the
  never-sold articles closest to the customer's CLIP profile.

Results are reported separately for warm, long-tail and cold (never-sold) articles, under
three candidate sets (see *Evaluation protocol*).

## Main result (whole catalog, test week, %)

| Model | NDCG@12 | Recall@12 on never-sold articles | Top-12 slots given to never-sold articles |
|---|---|---|---|
| Popularity | 1.61 | 0.00 | 0.0 |
| ItemKNN | 1.59 | 0.00 | 0.0 |
| LightGCN | 1.88 | 0.00 | 0.0 |
| CLIP-KNN | 1.01 | 0.43 | 2.9 |
| MM-LightGCN | 1.09 | 0.38 | 40.8 |
| Hybrid (LightGCN + 1 CLIP slot) | 1.85 | **0.70** | 8.3 |
| Repurchase + Popular | **4.78** | 0.00 | 0.0 |
| **Hybrid (Repurchase + 1 CLIP slot)** | 4.72 | **0.70** | 8.3 |

Full tables, significance tests and repeat runs are in `report/final_report.pdf`; every
number there is generated from `results/` by `report/make_final.py`.

## Setup

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
export PYTHONPATH=src
```

Kaggle access: `kaggle auth login` (or an API token in `~/.kaggle/kaggle.json`), and accept
the competition rules on the Kaggle page once.

## Pipeline

| Step | Command | Output |
|---|---|---|
| 1. Download CSVs | `python scripts/download_data.py` | `data/raw/` |
| 2. Splits + data analysis | `python scripts/prepare_data.py` | `data/processed/{val,test}`, `results/data_summary.json`, `results/figures/` |
| 3. Strict candidate sets | `python scripts/prepare_data.py --candidates active` (and `catalog`) | `data/processed/{val,test}_{active,catalog}` |
| 4. Product images (downscaled) | `python scripts/download_images.py --all` | `data/images/` |
| 5. CLIP features | `python scripts/extract_clip.py --all` | `data/processed/clip_features.parquet` |
| 6. All experiments | `scripts/run_candidate_settings.sh` | `results/metrics_{active,catalog}.json`, `results/per_user/` |
| 7. Repeat runs | `python scripts/run_experiments.py --candidates catalog --tag catalog_seed1 --seed 1 --models lightgcn hybrid mm-both` | `results/metrics_catalog_seed1.json` |
| 8. Significance | `python scripts/significance.py catalog` | `results/significance_catalog.json` |
| 9. Figures | `python scripts/plot_tradeoff.py`, `python scripts/category_share.py catalog` | `results/figures/tradeoff.png`, `results/category_share_catalog.json` |
| 10. Report | `python report/make_final.py && cd report && tectonic final_report.tex` | `report/final_report.pdf` |
| 11. Demo | `streamlit run demo/app.py` | web app at http://localhost:8501 |
| 12. Mobile app | `uvicorn api.server:app --port 8000`, then `cd mobile && npx expo start` | see `mobile/README.md` |

## Evaluation protocol

* The 12 weeks before the target week are used for training; customers need ≥5 purchases;
  150,000 customers are sampled (fixed seed).
* `val` split: target = second-to-last week (epochs and hybrid slots are chosen here);
  `test` split: target = last week (reported numbers).
* Item groups by training sales: **cold** (0), **long-tail** (1–5), **warm** (>5).
* Candidate sets (`DataConfig.candidates`):
  * `observed`: training items + items the *evaluated* customers buy in the target week.
    Every cold candidate is then a correct answer, which flatters cold-start methods. It is
    kept only to reproduce the intermediate report.
  * `active`: training items + every item sold to *any* customer in the target week.
  * `catalog`: all 105,542 articles (strictest).
* Paired bootstrap over customers (1,000 resamples) for confidence intervals and p-values.

## Project layout

```
src/hmrec/
  config.py              all hyper-parameters
  data/                  loading, time-based splits and candidate sets, analysis, synthetic data
  features/              CLIP feature extraction
  models/                Popularity, ItemKNN, CLIP-KNN, LightGCN (+ multimodal), slot hybrid
  eval/                  P@K, R@K, NDCG@K, coverage; per-group and per-customer metrics; bootstrap
scripts/                 runnable steps of the pipeline
demo/                    Streamlit app (Turkish UI): explanations, new-arrival slots, feedback
api/                     FastAPI service for the mobile app
mobile/                  React Native (Expo) app
tests/                   pytest suite (synthetic data; the demo test runs when real data exists)
report/                  IEEE-format intermediate and final reports
```

## Tests

```bash
python -m pytest
```
