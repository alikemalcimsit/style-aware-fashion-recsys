"""Project-wide settings. Every experiment reads its parameters from here."""
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
IMAGE_DIR = PROJECT_ROOT / "data" / "images"
RESULTS_DIR = PROJECT_ROOT / "results"

KAGGLE_COMPETITION = "h-and-m-personalized-fashion-recommendations"


@dataclass(frozen=True)
class DataConfig:
    train_weeks: int = 12          # weeks of history used for training
    min_user_purchases: int = 5    # users with fewer training purchases are dropped
    max_users: int | None = 150_000  # random user sample to fit on a laptop (None = all)
    long_tail_max: int = 5         # 1..long_tail_max training sales => long-tail item
    candidates: str = "observed"   # observed | active | catalog, see hmrec.data.split
    seed: int = 42


@dataclass(frozen=True)
class TrainConfig:
    embedding_dim: int = 64
    num_layers: int = 3
    lr: float = 2e-2               # chosen by a short sweep on the validation split
    l2_reg: float = 1e-4
    batch_size: int = 8192
    epochs: int = 40
    patience: int = 3              # early stopping on validation NDCG@12 (checks)
    eval_every: int = 2
    cold_dropout: float = 0.3      # share of items scored from content only (MM model)
    seed: int = 42


@dataclass(frozen=True)
class EvalConfig:
    ks: tuple[int, ...] = field(default=(12, 20))
    main_k: int = 12
