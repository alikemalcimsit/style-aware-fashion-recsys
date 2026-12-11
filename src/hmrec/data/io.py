"""Reading the raw Kaggle CSV files and caching them as Parquet."""
from pathlib import Path

import pandas as pd

TRANSACTION_COLUMNS = ["t_dat", "customer_id", "article_id", "price", "sales_channel_id"]
ARTICLE_TEXT_COLUMNS = [
    "prod_name", "product_type_name", "product_group_name", "graphical_appearance_name",
    "colour_group_name", "perceived_colour_master_name", "department_name",
    "index_group_name", "section_name", "garment_group_name", "detail_desc",
]


def _require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download the data first: python scripts/download_data.py"
        )
    return path


def load_transactions(raw_dir: Path) -> pd.DataFrame:
    """Load transactions, using a Parquet cache after the first (slow) CSV read."""
    cache = raw_dir / "transactions.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    df = pd.read_csv(
        _require(raw_dir / "transactions_train.csv"),
        usecols=TRANSACTION_COLUMNS,
        dtype={"customer_id": "string", "article_id": "int64",
               "price": "float32", "sales_channel_id": "int8"},
        parse_dates=["t_dat"],
        engine="pyarrow",
    )
    df.to_parquet(cache, index=False)
    return df


def load_articles(raw_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(_require(raw_dir / "articles.csv"), dtype={"article_id": "int64"})
    text_cols = [c for c in ARTICLE_TEXT_COLUMNS if c in df.columns]
    return df.assign(**{c: df[c].fillna("").astype(str) for c in text_cols})


def load_customers(raw_dir: Path) -> pd.DataFrame:
    return pd.read_csv(_require(raw_dir / "customers.csv"), dtype={"customer_id": "string"})


def image_path(image_dir: Path, article_id: int) -> Path:
    """Kaggle layout: images/010/0108775015.jpg (first 3 digits of the 10-digit id)."""
    padded = f"{article_id:010d}"
    return image_dir / padded[:3] / f"{padded}.jpg"
