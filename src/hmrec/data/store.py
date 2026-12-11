"""Saving and loading prepared splits."""
import json
from pathlib import Path

import pandas as pd

from hmrec.data.split import Split

_TABLES = ("train", "target", "items", "users")


def save_split(split: Split, root: Path) -> Path:
    out = root / split.name
    out.mkdir(parents=True, exist_ok=True)
    for table in _TABLES:
        getattr(split, table).to_parquet(out / f"{table}.parquet", index=False)
    meta = {"train_start": str(split.train_start), "target_start": str(split.target_start)}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return out


def load_split(root: Path, name: str) -> Split:
    folder = root / name
    if not (folder / "meta.json").exists():
        raise FileNotFoundError(f"No prepared split in {folder}. Run scripts/prepare_data.py")
    meta = json.loads((folder / "meta.json").read_text())
    tables = {t: pd.read_parquet(folder / f"{t}.parquet") for t in _TABLES}
    return Split(
        name=name,
        train_start=pd.Timestamp(meta["train_start"]),
        target_start=pd.Timestamp(meta["target_start"]),
        **tables,
    )
