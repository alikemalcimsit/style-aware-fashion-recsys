"""Build the time-based val/test splits and the data-analysis outputs."""
import json
import logging

from hmrec.config import PROCESSED_DIR, RAW_DIR, RESULTS_DIR, DataConfig
from hmrec.data import analysis
from hmrec.data.io import load_articles, load_customers, load_transactions
from hmrec.data.split import make_splits
from hmrec.data.store import save_split

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")


def main() -> None:
    cfg = DataConfig()
    tx = load_transactions(RAW_DIR)
    articles, customers = load_articles(RAW_DIR), load_customers(RAW_DIR)
    logging.info("loaded %d transactions", len(tx))

    fig_dir = RESULTS_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    summary = {"dataset": analysis.dataset_summary(tx, articles, customers)}
    new_share = analysis.weekly_new_item_share(tx)
    summary["dataset"]["mean_weekly_new_item_share"] = float(new_share.mean())
    analysis.plot_long_tail(tx, fig_dir / "long_tail.png")
    analysis.plot_new_items(new_share, fig_dir / "new_items.png")
    analysis.plot_product_groups(tx, articles, fig_dir / "product_groups.png")

    splits = make_splits(tx, cfg)
    for name, split in splits.items():
        save_split(split, PROCESSED_DIR)
        summary[name] = analysis.split_summary(split)
        logging.info("%s: %s", name, summary[name])
    summary["config"] = cfg.__dict__
    (RESULTS_DIR / "data_summary.json").write_text(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
