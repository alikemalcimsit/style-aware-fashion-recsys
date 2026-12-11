"""Write LaTeX macros with dataset statistics from results/data_summary.json."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def fmt_int(x: int) -> str:
    return f"{x:,}".replace(",", "{,}")


def main() -> None:
    d = json.loads((ROOT / "results" / "data_summary.json").read_text())
    ds, val, test = d["dataset"], d["val"], d["test"]
    macros = {
        "NTransactions": fmt_int(ds["transactions"]),
        "NCustomers": fmt_int(ds["customers_with_purchase"]),
        "NArticles": fmt_int(ds["articles_total"]),
        "MedianUserPurchases": f"{ds['median_purchases_per_user']:.0f}",
        "MedianItemSales": f"{ds['median_sales_per_item']:.0f}",
        "TopOnePctShare": f"{100 * ds['top1pct_items_share_of_sales']:.1f}",
        "OnlineShare": f"{100 * ds['online_share']:.0f}",
        "NewItemShare": f"{100 * ds['mean_weekly_new_item_share']:.1f}",
    }
    for name, s in (("Val", val), ("Test", test)):
        groups = s["target_share_by_group"]
        macros |= {
            f"{name}TrainStart": s["train_start"], f"{name}TargetStart": s["target_start"],
            f"{name}Users": fmt_int(s["users"]), f"{name}Items": fmt_int(s["items"]),
            f"{name}TrainRows": fmt_int(s["train_interactions"]),
            f"{name}Pairs": fmt_int(s["unique_train_pairs"]),
            f"{name}TargetUsers": fmt_int(s["target_users"]),
            f"{name}TargetPairs": fmt_int(s["target_pairs"]),
            f"{name}ColdItems": fmt_int(s["cold_items_in_target"]),
            f"{name}ColdShare": f"{100 * groups.get('cold', 0):.1f}",
            f"{name}TailShare": f"{100 * groups.get('long_tail', 0):.1f}",
            f"{name}WarmShare": f"{100 * groups.get('warm', 0):.1f}",
            f"{name}Repeat": f"{100 * s['repeat_purchase_rate']:.1f}",
            f"{name}Density": f"{100 * s['density']:.3f}",
        }
    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
    out = ROOT / "report" / "generated"
    out.mkdir(exist_ok=True)
    (out / "data_macros.tex").write_text("\n".join(lines) + "\n")
    print(f"wrote {len(lines)} macros")


if __name__ == "__main__":
    main()
