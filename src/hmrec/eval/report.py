"""Markdown tables from evaluation results."""
from hmrec.eval.evaluate import GROUPS


def _fmt(value) -> str:
    return f"{value:.4f}" if isinstance(value, float) else str(value)


def results_table(results: list[dict], k: int = 12) -> str:
    overall_cols = [f"P@{k}", f"R@{k}", f"NDCG@{k}", f"Coverage@{k}"]
    lines = ["## Overall", "", "| Model | " + " | ".join(overall_cols) + " |",
             "|---" * (len(overall_cols) + 1) + "|"]
    for r in results:
        lines.append(f"| {r['model']} | " + " | ".join(_fmt(r['overall'][c]) for c in overall_cols) + " |")

    lines += ["", f"## Recall@{k} / NDCG@{k} by item group", "",
              "| Model | " + " | ".join(f"{g} R | {g} NDCG" for g in GROUPS) + " |",
              "|---" * (2 * len(GROUPS) + 1) + "|"]
    for r in results:
        cells = []
        for g in GROUPS:
            cells += [_fmt(r[g].get(f"R@{k}", "-")), _fmt(r[g].get(f"NDCG@{k}", "-"))]
        lines.append(f"| {r['model']} | " + " | ".join(cells) + " |")

    lines += ["", f"## Share of recommended slots (top-{k}) by item group", "",
              "| Model | " + " | ".join(GROUPS) + " |", "|---" * (len(GROUPS) + 1) + "|"]
    for r in results:
        lines.append(f"| {r['model']} | " + " | ".join(_fmt(r['rec_share'][g]) for g in GROUPS) + " |")
    return "\n".join(lines) + "\n"
