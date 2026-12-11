"""Turn results/*.json into LaTeX tables for the report (numbers are never typed by hand)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "report" / "generated"
K = 12


def load(tags: list[str]) -> list[dict]:
    rows = []
    for tag in tags:
        path = RESULTS / f"metrics_{tag}.json"
        if path.exists():
            rows += json.loads(path.read_text())["results"]
    return rows


def pct(x: float) -> str:
    return f"{100 * x:.2f}"


def best_marks(values: list[float]) -> list[str]:
    best = max(values)
    return [f"\\textbf{{{pct(v)}}}" if v == best and v > 0 else pct(v) for v in values]


def overall_table(rows: list[dict]) -> str:
    cols = [f"P@{K}", f"R@{K}", f"NDCG@{K}", "R@20", "NDCG@20", f"Coverage@{K}"]
    marked = {c: best_marks([r["overall"][c] for r in rows]) for c in cols}
    body = "\n".join(
        f"{r['model']} & " + " & ".join(marked[c][i] for c in cols) + r" \\"
        for i, r in enumerate(rows))
    head = " & ".join(c.replace("Coverage", "Cov.") for c in cols)
    return (r"\begin{tabular}{@{}l" + "r" * len(cols) + "@{}}\n\\toprule\nModel & " + head
            + r" \\" + "\n\\midrule\n" + body + "\n\\bottomrule\n\\end{tabular}\n")


def group_table(rows: list[dict]) -> str:
    groups = [("warm", "Warm"), ("long_tail", "Long-tail"), ("cold", "Cold")]
    cells = {}
    for g, _ in groups:
        for m in (f"R@{K}", f"NDCG@{K}"):
            cells[(g, m)] = best_marks([r[g].get(m, 0.0) for r in rows])
    body = "\n".join(
        f"{r['model']} & " + " & ".join(cells[(g, m)][i] for g, _ in groups
                                         for m in (f"R@{K}", f"NDCG@{K}")) + r" \\"
        for i, r in enumerate(rows))
    users = " & ".join(f"\\multicolumn{{2}}{{c}}{{{label} (n={rows[0][g]['users']:,})}}"
                       for g, label in groups)
    sub = " & ".join(["R", "NDCG"] * 3)
    return (r"\begin{tabular}{@{}lrrrrrr@{}}" + "\n\\toprule\n & " + users + r" \\"
            + "\n & " + sub + r" \\" + "\n\\midrule\n" + body + "\n\\bottomrule\n\\end{tabular}\n")


def share_table(rows: list[dict]) -> str:
    body = "\n".join(
        f"{r['model']} & " + " & ".join(pct(r["rec_share"][g]) for g in ("warm", "long_tail", "cold"))
        + r" \\" for r in rows)
    return (r"\begin{tabular}{@{}lrrr@{}}" + "\n\\toprule\nModel & Warm & Long-tail & Cold"
            + r" \\" + "\n\\midrule\n" + body + "\n\\bottomrule\n\\end{tabular}\n")


def macro(name: str, value: str) -> str:
    return f"\\newcommand{{\\{name}}}{{{value}}}\n"


def result_macros(rows: list[dict]) -> str:
    """Numbers quoted in the text, taken from the same result files as the tables."""
    by = {r["model"]: r for r in rows}
    out = ""
    for key, model in (("Pop", "Popularity"), ("Knn", "ItemKNN"), ("Gcn", "LightGCN"),
                       ("Clip", "CLIP-KNN (text)")):
        if model not in by:
            continue
        r = by[model]
        out += macro(f"{key}Ndcg", pct(r["overall"][f"NDCG@{K}"]))
        out += macro(f"{key}Recall", pct(r["overall"][f"R@{K}"]))
        out += macro(f"{key}Cov", pct(r["overall"][f"Coverage@{K}"]))
        for g in ("warm", "long_tail", "cold"):
            tag = g.replace("_", "").capitalize()
            out += macro(f"{key}Share{tag}", f"{100 * r['rec_share'][g]:.1f}")
            out += macro(f"{key}Recall{tag}", pct(r[g][f"R@{K}"]))
    if "LightGCN" in by:
        gcn = by["LightGCN"]
        vals = [h["val"] for h in gcn["val_history"] if "val" in h]
        out += macro("GcnBestEpoch", str(gcn["best_epoch"]))
        out += macro("GcnBestVal", pct(max(vals)))
        best_base = max(by[m]["overall"][f"NDCG@{K}"] for m in ("Popularity", "ItemKNN") if m in by)
        gain = 100 * (gcn["overall"][f"NDCG@{K}"] / best_base - 1)
        out += macro("GcnGain", f"{gain:.0f}")
        out += macro("ColdUsers", f"{gcn['cold']['users']:,}".replace(",", "{,}"))
    sweep = RESULTS / "lr_sweep_id.json"
    if sweep.exists():
        curves = json.loads(sweep.read_text())
        out += macro("SweepLowLr", pct(curves["0.005"][-1]))
        out += macro("SweepHighLr", pct(curves["0.02"][-1]))
    return out


def main(tags: list[str]) -> None:
    rows = load(tags)
    if not rows:
        sys.exit(f"no results for tags {tags}")
    OUT.mkdir(exist_ok=True)
    (OUT / "overall.tex").write_text(overall_table(rows))
    (OUT / "groups.tex").write_text(group_table(rows))
    (OUT / "share.tex").write_text(share_table(rows))
    (OUT / "result_macros.tex").write_text(result_macros(rows))
    print(f"wrote tables for {len(rows)} models")


if __name__ == "__main__":
    main(sys.argv[1:] or ["main"])
