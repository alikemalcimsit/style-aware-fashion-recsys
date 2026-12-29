"""Numbers and tables of the final report, generated from results/ (never typed by hand).

    python report/make_final.py
Writes report/generated/final_macros.tex and final_*.tex. In the text a number is used as
\\res{setting}{model}{metric}, e.g. \\res{catalog}{hybrid}{ndcg}; an unknown name stops
LaTeX with an error instead of printing nothing.
"""
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "report" / "generated"
K = 12
SEEDS = ("catalog", "catalog_seed1", "catalog_seed2")   # seed 42 is the main catalog run
# the intermediate-report runs used the "observed" candidate set
OBSERVED_TAGS = ("idonly", "mm", "ablation")
SETTINGS = ("observed", "active", "catalog")
ORDER = ("pop", "itemknn", "clipknn", "lightgcn", "mm-both", "mm-text", "mm-both-nodrop", "hybrid",
         "repurchase", "hybrid-rep")
NAMES = {
    "pop": "Popularity", "itemknn": "ItemKNN", "clipknn": "CLIP-KNN",
    "lightgcn": "LightGCN", "mm-both": "MM-LightGCN", "mm-text": "\\quad text only",
    "mm-both-nodrop": "\\quad no cold simulation", "hybrid": "Hybrid (ours)",
    "repurchase": "Repurchase + Popular", "hybrid-rep": "Hybrid on Repurchase (ours)",
}


def pct(x: float, digits: int = 2) -> str:
    return f"{100 * x:.{digits}f}"


def read(tag: str) -> dict[str, dict]:
    path = RESULTS / f"metrics_{tag}.json"
    if not path.exists():
        return {}
    rows = json.loads(path.read_text())["results"]
    return {r.get("key") or r["model"]: r for r in rows}


def runs(setting: str) -> dict[str, dict]:
    if setting != "observed":
        return {**read(setting), **read(f"repurchase_{setting}")}
    merged = {}
    for tag in OBSERVED_TAGS:
        merged.update(read(tag))
    return merged


def metrics(r: dict) -> dict[str, str]:
    out = {
        "ndcg": pct(r["overall"][f"NDCG@{K}"]), "recall": pct(r["overall"][f"R@{K}"]),
        "cov": pct(r["overall"][f"Coverage@{K}"], 1),
        "coldR": pct(r["cold"].get(f"R@{K}", 0.0)), "coldNdcg": pct(r["cold"].get(f"NDCG@{K}", 0.0)),
        "ltR": pct(r["long_tail"].get(f"R@{K}", 0.0)), "warmR": pct(r["warm"].get(f"R@{K}", 0.0)),
        "shareCold": pct(r["rec_share"]["cold"], 1), "shareLt": pct(r["rec_share"]["long_tail"], 1),
        "shareWarm": pct(r["rec_share"]["warm"], 1),
        "coldUsers": f"{r['cold']['users']:,}".replace(",", "{,}"),
    }
    if r.get("best_epoch"):
        out["epoch"] = str(r["best_epoch"])
    if "half_life_days" in r:
        out["halfLife"] = str(r["half_life_days"])
    if "cold_slots" in r:
        out["slots"] = str(r["cold_slots"])
    return out


def curve_metrics(r: dict) -> dict[str, dict[str, str]]:
    """Hybrid with each number of cold slots, on test and (for the selection) on val."""
    loss = lambda c, curve: f"{100 * (1 - c['NDCG@12'] / curve[0]['NDCG@12']):.1f}"
    out = {}
    for test_c, val_c in zip(r["test_curve"], r["val_curve"]):
        out[f"curve{test_c['slots']}"] = {
            "ndcg": pct(test_c["NDCG@12"]), "coldR": pct(test_c["cold_R@12"]),
            "loss": loss(test_c, r["test_curve"]), "valLoss": loss(val_c, r["val_curve"])}
    return out


def category_metrics() -> dict[str, dict[str, str]]:
    path = RESULTS / "category_share_catalog.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    out = {}
    for source, shares in data.items():
        for group, short in (("Swimwear", "swim"), ("Underwear", "under")):
            out.setdefault(source.replace("_", ""), {})[short] = pct(shares.get(group, 0.0), 1)
    return out


def significance(setting: str) -> dict[str, dict[str, str]]:
    path = RESULTS / f"significance_{setting}.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    out = {}
    for metric, short in (("overall/NDCG@12", "ndcg"), ("cold/R@12", "coldR")):
        for key, row in data[metric].items():
            entry = out.setdefault(key, {})
            entry[f"{short}Lo"], entry[f"{short}Hi"] = pct(row["low"]), pct(row["high"])
            if "p" in row:
                entry[f"{short}P"] = "<0.001" if row["p"] < 0.001 else f"{row['p']:.3f}"
                entry[f"{short}Diff"] = pct(row["diff"])
    return out


def seed_metrics() -> dict[str, dict[str, str]]:
    per_key: dict[str, dict[str, list[float]]] = {}
    for tag in SEEDS:
        for key, r in read(tag).items():
            if key not in ("lightgcn", "hybrid", "mm-both"):
                continue
            entry = per_key.setdefault(key, {"ndcg": [], "coldR": []})
            entry["ndcg"].append(r["overall"][f"NDCG@{K}"])
            entry["coldR"].append(r["cold"].get(f"R@{K}", 0.0))
            entry.setdefault("slots", []).append(r.get("cold_slots", 0))
    out = {}
    for key, values in per_key.items():
        n = len(values["ndcg"])
        sd = lambda v: statistics.stdev(v) if len(v) > 1 else 0.0
        out[key] = {"n": str(n),
                    "ndcgMean": pct(statistics.mean(values["ndcg"])), "ndcgSd": pct(sd(values["ndcg"])),
                    "coldMean": pct(statistics.mean(values["coldR"])), "coldSd": pct(sd(values["coldR"])),
                    "slots": ", ".join(str(s) for s in values["slots"])}
    return out


def data_metrics() -> dict[str, dict[str, str]]:
    out = {}
    for setting in ("active", "catalog"):
        path = RESULTS / f"data_summary_{setting}.json"
        if path.exists():
            test = json.loads(path.read_text())["test"]
            out[setting] = {"items": f"{test['items']:,}".replace(",", "{,}"),
                            "coldCands": f"{test['cold_items_in_target']:,}".replace(",", "{,}")}
    summary = json.loads((RESULTS / "data_summary.json").read_text())["test"]
    out["observed"] = {"items": f"{summary['items']:,}".replace(",", "{,}"),
                       "coldCands": f"{summary['cold_items_in_target']:,}".replace(",", "{,}")}
    return out


def cold_hit_users(setting: str) -> dict[str, dict[str, str]]:
    """Number of customers with at least one cold hit: cold recall rests on few customers."""
    import numpy as np
    paths = [p for tag in (setting, f"repurchase_{setting}")
             for p in sorted((RESULTS / "per_user" / tag).glob("*.npz"))]
    out = {}
    for path in paths:
        arrays = np.load(path)
        if "cold/R@12" in arrays:
            out[path.stem] = {"coldHitUsers": str(int((arrays["cold/R@12"] > 0).sum()))}
    return out


def hybrid_vs(setting: str) -> dict[str, dict[str, str]]:
    """Paired test of the hybrid against the other cold-capable models on cold recall."""
    import sys
    import numpy as np
    sys.path.insert(0, str(ROOT / "src"))
    from hmrec.eval.significance import paired_bootstrap
    folder = RESULTS / "per_user" / setting
    if not (folder / "hybrid.npz").exists():
        return {}
    hybrid = np.load(folder / "hybrid.npz")["cold/R@12"]
    out = {}
    for key in ("clipknn", "mm-both", "mm-text"):
        path = folder / f"{key}.npz"
        if path.exists():
            diff, low, high, p = paired_bootstrap(hybrid, np.load(path)["cold/R@12"])
            out[f"vs{key.replace('-', '')}"] = {
                "diff": pct(diff), "lo": pct(low), "hi": pct(high),
                "p": "<0.001" if p < 0.001 else f"{p:.3f}"}
    return out


def repurchase_tests(setting: str) -> dict[str, str]:
    """Paired NDCG@12 tests: repurchase vs LightGCN, and the cost of the hybrid's cold slots."""
    import sys
    import numpy as np
    sys.path.insert(0, str(ROOT / "src"))
    from hmrec.eval.significance import paired_bootstrap
    base, rep = RESULTS / "per_user" / setting, RESULTS / "per_user" / f"repurchase_{setting}"
    paths = {"lg": base / "lightgcn.npz", "rep": rep / "repurchase.npz", "hyb": rep / "hybrid-rep.npz"}
    if not all(p.exists() for p in paths.values()):
        return {}
    ndcg = {k: np.load(p)["overall/NDCG@12"] for k, p in paths.items()}
    out = {}
    for name, (a, b) in {"repVsLg": ("rep", "lg"), "hybVsRep": ("hyb", "rep")}.items():
        diff, low, high, pv = paired_bootstrap(ndcg[a], ndcg[b])
        out.update({f"{name}Diff": pct(diff), f"{name}Lo": pct(low), f"{name}Hi": pct(high),
                    f"{name}P": "<0.001" if pv < 0.001 else f"{pv:.3f}"})
    return out


def collect() -> dict[tuple[str, str], dict[str, str]]:
    values: dict[tuple[str, str], dict[str, str]] = {}
    for setting in SETTINGS:
        for key, r in runs(setting).items():
            values[(setting, key)] = metrics(r)
            if "test_curve" in r:
                for name, m in curve_metrics(r).items():
                    values[(setting, name)] = m
        for key, m in significance(setting).items():
            values.setdefault((setting, key), {}).update(m)
        for key, m in hybrid_vs(setting).items():
            values[(setting, f"hybrid{key}")] = m
        if setting != "observed" and (tests := repurchase_tests(setting)):
            values[(setting, "reptests")] = tests
        for key, m in cold_hit_users(setting).items():
            values.setdefault((setting, key), {}).update(m)
    for key, m in seed_metrics().items():
        values[("seeds", key)] = m
    for source, m in category_metrics().items():
        values[("category", source)] = m
    path = RESULTS / "repeat_share_catalog.json"
    if path.exists():
        rep = json.loads(path.read_text())
        values[("catalog", "repeat")] = {
            "share": pct(rep["repeat_share"], 1), "users": f"{rep['users_with_repeat']:,}".replace(",", "{,}"),
            "userShare": pct(rep["users_with_repeat"] / rep["users"], 1)}
    for setting, m in data_metrics().items():
        values[(setting, "data")] = m
    return values


def macros(values: dict) -> str:
    lines = [r"\makeatletter",
             r"\newcommand{\res}[3]{\ifcsname res@#1@#2@#3\endcsname\csname res@#1@#2@#3\endcsname"
             r"\else\errmessage{no result #1/#2/#3}\fi}"]
    for (setting, key), m in sorted(values.items()):
        for metric, value in sorted(m.items()):
            lines.append(rf"\expandafter\def\csname res@{setting}@{key}@{metric}\endcsname{{{value}}}")
    lines.append(r"\makeatother")
    return "\n".join(lines) + "\n"


def bold_best(cells: list[str]) -> list[str]:
    numbers = [float(c) if c not in ("--", "") else float("-inf") for c in cells]
    best = max(numbers)
    return [f"\\textbf{{{c}}}" if n == best and n > 0 else c for c, n in zip(cells, numbers)]


def main_table(values: dict) -> str:
    """Both candidate settings side by side: accuracy, cold recall, cold share."""
    cols = [(s, m) for s in ("active", "catalog") for m in ("ndcg", "coldR", "shareCold")]
    keys = [k for k in ORDER if (cols[0][0], k) in values or (cols[3][0], k) in values]
    grid = {c: bold_best([values.get((c[0], k), {}).get(c[1], "--") for k in keys])
            for c in cols if c[1] != "shareCold"}
    rows = []
    for i, k in enumerate(keys):
        cells = [grid[c][i] if c in grid else values.get((c[0], k), {}).get(c[1], "--") for c in cols]
        name = NAMES[k]
        if k in ("hybrid", "hybrid-rep"):
            name += f" ({values[('active', k)]['slots']}/{values[('catalog', k)]['slots']} slots)"
        rows.append(f"{name} & " + " & ".join(cells) + r" \\")
        if k in ("lightgcn", "mm-both-nodrop", "hybrid"):
            rows.append(r"\midrule")
    return (r"\begin{tabular}{@{}lrrrrrr@{}}" "\n\\toprule\n"
            r" & \multicolumn{3}{c}{Items sold that week} & \multicolumn{3}{c}{Whole catalog} \\"
            "\n\\cmidrule(lr){2-4}\\cmidrule(l){5-7}\n"
            r"Model & NDCG & Cold R & Cold sh. & NDCG & Cold R & Cold sh. \\" "\n\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def setting_table(values: dict) -> str:
    """How the candidate set changes the picture for the content-based models."""
    rows = []
    for k in ("clipknn", "mm-both", "mm-both-nodrop"):
        cells = []
        for s in SETTINGS:
            m = values.get((s, k), {})
            cells += [m.get("ndcg", "--"), m.get("coldR", "--"), m.get("shareCold", "--")]
        rows.append(f"{NAMES[k].replace(chr(92) + 'quad ', 'MM, ')} & " + " & ".join(cells) + r" \\")
    head = " & ".join(rf"\multicolumn{{3}}{{c}}{{{s.capitalize()}}}" for s in SETTINGS)
    return (r"\begin{tabular}{@{}lrrrrrrrrr@{}}" "\n\\toprule\n & " + head + r" \\"
            "\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(l){8-10}\n"
            r" & NDCG & Cold R & Sh. & NDCG & Cold R & Sh. & NDCG & Cold R & Sh. \\" "\n\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def seed_table(values: dict) -> str:
    rows = []
    for k in ("lightgcn", "hybrid", "mm-both"):
        m = values.get(("seeds", k))
        if m:
            rows.append(f"{NAMES[k]} & {m['n']} & {m['ndcgMean']} $\\pm$ {m['ndcgSd']} & "
                        f"{m['coldMean']} $\\pm$ {m['coldSd']} \\\\")
    return (r"\begin{tabular}{@{}lrrr@{}}" "\n\\toprule\n"
            r"Model & Runs & NDCG@12 & Cold R@12 \\" "\n\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def main() -> None:
    values = collect()
    OUT.mkdir(exist_ok=True)
    (OUT / "final_macros.tex").write_text(macros(values))
    (OUT / "final_main.tex").write_text(main_table(values))
    (OUT / "final_settings.tex").write_text(setting_table(values))
    (OUT / "final_seeds.tex").write_text(seed_table(values))
    print(f"wrote macros for {len(values)} (setting, model) pairs")


if __name__ == "__main__":
    main()
