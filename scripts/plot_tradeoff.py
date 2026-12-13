"""Figure: overall NDCG@12 vs. cold-item recall for every model, per candidate setting.

    python scripts/plot_tradeoff.py active catalog
"""
import json
import sys

import matplotlib.pyplot as plt

from hmrec.config import RESULTS_DIR

TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
# fixed categorical order, one entity = one color, plus a marker shape per entity
SERIES = {
    "hybrid": ("Hybrid (LightGCN + CLIP slots)", "#257de0", "o"),
    "mm-both": ("MM-LightGCN (image+text)", "#f47230", "s"),
    "mm-text": ("MM-LightGCN (text)", "#00b894", "D"),
    "mm-both-nodrop": ("MM-LightGCN (no cold sim.)", "#f2a600", "v"),
    "clipknn": ("CLIP-KNN", "#ee7fac", "^"),
}
TITLES = {"active": "(a) Items sold that week", "catalog": "(b) Whole catalog"}


def load(tag: str) -> dict[str, dict]:
    rows = json.loads((RESULTS_DIR / f"metrics_{tag}.json").read_text())["results"]
    return {r["key"]: r for r in rows}


def panel(ax, tag: str) -> None:
    rows = load(tag)
    curve = rows["hybrid"]["test_curve"]
    label, color, marker = SERIES["hybrid"]
    xs = [100 * c["cold_R@12"] for c in curve]
    ys = [100 * c["NDCG@12"] for c in curve]
    ax.plot(xs, ys, color=color, lw=2, marker=marker, ms=6, label=label,
            markeredgecolor="white", markeredgewidth=1.2, zorder=3)
    for c, x, y in zip(curve, xs, ys):
        is_base = c["slots"] == 0
        name = "LightGCN (0 cold slots)" if is_base else str(c["slots"])
        ax.annotate(name, (x, y), textcoords="offset points",
                    xytext=(2, 7) if is_base else (0, -12), ha="left" if is_base else "center",
                    fontsize=7, color=MUTED)
    for key, (label, color, marker) in SERIES.items():
        if key == "hybrid" or key not in rows:
            continue
        r = rows[key]
        ax.plot(100 * r["cold"]["R@12"], 100 * r["overall"]["NDCG@12"], linestyle="none",
                marker=marker, ms=8, color=color, markeredgecolor="white",
                markeredgewidth=1.2, label=label, zorder=4)
    ax.set_title(TITLES.get(tag, tag), fontsize=9, color=TEXT, loc="left", pad=12)
    ax.set_xlabel("Cold-item Recall@12 (%)", fontsize=8, color=MUTED)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(labelsize=7, colors=MUTED)


def main(tags: list[str]) -> None:
    fig, axes = plt.subplots(1, len(tags), figsize=(3.6 * len(tags), 3.0), sharey=True)
    axes = [axes] if len(tags) == 1 else list(axes)
    for ax, tag in zip(axes, tags):
        panel(ax, tag)
    axes[0].set_ylabel("Overall NDCG@12 (%)", fontsize=8, color=MUTED)
    low, high = axes[0].get_ylim()
    axes[0].set_ylim(0, high + 0.15)  # start at zero; room for the labels
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    out = RESULTS_DIR / "figures" / "tradeoff.png"
    fig.savefig(out, dpi=220)
    print(f"wrote {out}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["active", "catalog"])
