"""Bootstrap confidence intervals and paired tests against LightGCN for one result tag.

    python scripts/significance.py active
Reads results/per_user/<tag>/*.npz, writes results/significance_<tag>.json.
"""
import json
import sys

import numpy as np

from hmrec.config import RESULTS_DIR
from hmrec.eval.significance import bootstrap_ci, paired_bootstrap

REFERENCE = "lightgcn"
METRICS = (("overall", "NDCG@12"), ("cold", "R@12"), ("long_tail", "R@12"))


def load(tag: str) -> dict[str, dict[str, np.ndarray]]:
    folder = RESULTS_DIR / "per_user" / tag
    if not folder.exists():
        sys.exit(f"no per-user results in {folder}; run scripts/run_experiments.py --tag {tag}")
    return {path.stem: dict(np.load(path)) for path in sorted(folder.glob("*.npz"))}


def compare(models: dict, group: str, metric: str) -> dict:
    key = f"{group}/{metric}"
    out = {}
    reference = models.get(REFERENCE, {}).get(key)
    for name, arrays in models.items():
        if key not in arrays:
            continue
        mean, low, high = bootstrap_ci(arrays[key])
        row = {"mean": mean, "low": low, "high": high}
        if reference is not None and name != REFERENCE:
            diff, d_low, d_high, p = paired_bootstrap(arrays[key], reference)
            row.update(diff=diff, diff_low=d_low, diff_high=d_high, p=p)
        out[name] = row
    return out


def main(tag: str) -> None:
    models = load(tag)
    result = {f"{g}/{m}": compare(models, g, m) for g, m in METRICS}
    path = RESULTS_DIR / f"significance_{tag}.json"
    path.write_text(json.dumps(result, indent=2))
    for name, row in result["overall/NDCG@12"].items():
        extra = f"  diff {row['diff']:+.4f} p={row['p']:.3f}" if "p" in row else ""
        print(f"{name:16s} NDCG@12 {row['mean']:.4f} [{row['low']:.4f}, {row['high']:.4f}]{extra}")
    print(f"wrote {path}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "active")
