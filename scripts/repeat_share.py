"""How often a customer's next-week purchase is an article they already bought in training.

    python scripts/repeat_share.py catalog
Writes results/repeat_share_<setting>.json.
"""
import json
import sys

from hmrec.config import PROCESSED_DIR, RESULTS_DIR
from hmrec.data.store import load_split


def repeat_share(split) -> dict:
    bought = set(zip(split.train["user"], split.train["item"]))
    pairs = list(zip(split.target["user"], split.target["item"]))
    repeats = sum(pair in bought for pair in pairs)
    users_with_repeat = len({u for u, i in pairs if (u, i) in bought})
    return {"target_pairs": len(pairs), "repeat_pairs": repeats,
            "repeat_share": repeats / len(pairs),
            "users": int(split.target["user"].nunique()), "users_with_repeat": users_with_repeat}


if __name__ == "__main__":
    setting = sys.argv[1] if len(sys.argv) > 1 else "catalog"
    result = repeat_share(load_split(PROCESSED_DIR, f"test_{setting}"))
    (RESULTS_DIR / f"repeat_share_{setting}.json").write_text(json.dumps(result, indent=2))
    print(result)
