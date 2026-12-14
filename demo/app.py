"""Interactive demo: purchase history, explained recommendations, like/dislike feedback.

Run:  streamlit run demo/app.py
Needs: data/processed/test, data/processed/clip_features.parquet,
       results/checkpoints/<model>.npz (written by scripts/run_experiments.py)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "demo")]

from feedback import rank, reason, rocchio_update  # noqa: E402
from hmrec.config import IMAGE_DIR, PROCESSED_DIR, RAW_DIR, RESULTS_DIR  # noqa: E402
from hmrec.data.io import image_path, load_articles  # noqa: E402
from hmrec.data.store import load_split  # noqa: E402
from hmrec.features.clip_features import features_for_items  # noqa: E402

K = 12
MODEL_FILES = {"MM-LightGCN": "mm-both", "LightGCN": "lightgcn"}


@st.cache_resource
def load_everything(model_key: str):
    split = load_split(PROCESSED_DIR, "test")
    ckpt = np.load(RESULTS_DIR / "checkpoints" / f"{model_key}.npz")
    clip = features_for_items(pd.read_parquet(PROCESSED_DIR / "clip_features.parquet"),
                              split.items["article_id"].to_numpy(), "image")
    articles = load_articles(RAW_DIR).set_index("article_id")
    return split, ckpt["users"], ckpt["items"], clip, articles


def describe(articles: pd.DataFrame, article_id: int) -> str:
    row = articles.loc[article_id]
    return f"{row['colour_group_name'].lower()} {row['product_type_name'].lower()}"


def show_image(path: Path) -> None:
    """Show a product photo; a missing or unreadable file shows a placeholder instead."""
    try:
        st.image(Image.open(path), width="stretch")
    except (FileNotFoundError, UnidentifiedImageError, OSError):
        st.markdown("*(no photo)*")


def show_items(items: list[int], split, articles, captions: list[str], key: str,
               with_buttons: bool = False) -> None:
    cols = st.columns(6)
    for n, (item, caption) in enumerate(zip(items, captions)):
        aid = int(split.items.at[item, "article_id"])
        with cols[n % 6]:
            show_image(image_path(IMAGE_DIR, aid))
            st.caption(f"**{articles.at[aid, 'prod_name']}**  \n{caption}")
            if with_buttons:
                left, right = st.columns(2)
                if left.button("👍", key=f"{key}-like-{item}"):
                    st.session_state.liked = st.session_state.liked + [item]
                    st.rerun()
                if right.button("👎", key=f"{key}-dislike-{item}"):
                    st.session_state.disliked = st.session_state.disliked + [item]
                    st.rerun()


def main() -> None:
    st.set_page_config(page_title="Style-aware fashion recommendation", layout="wide")
    st.title("Style-aware fashion recommendation")
    model_name = st.sidebar.selectbox("Model", list(MODEL_FILES))
    try:
        split, user_vecs, item_vecs, clip, articles = load_everything(MODEL_FILES[model_name])
    except FileNotFoundError as err:
        st.error(f"Missing file: {err}. Run the data and experiment scripts first.")
        return

    demo_users = split.target["user"].drop_duplicates().head(200).tolist()
    user = st.sidebar.selectbox("Customer", demo_users,
                                format_func=lambda u: split.users.at[u, "customer_id"][:12])
    if st.session_state.get("user") != user:
        st.session_state.update(user=user, liked=[], disliked=[])
    if st.sidebar.button("Reset feedback"):
        st.session_state.update(liked=[], disliked=[])

    history = (split.train[split.train["user"] == user]
               .sort_values("t_dat", ascending=False)["item"].drop_duplicates().tolist())
    st.subheader(f"Purchase history ({len(history)} items, latest first)")
    show_items(history[:12], split, articles, [""] * 12, "hist")

    feedback_vecs = np.asarray(item_vecs)
    user_vec = rocchio_update(user_vecs[user], feedback_vecs,
                              st.session_state.liked, st.session_state.disliked)
    seen = set(st.session_state.liked) | set(st.session_state.disliked)
    recs = rank(user_vec, feedback_vecs, K, exclude=seen)
    groups = split.items["group"].to_numpy()
    say = lambda i: describe(articles, int(split.items.at[i, "article_id"]))
    reasons = [reason(i, history, clip, groups[i], say) for i in recs]
    st.subheader(f"Recommended for you — {len(st.session_state.liked)} likes, "
                 f"{len(st.session_state.disliked)} dislikes applied")
    show_items(recs, split, articles, reasons, "rec", with_buttons=True)

    bought_next = set(split.target.loc[split.target["user"] == user, "item"])
    hits = bought_next & set(recs)
    st.sidebar.markdown(f"**Actually bought next week:** {len(bought_next)} items  \n"
                        f"**Hits in this list:** {len(hits)}")


if __name__ == "__main__":
    main()
