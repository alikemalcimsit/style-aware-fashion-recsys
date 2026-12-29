"""Interactive demo (Turkish UI): purchase history, explained recommendations, feedback.

Run:  streamlit run demo/app.py
Needs: data/processed/test_catalog, data/processed/clip_features.parquet,
       results/checkpoints/<model>_catalog.npz (written by scripts/run_experiments.py)

All models rank the whole catalog (105k articles), the strictest setting of the report.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "demo")]

from feedback import ALPHA, BETA, hybrid_rank, rank, reason, rocchio_update, slot_merge  # noqa: E402
from hmrec.config import IMAGE_DIR, PROCESSED_DIR, RAW_DIR, RESULTS_DIR  # noqa: E402
from hmrec.data.io import image_path, load_articles  # noqa: E402
from hmrec.data.split import COLD  # noqa: E402
from hmrec.data.store import load_split  # noqa: E402
from hmrec.features.clip_features import features_for_items  # noqa: E402
from hmrec.models.baselines import RepurchasePopular  # noqa: E402

K = 12
SPLIT = "test_catalog"
IMAGE_DIM = 512                  # "both" features = [image | text]
DEFAULT_COLD_SLOTS = 1           # chosen on the validation split (see the report)
MAX_COLD_SLOTS = 4
DEMO_USERS = 300
HALF_LIFE_DAYS = 7               # chosen on the validation split (see the report)
FEEDBACK_WEIGHT = 0.5            # how far likes/dislikes move the repurchase list
BEST = "En iyi: Tekrar alım + yeni ürün yerleri"
HYBRID = "Melez: LightGCN + yeni ürün yerleri"
MODELS = {  # label -> LightGCN checkpoint (None: no trained vectors needed)
    BEST: None,
    HYBRID: "lightgcn",
    "LightGCN (sadece satın alma grafiği)": "lightgcn",
    "MM-LightGCN (CLIP grafiğin içinde)": "mm-both",
}
SLOT_MODELS = (BEST, HYBRID)
ABOUT = {
    BEST: "Önce müşterinin son aldıkları (yeni alınan üstte), sonra geçen haftanın çok "
          "satanları. Son yerler hiç satılmamış, müşterinin tarzına en yakın yeni ürünlere "
          "ayrılır. Raporda en iyi sonuç: NDCG@12 %4,72.",
    HYBRID: "LightGCN satın alma grafiğinden öğrenir; son yerler CLIP ile seçilen yeni "
            "ürünlere ayrılır. NDCG@12 %1,85.",
    "LightGCN (sadece satın alma grafiği)": "Satın alma grafiğinden öğrenen model. Hiç "
            "satılmamış ürünü öneremez. NDCG@12 %1,88.",
    "MM-LightGCN (CLIP grafiğin içinde)": "CLIP özellikleri grafiğe eklenmiş model. Bütün "
            "katalogda yeni ürünleri fazla öneriyor. NDCG@12 %1,09.",
}


def normalize(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


@st.cache_resource
def load_data():
    split = load_split(PROCESSED_DIR, SPLIT)
    features = pd.read_parquet(PROCESSED_DIR / "clip_features.parquet")
    clip = normalize(features_for_items(features, split.items["article_id"].to_numpy(), "both")
                     .astype(np.float32))
    articles = load_articles(RAW_DIR).set_index("article_id")
    image_clip = normalize(clip[:, :IMAGE_DIM])   # photo-only similarity for the reasons
    return split, clip, image_clip, articles


@st.cache_resource
def load_repurchase():
    return RepurchasePopular(HALF_LIFE_DAYS).fit(load_split(PROCESSED_DIR, SPLIT))


@st.cache_resource
def load_checkpoint(name: str):
    ckpt = np.load(RESULTS_DIR / "checkpoints" / f"{name}_catalog.npz")
    return ckpt["users"], ckpt["items"]


def describe(articles: pd.DataFrame, article_id: int) -> str:
    """Short name such as "black dress"; falls back when the type is "Unknown"."""
    row = articles.loc[article_id]
    kind = next((str(row[col]).lower() for col in ("product_type_name", "product_group_name")
                 if str(row[col]).lower() not in ("unknown", "", "nan")), "item")
    return f"{row['colour_group_name'].lower()} {kind}"


def show_image(path: Path) -> None:
    """Show a product photo; a missing or unreadable file shows a placeholder instead."""
    try:
        st.image(Image.open(path), width="stretch")
    except (FileNotFoundError, UnidentifiedImageError, OSError):
        st.markdown("*(fotoğraf yok)*")


def feedback_button(column, label: str, state_key: str, item: int, key: str) -> None:
    if column.button(label, key=key):
        st.session_state[state_key] = st.session_state[state_key] + [item]
        st.rerun()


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
                feedback_button(left, "👍", "liked", item, f"{key}-like-{item}")
                feedback_button(right, "👎", "disliked", item, f"{key}-dislike-{item}")


def pick_customer(split) -> int:
    only_new = st.sidebar.checkbox("Sadece ertesi hafta yeni ürün alan müşteriler", value=False)
    target = split.target
    if only_new:
        cold = split.items["group"].to_numpy() == COLD
        target = target[cold[target["item"].to_numpy()]]
    users = target["user"].drop_duplicates().head(DEMO_USERS).tolist()
    return st.sidebar.selectbox("Müşteri", users,
                                format_func=lambda u: split.users.at[u, "customer_id"][:12])


def clip_profile(history: list[int], clip: np.ndarray, liked: list[int],
                 disliked: list[int]) -> np.ndarray:
    base = normalize(clip[history].mean(axis=0)) if history else np.zeros(clip.shape[1])
    return rocchio_update(base, clip, liked, disliked)


def recommend_best(cold_slots: int, user: int, history: list[int], split, clip) -> list[int]:
    """Repurchase + popular; likes/dislikes shift it towards / away from similar styles."""
    liked, disliked = st.session_state.liked, st.session_state.disliked
    scores = load_repurchase().score(np.array([user]))[0]
    if liked or disliked:
        shift = rocchio_update(np.zeros(clip.shape[1]), clip, liked, disliked)
        scores = scores + FEEDBACK_WEIGHT * (clip @ shift)
    is_cold = split.items["group"].to_numpy() == COLD
    profile = clip_profile(history, clip, liked, disliked)
    return slot_merge(scores, profile, clip, is_cold, K, cold_slots,
                      exclude=set(liked) | set(disliked))


def recommend(model: str, cold_slots: int, user: int, history: list[int], split, clip) -> list[int]:
    """Top-K after applying the like/dislike feedback of this session."""
    if model == BEST:
        return recommend_best(cold_slots, user, history, split, clip)
    user_vecs, item_vecs = load_checkpoint(MODELS[model])
    liked, disliked = st.session_state.liked, st.session_state.disliked
    seen = set(liked) | set(disliked)
    if model != HYBRID:
        user_vec = rocchio_update(user_vecs[user], item_vecs, liked, disliked)
        return rank(user_vec, item_vecs, K, exclude=seen)
    is_cold = split.items["group"].to_numpy() == COLD
    # never-sold items have no trained ID vector: their feedback only moves the CLIP profile
    warm_liked = [i for i in liked if not is_cold[i]]
    warm_disliked = [i for i in disliked if not is_cold[i]]
    user_vec = rocchio_update(user_vecs[user], item_vecs, warm_liked, warm_disliked)
    profile = clip_profile(history, clip, liked, disliked)
    return hybrid_rank(user_vec, item_vecs, profile, clip, is_cold, K, cold_slots, exclude=seen)


def sidebar() -> tuple[str, int]:
    model = st.sidebar.selectbox("Model", list(MODELS))
    st.sidebar.caption(ABOUT[model])
    cold_slots = (st.sidebar.slider("İlk 12'de yeni ürünlere ayrılan yer", 0, MAX_COLD_SLOTS,
                                    DEFAULT_COLD_SLOTS) if model in SLOT_MODELS else 0)
    return model, cold_slots


def load_everything(model: str):
    try:
        data = load_data()
        if MODELS[model]:
            load_checkpoint(MODELS[model])
        return data
    except FileNotFoundError as err:
        st.error(f"Dosya bulunamadı: {err}. Önce veri ve deney betiklerini çalıştırın.")
        return None


def captions_for(recs, history, bought_next, split, articles, image_clip, model) -> list[str]:
    groups = split.items["group"].to_numpy()
    say = lambda i: describe(articles, int(split.items.at[i, "article_id"]))
    fallback = ("Geçen haftanın çok satanı" if model == BEST
                else "Senin gibi alışveriş yapanlar bunu seviyor")
    out = []
    for i in recs:
        text = reason(i, history, image_clip, groups[i], say, fallback=fallback)
        badges = ("🆕 " if groups[i] == COLD else "") + ("✅ " if i in bought_next else "")
        out.append(badges + text)
    return out


def main() -> None:
    st.set_page_config(page_title="Tarza duyarlı moda önerisi", layout="wide")
    st.title("Tarza duyarlı moda önerisi")
    st.caption("H&M verisi · 105.542 ürünün hepsi arasından, ertesi hafta için 12 öneri. "
               "🆕 hiç satılmamış yeni ürün · ✅ müşteri ertesi hafta gerçekten aldı · "
               "👍/👎 listeyi yeniden eğitmeden anında değiştirir.")
    model, cold_slots = sidebar()
    data = load_everything(model)
    if data is None:
        return
    split, clip, image_clip, articles = data

    user = pick_customer(split)
    if st.session_state.get("user") != user:
        st.session_state.update(user=user, liked=[], disliked=[])
    if st.sidebar.button("Geri bildirimi sıfırla"):
        st.session_state.update(liked=[], disliked=[])

    history = (split.train[split.train["user"] == user]
               .sort_values("t_dat", ascending=False)["item"].drop_duplicates().tolist())
    st.subheader(f"Satın alma geçmişi ({len(history)} ürün, en yeni önce)")
    show_items(history[:K], split, articles, [""] * K, "hist")

    bought_next = set(split.target.loc[split.target["user"] == user, "item"])
    recs = recommend(model, cold_slots, user, history, split, clip)
    groups = split.items["group"].to_numpy()
    st.subheader(f"Sana önerilenler ({len(st.session_state.liked)} beğeni, "
                 f"{len(st.session_state.disliked)} beğenmeme uygulandı)")
    show_items(recs, split, articles,
               captions_for(recs, history, bought_next, split, articles, image_clip, model),
               "rec", with_buttons=True)

    hits = bought_next & set(recs)
    new_bought = sum(groups[i] == COLD for i in bought_next)
    left, mid, right = st.sidebar.columns(3)
    left.metric("Aldı", len(bought_next), help="Ertesi hafta aldığı ürün sayısı")
    mid.metric("Yeni", new_bought, help="Bunların kaçı hiç satılmamış yeni ürün")
    right.metric("İsabet", len(hits), help="Aldıklarından kaçı listede")
    with st.expander(f"Müşterinin ertesi hafta gerçekten aldıkları ({len(bought_next)} ürün)"):
        items = sorted(bought_next)[:K]
        show_items(items, split, articles,
                   ["Ertesi hafta aldı" + (" · 🆕" if groups[i] == COLD else "")
                    + (" · ✅ listede" if i in hits else "") for i in items], "next")


if __name__ == "__main__":
    main()
