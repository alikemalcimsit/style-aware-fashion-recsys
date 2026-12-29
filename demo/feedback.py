"""Pure helpers for the demo: Rocchio-style feedback and recommendation reasons."""
import numpy as np

ALPHA, BETA = 0.6, 0.4          # weight of liked / disliked items in the user update
SIMILAR_THRESHOLD = 0.85        # CLIP cosine above which we say "looks like ..."


def rocchio_update(user_vec: np.ndarray, item_vecs: np.ndarray,
                   liked: list[int], disliked: list[int]) -> np.ndarray:
    """e_u' = e_u + alpha * mean(liked) - beta * mean(disliked). Returns a new vector."""
    update = np.zeros_like(user_vec)
    if liked:
        update = update + ALPHA * item_vecs[liked].mean(axis=0)
    if disliked:
        update = update - BETA * item_vecs[disliked].mean(axis=0)
    return user_vec + update


def rank(user_vec: np.ndarray, item_vecs: np.ndarray, k: int,
         exclude: set[int] = frozenset()) -> list[int]:
    return top_k(item_vecs @ user_vec, k, exclude)


def reason(item: int, history: list[int], clip: np.ndarray, group: str,
           describe, fallback: str = "Senin gibi alışveriş yapanlar bunu seviyor") -> str:
    """Human-readable why: bought before, visual neighbour in history, new arrival or fallback."""
    if item in history:
        return "Daha önce aldın, yeniden alabilirsin"
    if history:
        sims = clip[history] @ clip[item]
        best = int(np.argmax(sims))
        if sims[best] >= SIMILAR_THRESHOLD:
            return f"Daha önce aldığın {describe(history[best])} ürününe benziyor"
    if group == "cold":
        return "Tarzına uyan yeni ürün"
    return fallback


def top_k(scores: np.ndarray, k: int, exclude: set[int] = frozenset()) -> list[int]:
    """Indices of the k highest scores, best first, skipping `exclude`. Input is not modified."""
    scores = scores.astype(np.float64, copy=True)
    if exclude:
        scores[list(exclude)] = -np.inf
    k = min(k, len(scores))
    if k <= 0:
        return []
    top = np.argpartition(-scores, k - 1)[:k]
    return top[np.argsort(-scores[top])].tolist()


def slot_merge(main_scores: np.ndarray, profile: np.ndarray, clip: np.ndarray,
               is_cold: np.ndarray, k: int, cold_slots: int,
               exclude: set[int] = frozenset()) -> list[int]:
    """Same rule as hmrec.models.hybrid.SlotHybrid for one customer and any main ranker.

    `main_scores` rank the items that have sales; the last `cold_slots` positions go to
    the never-sold items closest to the customer's CLIP profile.
    """
    cold_ids = np.flatnonzero(is_cold)
    main = top_k(main_scores, k - cold_slots, set(exclude) | set(cold_ids.tolist()))
    if cold_slots == 0:
        return main
    cold_scores = clip[cold_ids] @ profile
    cold_scores[np.isin(cold_ids, list(exclude))] = -np.inf
    return main + cold_ids[np.argsort(-cold_scores)[:cold_slots]].tolist()


def hybrid_rank(user_vec: np.ndarray, item_vecs: np.ndarray, profile: np.ndarray,
                clip: np.ndarray, is_cold: np.ndarray, k: int, cold_slots: int,
                exclude: set[int] = frozenset()) -> list[int]:
    """Slot hybrid with collaborative (LightGCN) vectors as the main ranker."""
    return slot_merge(item_vecs @ user_vec, profile, clip, is_cold, k, cold_slots, exclude)
