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
    scores = item_vecs @ user_vec
    if exclude:
        scores = scores.copy()
        scores[list(exclude)] = -np.inf
    k = min(k, len(scores))
    top = np.argpartition(-scores, k - 1)[:k]
    return top[np.argsort(-scores[top])].tolist()


def reason(item: int, history: list[int], clip: np.ndarray, group: str,
           describe) -> str:
    """Human-readable why: visual neighbour in history, collaborative signal or new arrival."""
    if history:
        sims = clip[history] @ clip[item]
        best = int(np.argmax(sims))
        if sims[best] >= SIMILAR_THRESHOLD:
            return f"Looks like {describe(history[best])} you bought"
    if group == "cold":
        return "New arrival that matches your style"
    return "Popular with customers who shop like you"


def hybrid_rank(user_vec: np.ndarray, item_vecs: np.ndarray, profile: np.ndarray,
                clip: np.ndarray, is_cold: np.ndarray, k: int, cold_slots: int,
                exclude: set[int] = frozenset()) -> list[int]:
    """Same rule as hmrec.models.hybrid.SlotHybrid for one customer.

    The collaborative vectors rank the items that have sales; the last `cold_slots`
    positions go to the never-sold items closest to the customer's CLIP profile.
    """
    blocked = set(exclude)
    cold_ids = np.flatnonzero(is_cold)
    main = rank(user_vec, item_vecs, k - cold_slots, exclude=blocked | set(cold_ids.tolist()))
    if cold_slots == 0:
        return main
    cold_scores = clip[cold_ids] @ profile
    cold_scores[np.isin(cold_ids, list(blocked))] = -np.inf
    top = cold_ids[np.argsort(-cold_scores)[:cold_slots]]
    return main + top.tolist()
