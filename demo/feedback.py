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
