"""Non-neural baselines: Popularity, ItemKNN and a content-only CLIP-KNN."""
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.preprocessing import normalize

from hmrec.data.split import Split
from hmrec.models.base import Recommender, interaction_matrix


class Popularity(Recommender):
    """Most-sold items in the last `recent_days` of training (same list for everyone)."""
    name = "Popularity"

    def __init__(self, recent_days: int = 7):
        self.recent_days = recent_days
        self.popularity: np.ndarray | None = None

    def fit(self, split: Split) -> "Popularity":
        cutoff = split.target_start - pd.Timedelta(days=self.recent_days)
        recent = split.train[split.train["t_dat"] >= cutoff]
        counts = np.bincount(recent["item"], minlength=split.n_items).astype(np.float32)
        self.popularity = counts
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        return np.broadcast_to(self.popularity, (len(users), len(self.popularity))).copy()


class RepurchasePopular(Recommender):
    """The customer's own past purchases first, most recent first; then last week's best-sellers.

    A purchase made `age` days before the target week counts 0.5 ** (age / half_life_days).
    Every bought item scores above every item the customer has not bought.
    """
    name = "Repurchase + Popular"

    def __init__(self, half_life_days: float = 7.0, recent_days: int = 7):
        self.half_life_days = half_life_days
        self.popular = Popularity(recent_days)
        self.history: sp.csr_matrix | None = None

    def fit(self, split: Split) -> "RepurchasePopular":
        self.popular.fit(split)
        age = (split.target_start - split.train["t_dat"]).dt.days.to_numpy()
        weight = np.power(0.5, age / self.half_life_days).astype(np.float32)
        self.history = sp.csr_matrix((weight, (split.train["user"], split.train["item"])),
                                     shape=(split.n_users, split.n_items))
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        popular = self.popular.popularity / max(self.popular.popularity.max(), 1.0)
        own = self.history[users].toarray()
        return popular[None, :] + np.where(own > 0, 1.0 + own, 0.0)


def top_k_sparse(sim: np.ndarray, k: int) -> sp.csr_matrix:
    """Keep only the k largest entries per row of a dense block."""
    k = min(k, sim.shape[1])
    cols = np.argpartition(-sim, kth=k - 1, axis=1)[:, :k]
    rows = np.repeat(np.arange(sim.shape[0]), k)
    vals = np.take_along_axis(sim, cols, axis=1).ravel()
    return sp.csr_matrix((vals, (rows, cols.ravel())), shape=sim.shape)


class ItemKNN(Recommender):
    """Item-based CF (Sarwar et al. 2001) with cosine similarity on the purchase matrix."""
    name = "ItemKNN"

    def __init__(self, neighbours: int = 100, chunk: int = 2048):
        self.neighbours = neighbours
        self.chunk = chunk
        self.user_items: sp.csr_matrix | None = None
        self.similarity: sp.csr_matrix | None = None

    def fit(self, split: Split) -> "ItemKNN":
        x = interaction_matrix(split)
        item_vecs = normalize(x.T.tocsr(), norm="l2", axis=1)
        blocks = []
        for start in range(0, split.n_items, self.chunk):
            block = (item_vecs[start:start + self.chunk] @ item_vecs.T).toarray()
            np.fill_diagonal(block[:, start:start + self.chunk], 0.0)
            blocks.append(top_k_sparse(block, self.neighbours))
        self.similarity = sp.vstack(blocks).tocsr()
        self.user_items = x
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        return (self.user_items[users] @ self.similarity).toarray()


class ContentKNN(Recommender):
    """Content-only: cosine between an item's CLIP vector and the user's mean CLIP profile.

    Needs no purchases for the candidate item, so it can recommend cold items.
    """
    name = "CLIP-KNN"

    def __init__(self, item_features: np.ndarray):
        self.features = normalize(item_features.astype(np.float32))
        self.profiles: np.ndarray | None = None

    def fit(self, split: Split) -> "ContentKNN":
        x = normalize(interaction_matrix(split), norm="l1", axis=1)
        self.profiles = normalize(x @ self.features)
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        return self.profiles[users] @ self.features.T
