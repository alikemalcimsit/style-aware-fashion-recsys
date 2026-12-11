"""Common interface for all recommenders."""
from abc import ABC, abstractmethod

import numpy as np
import scipy.sparse as sp

from hmrec.data.split import Split


def interaction_matrix(split: Split, binary: bool = True) -> sp.csr_matrix:
    """User x item matrix from the training window."""
    counts = split.train.groupby(["user", "item"]).size()
    users = counts.index.get_level_values("user").to_numpy()
    items = counts.index.get_level_values("item").to_numpy()
    values = np.ones(len(counts), dtype=np.float32) if binary else counts.to_numpy(np.float32)
    return sp.csr_matrix((values, (users, items)), shape=(split.n_users, split.n_items))


class Recommender(ABC):
    name: str = "base"

    @abstractmethod
    def fit(self, split: Split) -> "Recommender":
        ...

    @abstractmethod
    def score(self, users: np.ndarray) -> np.ndarray:
        """Return a dense (len(users), n_items) score matrix; higher is better."""

    def recommend(self, users: np.ndarray, k: int, batch_size: int = 2048) -> np.ndarray:
        out = []
        for start in range(0, len(users), batch_size):
            scores = self.score(users[start:start + batch_size])
            top = np.argpartition(-scores, kth=k - 1, axis=1)[:, :k]
            order = np.argsort(-np.take_along_axis(scores, top, axis=1), axis=1)
            out.append(np.take_along_axis(top, order, axis=1))
        return np.vstack(out)
