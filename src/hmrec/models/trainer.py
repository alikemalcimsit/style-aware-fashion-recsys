"""Training loop for (multimodal) LightGCN, wrapped as a Recommender."""
import logging
import time

import numpy as np
import torch

from hmrec.config import TrainConfig
from hmrec.data.split import Split
from hmrec.models.base import Recommender
from hmrec.models.lightgcn import LightGCN, normalized_adjacency, to_torch_sparse

log = logging.getLogger(__name__)


def pick_device() -> torch.device:
    """Prefer Apple GPU, then CUDA; fall back to CPU if sparse ops are unsupported."""
    for name, available in (("cuda", torch.cuda.is_available()),
                            ("mps", torch.backends.mps.is_available())):
        if not available:
            continue
        device = torch.device(name)
        try:
            probe = torch.sparse_coo_tensor([[0], [0]], [1.0], (1, 1),
                                            check_invariants=False).to(device)
            torch.sparse.mm(probe, torch.ones(1, 1, device=device))
            return device
        except (RuntimeError, NotImplementedError) as err:
            log.warning("Sparse ops not supported on %s (%s); trying next device", name, err)
    return torch.device("cpu")


class LightGCNRecommender(Recommender):
    def __init__(self, cfg: TrainConfig, item_features: np.ndarray | None = None,
                 name: str | None = None, device: torch.device | None = None):
        self.cfg = cfg
        self.item_features = item_features
        self.name = name or ("MM-LightGCN" if item_features is not None else "LightGCN")
        self.device = device or pick_device()
        self.model: LightGCN | None = None
        self.user_vecs: np.ndarray | None = None
        self.item_vecs: np.ndarray | None = None
        self.history: list[dict] = []
        self.best_epoch: int | None = None

    # ---------- setup ----------
    def _build(self, split: Split) -> tuple[np.ndarray, np.ndarray]:
        pairs = split.train[["user", "item"]].drop_duplicates().to_numpy()
        users, items = pairs[:, 0], pairs[:, 1]
        adj = to_torch_sparse(normalized_adjacency(users, items, split.n_users, split.n_items),
                              self.device)
        has_edges = torch.from_numpy(split.items["train_count"].to_numpy() > 0).to(self.device)
        content = None
        if self.item_features is not None:
            content = torch.from_numpy(self.item_features.astype(np.float32)).to(self.device)
        torch.manual_seed(self.cfg.seed)
        self.model = LightGCN(split.n_users, split.n_items, adj, has_edges,
                              dim=self.cfg.embedding_dim, num_layers=self.cfg.num_layers,
                              content=content, cold_dropout=self.cfg.cold_dropout).to(self.device)
        return pairs, np.flatnonzero(split.items["train_count"].to_numpy() > 0)

    # ---------- training ----------
    def _tensor(self, array: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(array)).long().to(self.device)

    def _run_epoch(self, pairs: np.ndarray, neg_pool: np.ndarray,
                   optimizer: torch.optim.Optimizer, rng: np.random.Generator) -> float:
        self.model.train()
        order = rng.permutation(len(pairs))
        losses = []
        for start in range(0, len(order), self.cfg.batch_size):
            batch = pairs[order[start:start + self.cfg.batch_size]]
            neg = neg_pool[rng.integers(0, len(neg_pool), len(batch))]
            loss = self.model.bpr_loss(self._tensor(batch[:, 0]), self._tensor(batch[:, 1]),
                                       self._tensor(neg), self.cfg.l2_reg)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        return float(np.mean(losses))

    def fit(self, split: Split, epochs: int | None = None,
            validate=None) -> "LightGCNRecommender":
        """Train for `epochs` (default cfg.epochs).

        `validate`, if given, is called as validate(self) -> float (higher is better)
        every cfg.eval_every epochs; training stops early when it stops improving and
        the best weights are restored.
        """
        pairs, neg_pool = self._build(split)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.cfg.lr)
        rng = np.random.default_rng(self.cfg.seed)
        best_score, best_state, best_epoch, bad_rounds = -np.inf, None, 0, 0
        for epoch in range(1, (epochs or self.cfg.epochs) + 1):
            started = time.time()
            loss = self._run_epoch(pairs, neg_pool, optimizer, rng)
            record = {"epoch": epoch, "loss": loss, "seconds": round(time.time() - started, 1)}
            if validate is not None and epoch % self.cfg.eval_every == 0:
                self._cache_embeddings()
                record["val"] = validate(self)
                if record["val"] > best_score:
                    best_score, best_epoch, bad_rounds = record["val"], epoch, 0
                    best_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
                else:
                    bad_rounds += 1
            self.history.append(record)
            log.info("%s %s", self.name, record)
            if bad_rounds >= self.cfg.patience:
                break
        if best_state is not None:
            self.model.load_state_dict(best_state)
            self.best_epoch = best_epoch
        self._cache_embeddings()
        return self

    def _cache_embeddings(self) -> None:
        self.user_vecs, self.item_vecs = self.model.final_embeddings()

    # ---------- inference ----------
    def score(self, users: np.ndarray) -> np.ndarray:
        return self.user_vecs[users] @ self.item_vecs.T
