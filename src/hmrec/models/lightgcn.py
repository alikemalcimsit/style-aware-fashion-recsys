"""LightGCN (He et al., SIGIR 2020) and its multimodal extension.

With ``content=None`` this is plain LightGCN: every item is an ID embedding.
With a content matrix (frozen CLIP features), each item's layer-0 embedding becomes
``ID + f(content)`` where ``f`` is a small shared MLP. Items without any training
interactions (cold) are scored from ``f(content)`` alone. During training a random share
of items (``cold_dropout``) is also scored from content alone, as in DropoutNet, so that
``f`` learns to place an item where its purchases would have put it.
"""
import numpy as np
import scipy.sparse as sp
import torch
from torch import nn


def normalized_adjacency(user_idx: np.ndarray, item_idx: np.ndarray,
                         n_users: int, n_items: int) -> sp.csr_matrix:
    """Symmetric-normalized bipartite adjacency D^-1/2 A D^-1/2."""
    n = n_users + n_items
    rows = np.concatenate([user_idx, item_idx + n_users])
    cols = np.concatenate([item_idx + n_users, user_idx])
    adj = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, n))
    degree = np.asarray(adj.sum(axis=1)).ravel()
    inv_sqrt = np.power(degree, -0.5, where=degree > 0, out=np.zeros_like(degree))
    d = sp.diags(inv_sqrt)
    return (d @ adj @ d).tocsr()


def to_torch_sparse(matrix: sp.csr_matrix, device: torch.device) -> torch.Tensor:
    coo = matrix.tocoo()
    indices = torch.from_numpy(np.vstack([coo.row, coo.col]).astype(np.int64))
    values = torch.from_numpy(coo.data.astype(np.float32))
    return torch.sparse_coo_tensor(indices, values, coo.shape,
                                   check_invariants=False).coalesce().to(device)


class ContentProjector(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 2 * out_dim), nn.GELU(), nn.Linear(2 * out_dim, out_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LightGCN(nn.Module):
    def __init__(self, n_users: int, n_items: int, adjacency: torch.Tensor,
                 item_has_edges: torch.Tensor, dim: int = 64, num_layers: int = 3,
                 content: torch.Tensor | None = None, cold_dropout: float = 0.0):
        super().__init__()
        self.n_users, self.n_items, self.num_layers = n_users, n_items, num_layers
        self.adjacency = adjacency
        self.register_buffer("item_has_edges", item_has_edges)
        self.user_emb = nn.Embedding(n_users, dim)
        self.item_emb = nn.Embedding(n_items, dim)
        nn.init.normal_(self.user_emb.weight, std=0.1)
        nn.init.normal_(self.item_emb.weight, std=0.1)
        self.cold_dropout = cold_dropout
        if content is not None:
            self.register_buffer("content", content)
            self.projector = ContentProjector(content.shape[1], dim)
        else:
            self.content, self.projector = None, None

    @property
    def is_multimodal(self) -> bool:
        return self.projector is not None

    def content_embedding(self) -> torch.Tensor:
        return self.projector(self.content)

    def propagate(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Return final user embeddings, final item embeddings and content embeddings."""
        content_emb = self.content_embedding() if self.is_multimodal else None
        item0 = self.item_emb.weight if content_emb is None else self.item_emb.weight + content_emb
        layer = torch.cat([self.user_emb.weight, item0])
        total = layer
        for _ in range(self.num_layers):
            layer = torch.sparse.mm(self.adjacency, layer)
            total = total + layer
        final = total / (self.num_layers + 1)
        users, items = final[:self.n_users], final[self.n_users:]
        if content_emb is not None:  # cold items: content is all we know
            items = torch.where(self.item_has_edges.unsqueeze(1), items, content_emb)
        return users, items, content_emb

    def _item_vectors(self, items_final: torch.Tensor, content_emb: torch.Tensor | None,
                      idx: torch.Tensor) -> torch.Tensor:
        vecs = items_final[idx]
        if content_emb is None or not self.training or self.cold_dropout <= 0:
            return vecs
        simulate_cold = torch.rand(len(idx), device=idx.device) < self.cold_dropout
        return torch.where(simulate_cold.unsqueeze(1), content_emb[idx], vecs)

    def bpr_loss(self, users: torch.Tensor, pos: torch.Tensor, neg: torch.Tensor,
                 l2_reg: float) -> torch.Tensor:
        user_final, item_final, content_emb = self.propagate()
        u = user_final[users]
        p = self._item_vectors(item_final, content_emb, pos)
        n = self._item_vectors(item_final, content_emb, neg)
        ranking = -nn.functional.logsigmoid((u * p).sum(1) - (u * n).sum(1)).mean()
        ego = (self.user_emb(users).pow(2).sum() + self.item_emb(pos).pow(2).sum()
               + self.item_emb(neg).pow(2).sum()) / (2 * len(users))
        return ranking + l2_reg * ego

    @torch.no_grad()
    def final_embeddings(self) -> tuple[np.ndarray, np.ndarray]:
        was_training = self.training
        self.eval()
        users, items, _ = self.propagate()
        self.train(was_training)
        return users.cpu().numpy(), items.cpu().numpy()
