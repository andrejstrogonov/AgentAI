"""Self-learning graph neural network over the in-memory knowledge graph.

"Self-learning" here means self-supervised and online: there are no external
labels. The network learns to reproduce the ontology's own structure --

  * link prediction: score whether a (u, v) edge should exist
    (positives = existing edges, negatives = sampled non-edges);
  * edge-type classification: predict the predicate of a link;

-- with a small GCN-style message-passing trunk (normalized-adjacency
aggregation + self transformation, ReLU) and dot-product / linear heads.
Training targets are sampled from the graph itself, so the ontology is its
own teacher. Parameters persist across ``continue_fitting`` calls, letting
the model adapt (continually) as the ontology grows during wake-sleep cycles.

The resulting node embeddings also yield an *anomaly score* for candidate
facts (low link probability x low type probability), which the sleep phase
uses as a soft cross-verifier next to the deterministic Verifier.

Implementation: numpy + manual backpropagation (no DL framework); fully
deterministic for a fixed seed.
"""

from typing import Any, Dict, List, Tuple

import hashlib

import numpy as np

from GraphStore import GraphStore

IDENTITY_DIM = 8


def _identity_features(node_ids: List[str], seed: int) -> np.ndarray:
    """Deterministic per-node identity vectors (stable across processes)."""
    feats = np.zeros((len(node_ids), IDENTITY_DIM), dtype=float)
    for i, node_id in enumerate(node_ids):
        digest = hashlib.md5(f"{seed}:{node_id}".encode("utf-8")).digest()
        state_seed = int.from_bytes(digest[:4], "big")
        feats[i] = np.random.default_rng(state_seed).standard_normal(IDENTITY_DIM)
    return feats


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def _softmax(logits: np.ndarray) -> np.ndarray:
    axis = 1 if logits.ndim == 2 else 0
    shifted = logits - logits.max(axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=axis, keepdims=True)


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(matrix, axis=1, keepdims=True)
    norm[norm == 0.0] = 1.0
    return matrix / norm


def _backward_normalize(h_raw: np.ndarray, h_norm: np.ndarray,
                        d_h_norm: np.ndarray) -> np.ndarray:
    """Gradient through row-wise L2 normalization."""
    norm = np.linalg.norm(h_raw, axis=1, keepdims=True)
    norm[norm == 0.0] = 1.0
    shrink = np.einsum("ij,ij->i", d_h_norm, h_norm) / norm.squeeze(1)
    return d_h_norm / norm - h_norm * shrink[:, None]


def auc_score(labels: np.ndarray, scores: np.ndarray) -> float:
    """Mann-Whitney AUC with tie-averaged ranks (0.5 if a class is absent)."""
    y = np.asarray(labels, dtype=int)
    s = np.asarray(scores, dtype=float)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    rank_sum_pos = 0.0
    i = 0
    while i < len(y):
        j = i
        while j + 1 < len(y) and s[order[j + 1]] == s[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            if y[order[k]] == 1:
                rank_sum_pos += avg_rank
        i = j + 1
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


class GraphNeuralNet:
    """GCN-style self-supervised graph neural network (numpy, manual backprop)."""

    def __init__(self, dim: int = 16, layers: int = 2, lr: float = 0.5,
                 weight_decay: float = 1e-4, type_weight: float = 0.5,
                 seed: int = 7):
        self.dim = int(dim)
        self.layers = int(layers)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.type_weight = float(type_weight)
        self.seed = int(seed)

        self.params: Dict[str, np.ndarray] = {"link_b": np.zeros(1)}
        self._type_count = 0
        self._type_names: List[str] = []

    def _init_layer_params(self, input_features: int, rng: np.random.Generator,
                           level: int = 0) -> None:
        """(Re)create trunk weights: layer 1 maps features -> dim, the rest dim -> dim."""
        scale = 0.1
        levels = range(1, self.layers + 1) if level == 0 else (level,)
        for lev in levels:
            in_dim = input_features if lev == 1 else self.dim
            self.params[f"agg_{lev}"] = scale * rng.standard_normal((in_dim, self.dim))
            self.params[f"self_{lev}"] = scale * rng.standard_normal((in_dim, self.dim))

        self.history: List[Dict[str, float]] = []
        self.last_grads: Dict[str, np.ndarray] = {}
        self.last_loss: float = float("nan")
        self.train_epochs = 0

    # ------------------------------------------------------- type head sizing

    def _ensure_type_params(self, types: List[str], rng: np.random.Generator) -> None:
        if types == self._type_names:
            return
        if self._type_count and types[: self._type_count] != self._type_names:
            raise ValueError("edge-type order changed; rebuild the network "
                             "(self-supervised heads are bound to a type set)")
        if not types:
            return
        new_count = len(types)
        old = self._type_count
        self._type_names = types
        self._type_count = new_count
        if new_count == old:
            return
        if "type_W" in self.params:
            old_W = self.params["type_W"]
            old_b = self.params["type_b"]
        else:
            old_W, old_b = None, None
        w = 0.1 * rng.standard_normal((self.dim, new_count - old))
        b = np.zeros(new_count - old)
        if old_W is not None:
            self.params["type_W"] = np.hstack([old_W, w])
            self.params["type_b"] = np.concatenate([old_b, b])
        else:
            self.params["type_W"] = 0.1 * rng.standard_normal((self.dim, new_count))
            self.params["type_b"] = np.zeros(new_count)

    # --------------------------------------------------------------- forward

    def forward(self, a_norm: np.ndarray, x: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """Returns L2-normalized embeddings (cosine-style heads) plus caches."""
        caches: Dict[str, Any] = {"A": a_norm, "H_0": x}
        h = x
        for level in range(1, self.layers + 1):
            z = (a_norm @ h) @ self.params[f"agg_{level}"] + \
                h @ self.params[f"self_{level}"]
            h = np.maximum(z, 0.0)
            caches[f"Z_{level}"] = z
            caches[f"H_{level}"] = h
        caches["H_raw"] = h
        return _normalize_rows(h), caches

    @staticmethod
    def normalized_adjacency(store: GraphStore) -> np.ndarray:
        rows = store.adjacency()
        n = len(rows)
        a = np.zeros((n, n), dtype=float)
        for i, entries in enumerate(rows):
            for j, w in entries:
                a[i, j] = w
        deg = a.sum(axis=1)
        deg[deg == 0] = 1.0
        inv_sqrt = 1.0 / np.sqrt(deg)
        return a * inv_sqrt[:, None] * inv_sqrt[None, :]

    def _feature_matrix(self, store: GraphStore) -> Tuple[List[str], np.ndarray]:
        """Structural features (store) + deterministic identity features."""
        node_ids, _labels, features = store.feature_matrix()
        x = np.hstack([np.asarray(features, dtype=float),
                       _identity_features(node_ids, self.seed)])
        return node_ids, x

    def embeddings(self, store: GraphStore) -> Tuple[List[str], np.ndarray]:
        node_ids, x = self._feature_matrix(store)
        a_norm = self.normalized_adjacency(store)
        h, _ = self.forward(a_norm, x)
        return node_ids, h

    # --------------------------------------------------------------- training

    def _sample_pairs(self, store: GraphStore,
                      val_frac: float, neg_ratio: int,
                      rng: np.random.Generator
                      ) -> Tuple[np.ndarray, np.ndarray, np.ndarray,
                                 np.ndarray, np.ndarray, np.ndarray,
                                 np.ndarray, np.ndarray]:
        """Train (pos+neg) pairs and a fixed validation split with its own negatives."""
        node_ids, _labels, _features = store.feature_matrix()
        index_of = {node_id: i for i, node_id in enumerate(node_ids)}
        n = len(node_ids)
        edges = store.get_edges()
        if not edges:
            raise ValueError("empty graph: no edges to learn from")

        edge_keys = [frozenset((index_of[e.source], index_of[e.target]))
                     for e in edges]
        key_set = set(edge_keys)

        def sample_negatives(count: int) -> Tuple[List[int], List[int]]:
            neg_u: List[int] = []
            neg_v: List[int] = []
            attempts = 0
            while len(neg_u) < count and attempts < 200 * max(1, count):
                attempts += 1
                i = int(rng.integers(0, n))
                j = int(rng.integers(0, n))
                if i == j or frozenset((i, j)) in key_set:
                    continue
                neg_u.append(i)
                neg_v.append(j)
            return neg_u, neg_v

        pos_u, pos_v, pos_t = [], [], []
        val_u, val_v, val_t = [], [], []
        for e, key in zip(edges, edge_keys):
            i, j = index_of[e.source], index_of[e.target]
            type_idx = self._type_names.index(e.type)
            if rng.random() < val_frac:
                val_u.append(i); val_v.append(j); val_t.append(type_idx)
            else:
                pos_u.append(i); pos_v.append(j); pos_t.append(type_idx)
        if not val_u:  # keep at least one validation edge
            val_u, val_v, val_t = pos_u[:1], pos_v[:1], pos_t[:1]
            pos_u, pos_v, pos_t = pos_u[1:], pos_v[1:], pos_t[1:]

        neg_u, neg_v = sample_negatives(neg_ratio * len(pos_u))
        val_neg_u, val_neg_v = sample_negatives(max(1, 2 * len(val_u)))

        u = np.array(pos_u + neg_u, dtype=int)
        v = np.array(pos_v + neg_v, dtype=int)
        y = np.array([1] * len(pos_u) + [0] * len(neg_u), dtype=float)
        t = np.array(pos_t + [-1] * len(neg_u), dtype=int)
        return (u, v, y, t,
                np.array(val_u, dtype=int), np.array(val_v, dtype=int),
                np.array(val_neg_u, dtype=int), np.array(val_neg_v, dtype=int))

    def _pair_losses(self, h: np.ndarray,
                     u: np.ndarray, v: np.ndarray, y: np.ndarray, t: np.ndarray
                     ) -> Tuple[float, float, np.ndarray, np.ndarray, float, np.ndarray]:
        """BCE + type CE with respect to the embedding matrix.

        Returns (bce, ce, d_h_bce, d_h_ce, d_link_b, d_type_b).
        """
        hu = h[u]; hv = h[v]
        z = np.einsum("ij,ij->i", hu, hv) + float(self.params["link_b"][0])
        s = np.clip(_sigmoid(z), 1e-9, 1.0 - 1e-9)
        # class-balanced BCE: mean over positives + mean over negatives.
        # dL/dz with z = h_u.h_v + b (the sigmoid derivative is absorbed):
        #   positives: -(1 - s) / n_pos, negatives: s / n_neg
        n_pos = max(1, int((y == 1).sum()))
        n_neg = max(1, int((y == 0).sum()))
        pos = y == 1
        bce = float(-np.mean(np.log(s[pos])) - np.mean(np.log(1.0 - s[~pos])))
        g_z = np.where(pos, -(1.0 - s) / n_pos, s / n_neg)
        d_h_bce = np.zeros_like(h)
        np.add.at(d_h_bce, u, g_z[:, None] * hv)
        np.add.at(d_h_bce, v, g_z[:, None] * hu)
        d_link_b = float(np.sum(g_z))

        pos = np.where(y == 1)[0]
        if len(pos) and self._type_count:
            w_t = self.params["type_W"]
            b_t = self.params["type_b"]
            logits = (hu[pos] + hv[pos]) @ w_t + b_t
            p = _softmax(logits)
            ce = float(-np.mean(np.log(np.clip(p[np.arange(len(pos)), t[pos]], 1e-12, 1.0))))
            d_logits = p / len(pos)
            d_logits[np.arange(len(pos)), t[pos]] -= 1.0 / len(pos)
            d_logits *= self.type_weight
            d_h_ce = np.zeros_like(h)
            np.add.at(d_h_ce, u[pos], d_logits @ w_t.T)
            np.add.at(d_h_ce, v[pos], d_logits @ w_t.T)
            # d_logits already carries the type_weight scaling
            d_type_b = d_logits.sum(axis=0)
            d_type_w = (hu[pos] + hv[pos]).T @ d_logits
        else:
            ce = 0.0
            d_h_ce = np.zeros_like(h)
            d_type_b = np.zeros(0)
            d_type_w = np.zeros((self.dim, 0))
        return bce, ce, d_h_bce, d_h_ce, d_link_b, (d_type_b, d_type_w)

    def _backward(self, d_h: np.ndarray,
                  caches: Dict[str, Any]) -> Dict[str, np.ndarray]:
        grads: Dict[str, np.ndarray] = {
            key: np.zeros_like(value) for key, value in self.params.items()
        }
        a = caches["A"]
        d_next = d_h
        for level in range(self.layers, 0, -1):
            z = caches[f"Z_{level}"]
            h_prev = caches[f"H_{level - 1}"]
            d_z = d_next * (z > 0.0)
            grads[f"self_{level}"] += h_prev.T @ d_z
            grads[f"agg_{level}"] += h_prev.T @ (a.T @ d_z)
            d_next = d_z @ self.params[f"self_{level}"].T + \
                a @ d_z @ self.params[f"agg_{level}"].T
        return grads

    def _update(self, grads: Dict[str, np.ndarray],
                d_link_b: float, d_type_b: np.ndarray, d_type_w: np.ndarray) -> None:
        if "link_b" in self.params:
            grads["link_b"] = grads.get("link_b", np.zeros(1)) + np.array([d_link_b])
        if "type_b" in self.params and len(d_type_b):
            grads["type_b"] = grads.get("type_b", np.zeros_like(self.params["type_b"])) + d_type_b
        if "type_W" in self.params and d_type_w.size:
            grads["type_W"] = grads.get("type_W", np.zeros_like(self.params["type_W"])) + d_type_w

        for key, value in self.params.items():
            grad = grads.get(key)
            if grad is None or grad.shape != value.shape:
                continue
            if key.endswith("_b"):
                self.params[key] = value - self.lr * grad
            else:
                self.params[key] = value - self.lr * (grad + self.weight_decay * value)

    def fit(self, store: GraphStore, epochs: int = 40, val_frac: float = 0.15,
            neg_ratio: int = 4) -> List[Dict[str, float]]:
        """Self-supervised training on the graph's own edges (params reset)."""
        for key in list(self.params):
            if key.startswith(("agg_", "self_")):
                del self.params[key]
        self.params["link_b"] = np.zeros(1)
        self.params.pop("type_W", None)
        self.params.pop("type_b", None)
        self._type_names = []
        self._type_count = 0
        self.history = []
        return self._run_epochs(store, epochs, val_frac, neg_ratio, reset_rng=True)

    def continue_fitting(self, store: GraphStore, epochs: int = 5,
                         val_frac: float = 0.15, neg_ratio: int = 4
                         ) -> List[Dict[str, float]]:
        """Online continuation: new facts, same weights (continual learning)."""
        return self._run_epochs(store, epochs, val_frac, neg_ratio, reset_rng=False)

    def _run_epochs(self, store: GraphStore, epochs: int, val_frac: float,
                    neg_ratio: int, reset_rng: bool) -> List[Dict[str, float]]:
        types = store.edge_types()
        rng = np.random.default_rng(self.seed + (0 if reset_rng else 1))
        self._ensure_type_params(types, rng)
        node_ids, x = self._feature_matrix(store)
        in_features = x.shape[1]
        for level in range(1, self.layers + 1):
            in_dim = in_features if level == 1 else self.dim
            key = f"self_{level}"
            if self.params.get(key) is None or self.params[key].shape[0] != in_dim:
                # missing trunk layer (fresh fit) or changed feature width
                # (new entity labels): (re)initialize it deterministically
                self._init_layer_params(in_dim,
                                        np.random.default_rng(self.seed + 2),
                                        level=level)
        if len(node_ids) < 2 or not store.get_edges():
            record = {"epoch": 0, "loss": float("nan"), "link_bce": float("nan"),
                      "type_ce": float("nan"), "val_auc": 0.5, "type_acc": 0.0}
            self.history.append(record)
            self.last_loss = float("nan")
            return self.history

        a_norm = self.normalized_adjacency(store)
        u, v, y, t, val_u, val_v, val_neg_u, val_neg_v = self._sample_pairs(
            store, val_frac, neg_ratio, rng)

        for epoch in range(1, epochs + 1):
            h, caches = self.forward(a_norm, x)
            bce, ce, d_h_bce, d_h_ce, d_link_b, (d_type_b, d_type_w) = \
                self._pair_losses(h, u, v, y, t)
            d_h_raw = _backward_normalize(caches["H_raw"], h, d_h_bce + d_h_ce)
            grads = self._backward(d_h_raw, caches)
            self._update(grads, d_link_b, d_type_b, d_type_w)
            self.last_grads = grads

            # validation AUC: held-out positives vs a fixed negative pool
            h_val, _ = self.forward(a_norm, x)
            pos_scores = np.einsum("ij,ij->i", h_val[val_u], h_val[val_v]) + \
                float(self.params["link_b"][0])
            neg_scores = np.einsum("ij,ij->i", h_val[val_neg_u], h_val[val_neg_v]) + \
                float(self.params["link_b"][0])
            val_auc = auc_score(
                np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_scores))]),
                np.concatenate([pos_scores, neg_scores]),
            )

            # type accuracy on positives
            if self._type_count:
                w_t = self.params["type_W"]
                b_t = self.params["type_b"]
                logits = (h[u] + h[v]) @ w_t + b_t
                predicted = logits.argmax(axis=1)
                mask = y == 1
                type_acc = float(np.mean(predicted[mask] == t[mask])) if mask.any() else 0.0
            else:
                type_acc = 0.0

            loss = bce + self.type_weight * ce
            self.last_loss = float(loss)
            self.train_epochs += 1
            self.history.append({
                "epoch": self.train_epochs,
                "loss": round(float(loss), 6),
                "link_bce": round(bce, 6),
                "type_ce": round(ce, 6),
                "val_auc": round(val_auc, 6),
                "type_acc": round(type_acc, 6),
            })
        return self.history

    # ------------------------------------------------------------------ heads

    def _type_index(self, edge_type: str) -> int:
        try:
            return self._type_names.index(edge_type)
        except ValueError:
            return -1

    @staticmethod
    def _missing_score() -> Dict[str, float]:
        return {"p_link": 0.0, "p_type": 0.0, "score": 0.0, "anomaly": 1.0}

    def _score_pair(self, h: np.ndarray, index_of: Dict[str, int],
                    subject: str, obj: str, edge_type: str) -> Dict[str, float]:
        if subject not in index_of or obj not in index_of:
            return self._missing_score()
        hu = h[index_of[subject]]
        hv = h[index_of[obj]]
        p_link = float(_sigmoid(float(hu @ hv) + float(self.params["link_b"][0])))
        t = self._type_index(edge_type)
        if t < 0 or self._type_count == 0:
            p_type = 0.0
        else:
            p_type = float(_softmax((hu + hv) @ self.params["type_W"]
                                    + self.params["type_b"])[t])
        score = p_link * p_type
        return {"p_link": round(p_link, 6), "p_type": round(p_type, 6),
                "score": round(score, 6), "anomaly": round(1.0 - score, 6)}

    def score_fact(self, store: GraphStore, subject: str, obj: str,
                   edge_type: str) -> Dict[str, float]:
        """Anomaly score of a candidate fact (low link prob x low type prob)."""
        node_ids, h = self.embeddings(store)
        index_of = {node_id: i for i, node_id in enumerate(node_ids)}
        return self._score_pair(h, index_of, subject, obj, edge_type)

    def score_facts(self, store: GraphStore, facts: List[Dict[str, Any]],
                    top: int = 10) -> List[Dict[str, Any]]:
        """Score candidate facts (one embedding pass); most anomalous first."""
        node_ids, h = self.embeddings(store)
        index_of = {node_id: i for i, node_id in enumerate(node_ids)}
        rows = []
        for fact in facts:
            subject = str(fact.get("subject") or "")
            obj = str(fact.get("object") or "")
            edge_type = str(fact.get("predicate") or "")
            if not subject or not obj or not edge_type:
                continue
            rows.append({
                "subject": subject,
                "predicate": edge_type,
                "object": obj,
                **self._score_pair(h, index_of, subject, obj, edge_type),
            })
        rows.sort(key=lambda row: -row["anomaly"])
        return rows[:top]

    # ------------------------------------------------------------------ state

    def state(self) -> Dict[str, Any]:
        return {
            "dim": self.dim,
            "layers": self.layers,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "type_weight": self.type_weight,
            "seed": self.seed,
            "type_names": list(self._type_names),
            "train_epochs": self.train_epochs,
            "last_loss": self.last_loss,
            "params": {key: value.tolist() for key, value in self.params.items()},
        }

    def load_state(self, data: Dict[str, Any]) -> None:
        self.dim = int(data["dim"])
        self.layers = int(data["layers"])
        self.lr = float(data["lr"])
        self.weight_decay = float(data["weight_decay"])
        self.type_weight = float(data["type_weight"])
        self.seed = int(data["seed"])
        self._type_names = list(data.get("type_names", []))
        self._type_count = len(self._type_names)
        self.train_epochs = int(data.get("train_epochs", 0))
        self.last_loss = data.get("last_loss", float("nan"))
        self.params = {key: np.asarray(value, dtype=float)
                       for key, value in data["params"].items()}

    # ------------------------------------------------------------------ report

    def report(self, store: GraphStore, epochs_shown: int = 6) -> Dict[str, Any]:
        stats = store.stats()
        history_tail = self.history[-epochs_shown:]
        return {
            "network": {
                "dim": self.dim,
                "layers": self.layers,
                "train_epochs": self.train_epochs,
                "last_loss": self.last_loss,
                "params": sum(value.size for value in self.params.values()),
                "edge_types": list(self._type_names),
            },
            "graph": stats,
            "learning_curve": history_tail,
            "final": {
                "val_auc": self.history[-1]["val_auc"] if self.history else None,
                "type_acc": self.history[-1]["type_acc"] if self.history else None,
            },
        }
