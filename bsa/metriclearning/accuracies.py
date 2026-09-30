import torch

from typing import Sequence, Tuple, Dict, Iterable
import numpy as np


class KNNAccuracy:
    def __init__(self, model, dataset, device, distance_fcn, k=1):
        self.model = model
        self.dataset = dataset
        self.device = device
        self.k = k
        self.distance_fcn = distance_fcn
        self.embeddings_dict = {}

    def fit(self):
        self.compute_all_embeddings()

    def compute_all_embeddings(self):
        for i, (x, y) in enumerate(self.dataset):
            x = x.to(self.device)
            y = y.to(self.device)
            emb = self.model(x)
            lbl = y
            self.embeddings_dict[i] = (emb, lbl)
        embs = [self.embeddings_dict[i][0] for i in self.embeddings_dict.keys()]
        lbls = [self.embeddings_dict[i][1] for i in self.embeddings_dict.keys()]
        self.embeddings = torch.stack(embs)
        self.labels = torch.stack(lbls)

    def compute_distance(self, emb):
        distances = self.distance_fcn.distance_matrix(self.embeddings, emb[None, :])
        return distances

    def __call__(self, embeddings_query, labels_query):
        correct = 0
        for i, emb in enumerate(embeddings_query):
            distances = self.compute_distance(emb)
            indices = distances.squeeze().argsort()[:self.k]
            if labels_query[i] in self.labels[indices]:
                correct += 1
        return correct / len(embeddings_query)

    def PR_curve(self, emb_query, y_query):
        distance_matrix = self.distance_fcn.distance_matrix(emb_query, emb_query)
        y_query = y_query.squeeze()
        # make postive and negative pairs mask for each show
        # positive_mask = []
        # for i, y in enumerate(y_query):
        #     y = y*torch.ones(y_query.shape).to(self.device)
        #     row = torch.eq(y, y_query)
        #     positive_mask.append(row)
        # form the matrix
        # positive_mask = torch.stack(positive_mask)
        positive_mask = y_query.unsqueeze(1) == y_query.unsqueeze(0)
        negative_mask = ~positive_mask
        # remove the diagonal from the positive mask
        # positive_mask = positive_mask.fill_diagonal_(False)

        # get set of positive distances
        positive_distances = distance_matrix[positive_mask]
        negative_distances = distance_matrix[negative_mask]
        # max threshold
        max_positive = positive_distances.max() if len(positive_distances) > 0 else 0
        max_negative = negative_distances.max() if len(negative_distances) > 0 else 0
        max_threshold = max(max_positive, max_negative)
        precisions = []
        recalls = []
        for t in torch.linspace(0, max_threshold, 100):
            tp = (positive_distances < t).sum()
            fp = (negative_distances < t).sum()
            p = tp / (tp + fp) if (tp + fp) > 0 else 1
            r = tp / positive_distances.shape[0]
            precisions.append(p)
            recalls.append(r)
        return precisions, recalls

def _ensure_embeddings(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x)
    if arr.ndim != 2:
        raise ValueError("embeddings must be a 2D array of shape (N, D)")
    if arr.dtype != np.float32:
        arr = arr.astype(np.float32)
    if not arr.flags["C_CONTIGUOUS"]:
        arr = np.ascontiguousarray(arr)
    return arr


def _ensure_labels(y: np.ndarray) -> np.ndarray:
    arr = np.asarray(y)
    if arr.ndim != 1:
        arr = arr.reshape(-1)
    if not np.issubdtype(arr.dtype, np.integer):
        arr = arr.astype(np.int64)
    if not arr.flags["C_CONTIGUOUS"]:
        arr = np.ascontiguousarray(arr)
    return arr


def _same_embedding_sets(q: np.ndarray, r: np.ndarray) -> bool:
    # Heuristic: same shape and either share memory or values are equal
    if q.shape != r.shape:
        return False
    if np.may_share_memory(q, r):
        return True
    # Fall back to value equality (costly for large arrays)
    try:
        return bool(np.array_equal(q, r))
    except Exception:
        return False


def compute_knn_indices(
    query_embeddings: np.ndarray,
    ref_embeddings: np.ndarray,
    k: int,
    metric: str = "cosine",
    ref_includes_query: bool = True,
) -> np.ndarray:
    """
    Compute top-k neighbor indices into ref_embeddings for each query_embedding.

    Parameters:
    - query_embeddings: (Nq, D) float-like array
    - ref_embeddings: (Nr, D) float-like array
    - k: number of neighbors to return (final returned shape (Nq, k))
    - metric: 'cosine' or 'euclidean'
    - ref_includes_query: if True and query==ref, remove the self-match per query

    Returns:
    - indices: np.ndarray of shape (Nq, k) with dtype int64
    """
    q = _ensure_embeddings(query_embeddings)
    r = _ensure_embeddings(ref_embeddings)
    if q.shape[1] != r.shape[1]:
        raise ValueError("query and reference embeddings must have same dimensionality")

    Nq, Nr = q.shape[0], r.shape[0]
    need_extra = False
    same_sets = False
    if ref_includes_query and Nq == Nr and _same_embedding_sets(q, r):
        need_extra = True
        same_sets = True

    requested_k = k + 1 if need_extra else k
    if requested_k > Nr:
        # cannot request more neighbors than references
        requested_k = Nr

    # Compute similarity or distance matrix in a vectorized way
    if metric == "cosine":
        # Normalize rows to unit vectors (avoid divide by zero)
        def _norm_rows(x):
            norms = np.linalg.norm(x, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            return x / norms

        rq = _norm_rows(q)
        rr = _norm_rows(r)
        # Compute similarities: (Nq, Nr) = rq @ rr.T
        sims = rq.dot(rr.T)
        # For argpartition we want top largest sims -> work on negated sims for smallest semantics
        mat = -sims
    elif metric == "euclidean":
        # Use squared Euclidean distances via: ||q||^2 + ||r||^2 - 2 q r^T
        q_norm2 = np.sum(q * q, axis=1).reshape(-1, 1)  # (Nq, 1)
        r_norm2 = np.sum(r * r, axis=1).reshape(1, -1)  # (1, Nr)
        mat = q_norm2 + r_norm2 - 2.0 * (q.dot(r.T))  # (Nq, Nr)
        # compute the square root to get actual Euclidean distances
        mat = np.sqrt(np.maximum(mat, 0.0))

    else:
        raise ValueError("metric must be 'cosine' or 'euclidean'")

    # For each row find requested_k smallest values in mat (which correspond to largest sims if cosine)
    indices = np.zeros((Nq, requested_k), dtype=np.int64)
    # argpartition then argsort within selected set for ordering
    for i in range(Nq):
        row = mat[i]
        if requested_k == Nr:
            top_idx = np.arange(Nr, dtype=np.int64)
        else:
            top_idx = np.argpartition(row, requested_k - 1)[:requested_k]
        # sort these indices by actual row values
        ordered = top_idx[np.argsort(row[top_idx], kind="stable")]
        indices[i, : ordered.shape[0]] = ordered

    # If we requested an extra neighbor to remove self, do so now
    if need_extra:
        final_indices = np.zeros((Nq, k), dtype=np.int64)
        for i in range(Nq):
            row_idxs = indices[i].tolist()
            # Try to remove the entry equal to the query index (self)
            removed_any = False
            for j, idx in enumerate(row_idxs):
                if idx == i:
                    row_idxs.pop(j)
                    removed_any = True
                    break
            # If we didn't find the self index, just drop the last element to get k neighbors
            if not removed_any:
                row_idxs = row_idxs[:k]
            final_row = np.array(row_idxs[:k], dtype=np.int64)
            # If fewer than k (possible if Nr<=k), pad by repeating last index
            if final_row.shape[0] < k:
                if final_row.shape[0] == 0:
                    pad = np.full((k,), 0, dtype=np.int64)
                else:
                    pad = np.full((k - final_row.shape[0],), final_row[-1], dtype=np.int64)
                final_row = np.concatenate([final_row, pad])
            final_indices[i] = final_row
        return final_indices
    else:
        # If requested_k may be < k because Nr < k, ensure final shape is (Nq, k) by padding/truncating
        if requested_k == k:
            return indices
        else:
            # requested_k < k (happens if Nr < k). Pad with last index in row.
            out = np.zeros((Nq, k), dtype=np.int64)
            for i in range(Nq):
                row = indices[i]
                if row.shape[0] >= k:
                    out[i] = row[:k]
                elif row.shape[0] == 0:
                    out[i] = np.zeros((k,), dtype=np.int64)
                else:
                    pad = np.full((k - row.shape[0],), row[-1], dtype=np.int64)
                    out[i] = np.concatenate([row, pad])
            return out


def precision_at_k_hit_rate(
    embeddings: np.ndarray,
    labels: np.ndarray,
    ks: Iterable[int] = (1, 4, 10),
    metric: str = "cosine",
    ref_includes_query: bool = True,
) -> Dict[int, float]:
    """
    Compute hit-rate@k for each k in ks:
    hit-rate@k = fraction of queries that have at least one neighbor with the same label
                 among top-k neighbors.
    """
    emb = _ensure_embeddings(embeddings)
    labs = _ensure_labels(labels)
    if emb.shape[0] != labs.shape[0]:
        raise ValueError("Number of embeddings and labels must match")

    max_k = max(ks)
    knn = compute_knn_indices(emb, emb, max_k, metric=metric, ref_includes_query=ref_includes_query)
    results: Dict[int, float] = {}
    for k in ks:
        topk = knn[:, :k]
        # gather labels of neighbors
        neighbor_labels = labs[topk]  # shape (N, k)
        # compare per-query if any equals query label
        matches = (neighbor_labels == labs.reshape(-1, 1))
        per_query_has = np.any(matches, axis=1)
        results[k] = float(np.mean(per_query_has))
    return results


def precision_at_k_fraction(
    embeddings: np.ndarray,
    labels: np.ndarray,
    ks: Iterable[int] = (1, 4, 10),
    metric: str = "cosine",
    ref_includes_query: bool = True,
) -> Dict[int, float]:
    """
    Compute average precision@k (fraction correct among top-k, averaged over queries)
    """
    emb = _ensure_embeddings(embeddings)
    labs = _ensure_labels(labels)
    if emb.shape[0] != labs.shape[0]:
        raise ValueError("Number of embeddings and labels must match")

    max_k = max(ks)
    knn = compute_knn_indices(emb, emb, max_k, metric=metric, ref_includes_query=ref_includes_query)
    results: Dict[int, float] = {}
    for k in ks:
        topk = knn[:, :k]
        neighbor_labels = labs[topk]  # (N, k)
        matches = (neighbor_labels == labs.reshape(-1, 1)).astype(np.float32)
        per_query_fraction = np.sum(matches, axis=1) / float(k)
        results[k] = float(np.mean(per_query_fraction))
    return results


def compute_precision_metrics(
    embeddings: np.ndarray,
    labels: np.ndarray,
    ks: Iterable[int] = (1, 4, 10),
    metric: str = "cosine",
    ref_includes_query: bool = True,
) -> Dict[str, Dict[int, float]]:
    """
    Convenience wrapper returning both hit-rate and precision fractions:
    {
      "hit_rate": {1: ..., 4: ..., 10: ...},
      "precision": {1: ..., 4: ..., 10: ...}
    }
    """
    hit = precision_at_k_hit_rate(embeddings, labels, ks=ks, metric=metric, ref_includes_query=ref_includes_query)
    prec = precision_at_k_fraction(embeddings, labels, ks=ks, metric=metric, ref_includes_query=ref_includes_query)
    return {"hit_rate": hit, "precision": prec}

