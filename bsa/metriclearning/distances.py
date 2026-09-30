import torch
from pytorch_metric_learning.distances import BaseDistance
from pytorch_metric_learning.distances import LpDistance as Lp_pml
from pytorch_metric_learning.distances import CosineSimilarity as Cosine_pml


class DistanceBase(BaseDistance):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.kwargs = kwargs

    def distance_pair(self, x, y):
        pass

    def compute_distance(self, embedding, indices):
        pass

    def distance_matrix(self, embedding, anchor):
        pass


class LpDistance(DistanceBase):
    def __init__(self, p=2, **kwargs):
        kwargs['p'] = p
        super().__init__(**kwargs)
        self.p = p
        self.wrapped_distance = Lp_pml(**kwargs)

    def distance_pair(self, x, y):
        if x.shape[0] != y.shape[0]:
            raise RuntimeError("The shape of x and y do not match")
        if len(x.shape) > 2 or len(y.shape) > 2:
            raise AttributeError("x and y must be [d] or [n,d] dimension")
        # if the shapes are 1 dimensionals add one axis
        if len(x.shape) < 2:
            x = x.unsqueeze(0)
            y = y.unsqueeze(0)
        return torch.norm(x - y, p=self.p, dim=1)

    def compute_distance(self, embedding, indices):
        return torch.norm(embedding[indices[0]] - embedding[indices[1]], p=self.p)

    def distance_matrix(self, embedding, anchor=None):
        if anchor is None:
            anchor = embedding
        return torch.cdist(embedding, anchor, p=self.p)

    def __str__(self):
        return f"Lp(p={self.p})"

    def compute_mat(self, query_emb, ref_emb):
        return self.wrapped_distance(query_emb, ref_emb)

    def pairwise_distance(self, query_emb, ref_emb):
        return self.wrapped_distance.pairwise_distance(query_emb, ref_emb)


class EuclideanDistance(LpDistance):
    def __init__(self, **kwargs):
        super().__init__(p=2, **kwargs)

    def __str__(self):
        return f"Euclidean"


class CosineDistance(DistanceBase):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # assert normalization is True, "Cosine distance requires normalization" and remove normalization from kwargs
        normalize_embeddings = kwargs['normalize_embeddings']
        if not normalize_embeddings:
            print(
                "WARNING: Cosine distance requires normalize_embeddings to be True, the model is not normalizing embeddings")
        kwargs = {k: v for k, v in kwargs.items() if k != 'normalize_embeddings'}
        self.wrapped_distance = Cosine_pml(**kwargs)

    def distance_pair(self, x, y):
        # normalize x and y
        x = torch.nn.functional.normalize(x, dim=-1)
        y = torch.nn.functional.normalize(y, dim=-1)
        return 1 - torch.nn.functional.cosine_similarity(x, y)

    def compute_distance(self, embedding, indices):
        # normalize embedding
        embedding = torch.nn.functional.normalize(embedding, dim=-1)
        return 1 - torch.nn.functional.cosine_similarity(embedding[indices[0]], embedding[indices[1]])

    def distance_matrix(self, embedding, anchor=None):
        # normalize embedding
        embedding = torch.nn.functional.normalize(embedding, dim=-1)
        if anchor is None:
            anchor = embedding
        anchor = torch.nn.functional.normalize(anchor, dim=-1)
        return 1 - torch.nn.functional.cosine_similarity(embedding.unsqueeze(1), anchor.unsqueeze(0), dim=-1)

    def compute_mat(self, query_emb, ref_emb):
        return self.wrapped_distance(query_emb, ref_emb)

    def pairwise_distance(self, query_emb, ref_emb):
        return self.wrapped_distance.pairwise_distance(query_emb, ref_emb)

    def __str__(self):
        return "Cosine"
