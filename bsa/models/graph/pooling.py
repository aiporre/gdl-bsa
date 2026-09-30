import torch
from torch import nn as nn
from torch_geometric.nn import graclus, max_pool
from torch_geometric.utils import normalized_cut
import torch_geometric.transforms as T


class MaxPoolGraclus(nn.Module):
    def __init__(self, ratio=0.5, transform=None, *args, **kwargs):
        super(MaxPoolGraclus, self).__init__()
        self.ratio = ratio
        if transform is None:
            print('Warning: No transform provided, using Cartesian coordinates by default in MaxPoolGrapclus.')
            transform = T.Cartesian(cat=False)
        self.transform = transform  # Convert to Cartesian coordinates if neededk

    def forward(self, data):
        # Apply Graclus pooling
        edge_weights = normalized_cut_2d(data.edge_index, data.pos)
        cluster = graclus(data.edge_index, weight=edge_weights)
        # Pool the node features and edge index
        data = max_pool(cluster, data, transform=self.transform)

        return data


def normalized_cut_2d(edge_index, pos):
    r, c = edge_index
    edge_attr = torch.norm(pos[r] - pos[c], dim=1)
    return normalized_cut(edge_index, edge_attr, pos.size(0))
