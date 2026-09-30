# copied and adapted from sw-gong/spiralnet_plus
import torch
import torch.nn as nn
from torch_geometric.utils import to_dense_batch


class SpiralConv(nn.Module):
    def __init__(self, in_channels, out_channels, indices, dim=1):
        super(SpiralConv, self).__init__()
        self.dim = dim
        # self.in0dices = indices
        self.register_buffer("indices", indices)  # Flatten the indices
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.seq_length = indices.size(1)

        self.layer = nn.Linear(in_channels * self.seq_length, out_channels)
        self.reset_parameters()

    def reset_parameters(self):
        torch.nn.init.xavier_uniform_(self.layer.weight)
        torch.nn.init.constant_(self.layer.bias, 0)

    def forward(self, x, batch=None):
        n_nodes, _ = self.indices.size()
        if batch is None:
            x = torch.index_select(x, 0, self.indices.view(-1))
            x = x.view(n_nodes, -1)
            x = self.layer(x)
        else:
            bs = max(batch) + 1  # batch size
            bs = bs.item()
            x, mask = to_dense_batch(x, batch)
            x = torch.index_select(x, self.dim, self.indices.view(-1))
            x = x.view(bs, n_nodes, -1)
            x = self.layer(x)
            x = x[mask]
        return x

    def __repr__(self):
        return '{}({}, {}, seq_length={})'.format(self.__class__.__name__,
                                                  self.in_channels,
                                                  self.out_channels,
                                                  self.seq_length)
