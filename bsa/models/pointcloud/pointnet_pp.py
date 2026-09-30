import os.path as osp

import torch
import torch.nn.functional as F

import torch_geometric.transforms as T
from torch_geometric.datasets import ModelNet
from torch_geometric.loader import DataLoader
from torch_geometric.nn import MLP, PointNetConv, fps, global_max_pool, radius
from torch_geometric.typing import WITH_TORCH_CLUSTER
from torch_geometric.datasets import GeometricShapes

if not WITH_TORCH_CLUSTER:
    quit("This example requires 'torch-cluster'")


class SAModule(torch.nn.Module):
    def __init__(self, ratio, r, nn):
        super().__init__()
        self.ratio = ratio
        self.r = r
        self.conv = PointNetConv(nn, add_self_loops=False)

    def forward(self, x, pos, batch):
        idx = fps(pos, batch, ratio=self.ratio)
        row, col = radius(pos, pos[idx], self.r, batch, batch[idx],
                          max_num_neighbors=64)
        edge_index = torch.stack([col, row], dim=0)
        x_dst = None if x is None else x[idx]
        x = self.conv((x, x_dst), (pos, pos[idx]), edge_index)
        pos, batch = pos[idx], batch[idx]
        return x, pos, batch


class GlobalSAModule(torch.nn.Module):
    def __init__(self, nn):
        super().__init__()
        self.nn = nn

    def forward(self, x, pos, batch):
        x = self.nn(torch.cat([x, pos], dim=1))
        x = global_max_pool(x, batch)
        pos = pos.new_zeros((x.size(0), 3))
        batch = torch.arange(x.size(0), device=batch.device)
        return x, pos, batch


class PointNetPP(torch.nn.Module):
    """PointNet++ model for point cloud feature extraction.


    Note that the correct configuration to process point clouds depends on the only coordinates
    is feature = None, so signal_dim=0, downsize_dim=0.
    if feateure = coords, then signal_dim=3, downsize_dim can be 0 or any other value.
    if features = shot, then the signal_dim =544. and downsize_dim can be 0 or any other value.
    TODO: there is special case you can put signal_dim=0 and then downsize_dim=0, then anyway put features to 'coords'
    this will work since SA module will process anyway the x if not None. In other words signal_dim=0 means features are processed as 3 dimensions.
    TODO: This is a bug!
    """
    def __init__(self, signal_dim, layer_conf=None, downsize_dim=64, k=16, normalize=True, *args, **kwargs):
        super().__init__()
        self.signal_dim = signal_dim # if zero means that features=None, so self.downsize would be None meaning no signal
        self.downsize_dim = downsize_dim # downsize_dim 0 means no downsize, so self.downsize would be Identity

        self.k = k
        self.layer_conf = [(32, 2), 128, 64] if layer_conf is None else layer_conf
        self.normalize = normalize
        self.use_dense_bn = kwargs.get("use_dense_bn", False)
        dropout_rate = kwargs.get("dropout", 0.5)

        if self.signal_dim == 0:
            self.downsize = None
            self.downsize_dim = 0
        else:
            if self.downsize_dim == 0:
                self.downsize = torch.nn.Identity()
                self.downsize_dim = self.signal_dim
            else:
                self.downsize = torch.nn.Sequential(
                    torch.nn.Linear(self.signal_dim, self.downsize_dim),
                    torch.nn.ReLU(),
                )
        # backbone layers
        self.sa_modules = torch.nn.ModuleList()
        in_dim = self.downsize_dim
        backbone_conf = [c for c in self.layer_conf if isinstance(c, tuple)]
        r_base = 0.1
        first_layer = True
        for idx in range(len(backbone_conf)):
            if len(backbone_conf[idx]) == 3:
                ratio = backbone_conf[idx][1]
                r = backbone_conf[idx][2]
            elif len(backbone_conf[idx]) == 2:
                k = backbone_conf[idx][1]
                ratio = 1 / k
                r = r_base * k
            else:
                raise ValueError("Each backbone configuration tuple must have 2 or 3 elements.")

            out_dim = backbone_conf[idx][0]
            if first_layer:
                if self.downsize is not None:
                    self.sa_modules.append(SAModule(ratio, r,
                                                    MLP([in_dim + 3, out_dim, out_dim, out_dim * 2])))
                else:
                    # the downsze is none then the x will be none and then in dim would be the position
                    # wihcih is 3, so ne need to ad the 3 again.
                    self.sa_modules.append(SAModule(ratio, r,
                                                    MLP([ 3, out_dim, out_dim, out_dim * 2])))
            else:
                self.sa_modules.append(SAModule(ratio, r,
                                                MLP([in_dim + 3, out_dim, out_dim, out_dim * 2])))
            in_dim = out_dim * 2
            first_layer = False

        # Input channels account for both `pos` and node features.
        # self.sa1_module = SAModule(0.5, 0.2, MLP([3, 64, 64, 128]))
        # self.sa2_module = SAModule(0.25, 0.4, MLP([128 + 3, 128, 128, 256]))
        dense_conf = []
        for c in reversed(layer_conf):
            if isinstance(c, int):
                dense_conf.append(c)
            if isinstance(c, tuple):
                break
        dense_conf = list(reversed(dense_conf))
        assert len(dense_conf) > 0, "Dense configuration must contain at least one integer."

        self.global_sa = GlobalSAModule(MLP([in_dim + 3, 256, 512, dense_conf[0]]))
        if self.use_dense_bn:
            self.output_dense = MLP(dense_conf, dropout=dropout_rate, norm="batch_norm", bias=False)
        else:
            self.output_dense = MLP(dense_conf, dropout=dropout_rate)
        # hook for embeddings
        self.embeddings = None
        self.hook = None

    def forward(self, data, get_embeddings=False):
        x, pos, batch = (None, data.pos, data.batch) # TODO this is allways ignoring the features!!

        # downsize
        if self.downsize is not None:
            x = self.downsize(data.x)

        for i in range(len(self.sa_modules)):
            sa_module = self.sa_modules[i]
            x, pos, batch = sa_module(x, pos, batch)
        x, pos, batch = self.global_sa(x, pos, batch)
        x = self.output_dense(x)
        if self.normalize:
            x = F.normalize(x, p=2., dim=-1)
        if get_embeddings and self.embeddings is not None:
            x = self.embeddings
        return x

    def config_embeddings(self, layer_name):
        """
        register a forward hook to get the embeddings from a specific layer.

        """

        def get_embeddings_hook(module, input, output):
            self.embeddings = output

        is_layer_name_in = False
        for name, layer in self.named_modules():
            if name == layer_name:
                is_layer_name_in = True
                break
        assert is_layer_name_in, f"Layer {layer_name} not found in the model. Available layers: {[name for name, _ in self.named_modules()]}"

        hook = layer.register_forward_hook(get_embeddings_hook)
        self.hook = hook
        return hook
