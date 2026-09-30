# base on pyg examples site: https://github.com/pyg-team/pytorch_geometric/blob/36aed7c28140a54f27aea6c2429636ff0d1c84b8/examples/point_transformer_classification.py

import torch
import torch_geometric
from torch import nn
from torch_geometric.nn import PointTransformerConv, MLP
from torch_geometric.nn import fps, global_mean_pool, global_max_pool, knn, knn_graph
from torch_geometric.utils import scatter
from torch_geometric.nn import MessagePassing
from torch_cluster import knn_graph


class TransformerBlock(torch.nn.Module):
    def __init__(self, in_channels, out_channels, k=16):
        super().__init__()
        self.k = k
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.lin_in = torch.nn.Linear(self.in_channels, self.in_channels)
        self.lin_out = torch.nn.Linear(self.out_channels, self.out_channels)
        self.pos_mlp = MLP([3, 64, self.out_channels], norm=None, plain_last=False)

        self.attn_mlp = MLP([self.out_channels, 64, self.out_channels], norm=None, plain_last=False)
        # self.pos_mlp = torch.nn.Sequential(
        #     torch.nn.Linear(3, 64),
        #     torch.nn.ReLU(),
        #     torch.nn.Linear(64, self.out_channels),
        # )
        #
        # self.attn_mlp = torch.nn.Sequential(
        #     torch.nn.Linear(self.out_channels, 64),
        #     torch.nn.ReLU(),
        #     torch.nn.Linear(64, self.out_channels),
        # )

        self.transformer = PointTransformerConv(self.in_channels, self.out_channels,
                                                pos_nn=self.pos_mlp,
                                                attn_nn=self.attn_mlp, )

    def forward(self, x, pos, edge_index):
        # residual = x
        x = self.lin_in(x).relu()
        x = self.transformer(x, pos, edge_index)
        x = self.lin_out(x).relu()
        # return x + residual
        return x


class TransitionDown(nn.Module):
    def __init__(self, in_channels, out_channels, ratio=0.25, k=16):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.k = k
        self.ratio = ratio
        # self.mlp = torch.nn.Sequential(
        #     torch.nn.Linear(self.in_channels, self.out_channels),
        # )
        self.mlp = MLP([self.in_channels, self.out_channels], plain_last=False)

    def forward(self, x, pos, batch):
        # samplis fps
        clusters = fps(pos, ratio=self.ratio, batch=batch)  # sample points
        # knn graph
        sub_batch = batch[clusters] if batch is not None else None

        id_k_nbrs = knn(pos, pos[clusters], k=self.k, batch_x=batch, batch_y=sub_batch)

        # get new features with transformer
        x = self.mlp(x)

        # max pool
        x_out = scatter(x[id_k_nbrs[1]], index=id_k_nbrs[0], dim=0, dim_size=clusters.size(0), reduce='max')

        # keep max pooled clusters
        new_pos, new_out = pos[clusters], x_out
        return new_out, new_pos, sub_batch


class PointNetTransformers(torch.nn.Module):
    def __init__(self, signal_dim, layer_conf=None, downsize_dim=64, k=16, normalize=True, *args, **kwargs):
        super().__init__()
        if signal_dim == 0: # TODO this is redundant should be handled outside
            signal_dim = 1
        self.signal_dim = signal_dim
        self.downsize_dim = downsize_dim
        self.layer_conf = layer_conf
        self.k = k
        self.normalize = normalize
        self.use_dense_bn = kwargs.get("use_dense_bn", False)
        dropout_rate = kwargs.get("dropout", 0.5)
        self.global_pool = kwargs.get("global_pool", None)
        if self.global_pool is None:
            self.global_pool = "mean"

        # first block is the downsize block
        assert self.signal_dim > 0, "signal_dim must be > 0, if no features are used set to 1"
        if self.downsize_dim == 0:
            self.downsize = torch.nn.Identity()
            self.downsize_dim = self.signal_dim
        else:
            self.downsize = torch.nn.Sequential(
                torch.nn.Linear(self.signal_dim, self.downsize_dim),
                torch.nn.BatchNorm1d(self.downsize_dim),
                torch.nn.ReLU(),
            )

        self.first_transformer = TransformerBlock(in_channels=self.downsize_dim,
                                                  out_channels=self.downsize_dim)
        # second is the backbone block
        # takes the tuples (output_dim, k neighbors)
        backbone_conf = [c for c in self.layer_conf if isinstance(c, tuple)]
        # backbone layers
        self.transformers_down = torch.nn.ModuleList()
        self.transition_down = torch.nn.ModuleList()
        in_dim = self.downsize_dim
        for idx in range(len(backbone_conf)):
            k = backbone_conf[idx][1]
            out_dim = backbone_conf[idx][0]
            self.transition_down.append(
                TransitionDown(in_channels=in_dim,
                               out_channels=out_dim, k=k))

            self.transformers_down.append(
                TransformerBlock(in_channels=out_dim,
                                 out_channels=out_dim))
            in_dim = out_dim
        self.backbone_output_dim = in_dim
        # output_dense
        dense_conf = []
        for c in reversed(layer_conf):
            if isinstance(c, int):
                dense_conf.append(c)
            if isinstance(c, tuple):
                break
        dense_conf = list(reversed(dense_conf))
        if len(dense_conf) > 0:
            nn_list = torch.nn.ModuleList()
            for i in range(len(dense_conf)):
                if i == 0:
                    nn_list.append(torch.nn.Linear(in_features=self.backbone_output_dim, out_features=dense_conf[i]))
                else:
                    nn_list.append(torch.nn.Linear(in_features=dense_conf[i - 1], out_features=dense_conf[i]))
                if i < len(dense_conf) - 1:
                    if self.use_dense_bn:
                        nn_list.append(nn.BatchNorm1d(dense_conf[i]))
                    nn_list.append(torch.nn.ReLU())
                    nn_list.append(nn.Dropout(dropout_rate))
            self.output_dense = torch.nn.Sequential(*nn_list)
        else:
            # dense is a by pass
            print('Warning the dense layer is a by pass no dense config detected.')
            self.output_dense = torch.nn.Identity()

        # hook for embeddings
        self.embeddings = None
        self.hook = None

    # def forward(self, x, pos, batch=None):
    def forward(self, data, get_embeddings=False):
        x, pos, batch = data.x, data.pos, data.batch
        # is x none?

        #x = x if x is not None else torch.ones((pos.size(0), self.signal_dim), device=pos.device)
        if x is None:
            raise ValueError("Input x cannot be None. "
                             "Set features to  'ones' and mandage in getitem of datasets (for devs).")


        # downsize
        x = self.downsize(x)
        edge_index = knn_graph(x=pos, k=self.k, batch=batch)
        x = self.first_transformer(x, pos, edge_index)

        # backbone
        for i in range(len(self.transition_down)):
            x, pos, batch = self.transition_down[i](x, pos, batch)
            edge_index = knn_graph(x=pos, k=self.k, batch=batch)
            x = self.transformers_down[i](x, pos, edge_index)
        # dense down with pooling avg
        if self.global_pool == "mean":
            x = global_mean_pool(x, batch)
        elif self.global_pool == "max":
            x = global_max_pool(x, batch)
        elif self.global_pool == "mean_max":
            x_mean = global_mean_pool(x, batch)
            x_max = global_max_pool(x, batch)
            x = torch.cat([x_mean, x_max], dim=-1)
        else:
            raise ValueError(f"Unknown global pooling type: {self.global_pool}")
        x = self.output_dense(x)
        if self.normalize:
            x = torch.nn.functional.normalize(x, p=2, dim=-1)
        if get_embeddings:
            # this overwrites the embeddings with the values of the hook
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


# implemnation pytorch geometric from examles, bases on..
class PointNetLayer(MessagePassing):
    def __init__(self, in_channels: int, out_channels: int):
        # Message passing with "max" aggregation.
        super().__init__(aggr='max')

        # Initialization of the MLP:
        # Here, the number of input features correspond to the hidden
        # node dimensionality plus point dimensionality (=3).
        self.mlp = nn.Sequential(
            nn.Linear(in_channels + 3, out_channels),
            nn.ReLU(),
            nn.Linear(out_channels, out_channels),
        )

    def forward(self,
                h: torch.Tensor,
                pos: torch.Tensor,
                edge_index: torch.Tensor,
                ) -> torch.Tensor:
        # Start propagating messages.
        return self.propagate(edge_index, h=h, pos=pos)

    def message(self,
                h_j: torch.Tensor,
                pos_j: torch.Tensor,
                pos_i: torch.Tensor,
                ) -> torch.Tensor:
        # h_j: The features of neighbors as shape [num_edges, in_channels]
        # pos_j: The position of neighbors as shape [num_edges, 3]
        # pos_i: The central node position as shape [num_edges, 3]

        edge_feat = torch.cat([h_j, pos_j - pos_i], dim=-1)
        return self.mlp(edge_feat)


class PointNetA(torch.nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1 = PointNetLayer(3, 32)
        self.conv2 = PointNetLayer(32, 32)
        self.classifier = nn.Linear(32, 64)
        # self.transformer = T.Compose([KNNGraph(k=16)])

    def forward(self, data: torch_geometric.data.Data, get_embeddings=None
                ) -> torch.Tensor:
        edge_index = knn_graph(data.pos, k=16, batch=data.batch)
        pos, batch = data.pos, data.batch
        # Transform the data using KNNGraph

        # Perform two-layers of message passing:
        h = self.conv1(h=pos, pos=pos, edge_index=edge_index)
        h = h.relu()
        h = self.conv2(h=h, pos=pos, edge_index=edge_index)
        h = h.relu()

        # Global Pooling:
        h = global_max_pool(h, batch)  # [num_examples, hidden_channels]
        # Classifier:
        return self.classifier(h)
