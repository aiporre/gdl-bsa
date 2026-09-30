import torch
import torch.nn as nn
from torch_geometric.nn import global_mean_pool, global_max_pool
from torch_geometric.nn import SplineConv
import torch_geometric.transforms as T

from bsa.models.graph.pooling import MaxPoolGraclus


class SplineCNN(nn.Module):
    def __init__(self, signal_dim, layer_conf, downsize_dim=16, normalize=True, degree=2, open_spline=False,
                 pseudo_dim=3, *args, **kwargs):
        super(SplineCNN, self).__init__()
        self.signal_dim = signal_dim
        self.backbone_conf = layer_conf[
            0]  # Example: [(64, 5, 0.5)], outchannes = 64, kernel size = 5, ratio of pooling = 0.5
        self.output_dense_conf = layer_conf[1]  # Example: [512, 256, embedding_dim]
        self.downsize_dim = downsize_dim
        self.normalize = normalize
        self.degree = degree
        self.open_spline = open_spline
        self.pseudo_dim = pseudo_dim

        # global pooling flag: "mean", "max", or "mean_max"
        self.global_pool = kwargs.get("global_pool", None)
        if self.global_pool is None:
            self.global_pool = "mean_max"
        if self.global_pool not in ("mean", "max", "mean_max"):
            raise ValueError(f"Unknown global_pool value: {self.global_pool}. Use 'mean', 'max' or 'mean_max'.")

        # Downsize the input signal dimension
        if self.downsize_dim == 0:
            self.downsize_dim = self.signal_dim
            self.downsize = nn.Identity()
        else:
            self.downsize = nn.Linear(self.signal_dim, self.downsize_dim)
        dropout_rate = kwargs.get("dropout", 0.5)
        self.use_dense_bn = kwargs.get("use_dense_bn", False)

        # Create the SplineConv layers
        self.spline_layers = nn.ModuleList()
        in_channels = self.downsize_dim
        # there are pools between the spline layers, so we need to keep track of the in_channels
        for i, layer_conf in enumerate(self.backbone_conf):
            out_channels = layer_conf[0]
            kernel_size = layer_conf[1]
            self.spline_layers.append(
                SplineConv(in_channels, out_channels, dim=self.pseudo_dim, kernel_size=kernel_size,
                           is_open_spline=self.open_spline, degree=self.degree)  # SplineConv expects edge_index and pos
            )
            self.spline_layers.append(nn.ReLU())
            if len(layer_conf) > 2:
                ratio_pool = layer_conf[2]
                self.spline_layers.append(MaxPoolGraclus(ratio=ratio_pool))
            in_channels = out_channels

        # Output dense layer
        output_dense_layers = nn.ModuleList()
        if self.global_pool == "mean_max":
            in_channels = 2 * in_channels  # after global max and mean pool
        else:
            in_channels = in_channels

        for i, layer_conf in enumerate(self.output_dense_conf):
            out_channels = layer_conf
            output_dense_layers.append(nn.Linear(in_channels, out_channels))
            if i < len(self.output_dense_conf) - 1:
                if self.use_dense_bn:
                    output_dense_layers.append(nn.BatchNorm1d(out_channels))
                output_dense_layers.append(nn.ReLU())
                output_dense_layers.append(nn.Dropout(p=dropout_rate))
            in_channels = out_channels
        self.output_dense = nn.Sequential(*output_dense_layers)
        # self._transform = T.Cartesian(cat=False)  # Convert to Cartesian coordinates if needed

        self.embeddings = None
        self.hook = None

    def forward(self, _data, get_embeddings=False):
        data = _data.clone()
        x, edge_index, batch = data.x, data.edge_index, data.batch if hasattr(data, 'batch') else None
        x = self.downsize(x).relu()
        data.x = x
        # check if edge_attr is None, if so, create it
        # if data.edge_attr is None:
        #     data = self._transform(data)

        for i, layer in enumerate(self.spline_layers):
            if isinstance(layer, MaxPoolGraclus):
                data = layer(data)
            elif isinstance(layer, SplineConv):
                # SplineConv expects edge_index and pos
                data.x = layer(data.x, data.edge_index, data.edge_attr)
            elif isinstance(layer, nn.ReLU):
                data.x = layer(data.x)
            else:
                raise ValueError(f"Unknown layer type: {type(layer)}")
        # compute the global max pool
        batch = data.batch if hasattr(data, 'batch') else None

        # apply configured global pooling
        if self.global_pool == "mean":
            x = global_mean_pool(data.x, data.batch)
        elif self.global_pool == "max":
            x = global_max_pool(data.x, data.batch)
        elif self.global_pool == "mean_max":
            x_mean = global_mean_pool(data.x, data.batch)
            x_max = global_max_pool(data.x, data.batch)
            x = torch.cat([x_mean, x_max], dim=-1)
        else:
            raise ValueError(f"Unknown global pooling type: {self.global_pool}")

        x = self.output_dense(x)

        if get_embeddings:
            x = self.embeddings

        if self.normalize:
            x = torch.nn.functional.normalize(x, p=2, dim=-1)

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
