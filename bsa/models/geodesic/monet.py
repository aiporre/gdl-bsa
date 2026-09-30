import torch
import torch.nn as nn
from torch_geometric.nn import graclus, global_mean_pool, GMMConv, GCNConv, global_max_pool
from bsa.models.graph.pooling import MaxPoolGraclus


class MoNet(nn.Module):
    def __init__(self, signal_dim, layer_conf, downsize_dim=16, normalize=True,pseudo_dim=2, transform=None, *args, **kwargs):
        super(MoNet, self).__init__()
        self.signal_dim = signal_dim
        self.backbone_conf = layer_conf[0]  # Example: [(64, 3, 0.5),], number of channels = 64, kernel_size = 3, ratio of pooling = 0.5
        self.output_dense_conf = layer_conf[1]  # Example: [512, 256, embedding_dim]
        self.downsize_dim = downsize_dim
        self.normalize = normalize
        self.pseudo_dim = pseudo_dim
        self.use_dense_bn = kwargs.get("use_dense_bn", False)
        dropout_rate = kwargs.get("dropout", 0.5)
        # global pooling
        self.global_pool = kwargs.get("global_pool", None)
        if self.global_pool is None:
            self.global_pool = "mean_max"

        # if transform == "polar":
        #     from bsa.models.graph.graph_transforms import PolarCoordinatesTransformer
        #     transform = PolarCoordinatesTransformer()
        # elif transform == "cartesian":
        #     from torch_geometric.transforms import Cartesian
        #     transform = Cartesian(cat=False)

        # Downsize the input signal dimension
        assert self.signal_dim > 0, "Input signal dimension must be greater than 0"
        if downsize_dim >0:
            self.downsize = nn.Linear(self.signal_dim, self.downsize_dim)
        else:
            self.downsize = nn.Identity()
            self.downsize_dim = self.signal_dim


        # Create the MoNet layers
        self.monet_layers = nn.ModuleList()
        in_channels = self.downsize_dim
        for i, _layer_conf in enumerate(self.backbone_conf):
            out_channels = _layer_conf[0]
            kernel_size = _layer_conf[1]
            self.monet_layers.append(GMMConv(in_channels, out_channels, dim=self.pseudo_dim, kernel_size=kernel_size))
            # self.monet_layers.append(GCNConv(in_channels, out_channels))
            # add relu
            self.monet_layers.append(nn.ReLU())
            # add MaxPoolGraclus layer if not the last layer
            if i < len(self.backbone_conf) - 1 and len(_layer_conf)> 2:
                self.monet_layers.append(MaxPoolGraclus(ratio=_layer_conf[2], transform=transform))
            in_channels = out_channels


        # Output dense layer
        output_dense_layers = nn.ModuleList()
        if self.global_pool == "mean_max":
            in_channels = 2 * in_channels
        else:
            in_channels = in_channels

        for i, _layer_conf in enumerate(self.output_dense_conf):
            out_channels = _layer_conf
            output_dense_layers.append(nn.Linear(in_channels, out_channels))
            if i < len(self.output_dense_conf) - 1:
                if self.use_dense_bn:
                    output_dense_layers.append(nn.BatchNorm1d(out_channels))
                output_dense_layers.append(nn.ReLU())
                output_dense_layers.append(nn.Dropout(p=dropout_rate))
            in_channels = out_channels
        self.output_dense = nn.Sequential(*output_dense_layers)
        # for getting embeddings from an intermediate layer
        self.embeddings = None
        self.hook = None

    def forward(self, _data, get_embeddings=False):
        data = _data.clone()

        x, edge_index, batch = data.x, data.edge_index, data.batch if hasattr(data, 'batch') else None
        x = self.downsize(x).relu()
        data.x = x

        for i, layer in enumerate(self.monet_layers):
            if isinstance(layer, MaxPoolGraclus):
                data = layer(data)
            elif isinstance(layer, GMMConv):
            # elif isinstance(layer, GCNConv):
            # if isinstance(layer, GMMConv):
                # use the adj if edge_index is none
                data.x = layer(data.x, data.edge_index, data.edge_attr)
                # data.x = layer(x = data.x,edge_index= data.edge_index) #, data.edge_attr)
            elif isinstance(layer, nn.ReLU):
                data.x = layer(data.x)
            else:
                raise ValueError(f"Unknown layer type: {type(layer)}")
        # avg poolin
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
