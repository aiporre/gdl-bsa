# implement a Graph Convolutional Network (GCN) model
import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv, global_mean_pool, global_max_pool


class ConvBlock(nn.Module):
    """
     skip connection from Tang and Qui, 2021
    """

    def __init__(self, in_channels, out_channels):
        super(ConvBlock, self).__init__()
        self.conv1 = GCNConv(in_channels, out_channels)
        self.relu = nn.ReLU()

    def forward(self, x, edge_index):
        self.conv1(x, edge_index)
        x = self.relu(x)
        return x


class DenselyConnectedConv(nn.Module):
    """
    Densely connected convolutional layer
    """

    def __init__(self, num_channels, num_layers=5, global_pool="mean"):
        super(DenselyConnectedConv, self).__init__()
        self.num_channels = num_channels
        self.num_layers = num_layers
        self.convs = nn.ModuleList()
        self.global_pool = global_pool
        for i in range(num_layers):
            in_channels = num_channels * (i + 1)
            self.convs.append(GCNConv(in_channels, num_channels))

        self.output_dim = num_channels * (num_layers + 1)

    def forward(self, x, edge_index, batch=None):
        res = x
        for i in range(self.num_layers):
            x = self.convs[i](res, edge_index)

            res = torch.cat([res, x], dim=-1)  # concatenate the input
        # compute the mean of features across nodes
        if self.global_pool == "mean":
            x = global_mean_pool(res, batch)
        elif self.global_pool == "max":
            x = global_max_pool(res, batch)
        elif self.global_pool == "mean_max":
            x_mean = global_mean_pool(res, batch)
            x_max = global_max_pool(res, batch)
            x = torch.cat([x_mean, x_max], dim=-1)
        else:
            raise ValueError(f"Unknown global pooling type: {self.global_pool}")
        return x


class GCN(nn.Module):
    def __init__(self, signal_dim, layer_conf, downsize_dim=16, normalize=True, *args, **kwargs):
        super(GCN, self).__init__()
        self.signal_dim = signal_dim
        self.layer_conf = layer_conf  # example [(64, 5), (512, 256, embedding_dim)]
        self.global_pool = kwargs.get("global_pool", None)
        if self.global_pool is None:
            self.global_pool = "mean"
        # 64 channles = tau, and 5 layers in the backbone, and 512, 256, embedding_dim in the output dense layers
        # this means that the densely connected convolutional layer will have 64 * 5 = 320 channels in the output
        # and the output dense layers will have 512, 256, embedding_dim channels
        # the downsize_dim is the dimension of the input signal after downsize
        self.downsize_dim = downsize_dim
        self.normalize = normalize
        # TODO: use dropout in the dense layers in GCN model

        self.backbone_config = self.layer_conf[0]
        self.output_dense_config = self.layer_conf[1]

        # downsize the input signal dimension
        self.downsize = nn.Linear(self.signal_dim, self.downsize_dim)

        # create the GCN layers
        num_channels, num_layers = self.backbone_config
        self.first_gcn = GCNConv(self.downsize_dim, num_channels)
        self.densely_connected_conv = DenselyConnectedConv(num_channels, num_layers, global_pool=self.global_pool)

        # create the output dense layers
        output_dense_layers = nn.ModuleList()
        in_channels = self.densely_connected_conv.output_dim
        if self.global_pool == "mean_max":
            in_channels = 2 * in_channels

        for i, out_channels in enumerate(self.output_dense_config):
            output_dense_layers.append(nn.Linear(in_channels, out_channels))
            if i < len(self.output_dense_config) - 1:  # except for the last layer
                output_dense_layers.append(nn.BatchNorm1d(out_channels))
                output_dense_layers.append(nn.ReLU())
                output_dense_layers.append(nn.Dropout(p=0.5))
            in_channels = out_channels

        self.output_dense = nn.Sequential(*output_dense_layers)

        # placeholder for embeddings
        self.embeddings = None
        self.hook = None

    def forward(self, data, get_embeddings=False):
        x = data.x
        edge_index = data.edge_index
        batch = data.batch if hasattr(data, 'batch') else None

        # downsize the input signal dimension
        x = self.downsize(x).relu()

        # apply the densely connected convolutional layers
        x = self.first_gcn(x, edge_index).relu()
        x = self.densely_connected_conv(x, edge_index, batch)

        # apply the output dense layers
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

if __name__ == "__main__":
    # test the GCN model
    from torch_geometric.data import Data, Batch

    # create a simple graph data
    x = torch.randn((10, 32))  # 10 nodes with 32-dimensional features
    edge_index = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 2],
                               [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 2, 0]], dtype=torch.long)
    data = Data(x=x, edge_index=edge_index)

    # create a batch of graphs
    batch = Batch.from_data_list([data, data])

    # define the GCN model
    layer_conf = [(64, 5), (512, 256, 128)]  # example configuration
    model = GCN(signal_dim=32, layer_conf=layer_conf)

    # forward pass
    out = model(batch)
    print("Output shape:", out.shape)  # should be (2, 128) for the batch of 2 graphs
