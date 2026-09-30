import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool, global_max_pool
from torch_scatter import scatter_add

from bsa.spiralnet.layers import SpiralConv


class Pool(nn.Module):
    def __init__(self, dim=1):
        super(Pool, self).__init__()
        self.dim = dim

    def forward(self, x, trans, batch=None):
        if batch is None:
            row, col = trans._indices()
            value = trans._values().unsqueeze(-1)
            out = torch.index_select(x, self.dim, col) * value
            out = scatter_add(out, row, self.dim, dim_size=trans.size(0))
            return out, None
        else:
            num_graphs = int(batch.max().item()) + 1
            num_nodes_in_batch, num_feats = x.shape
            num_nodes_in_graph = num_nodes_in_batch // num_graphs
            num_nodes_pooling = trans.size(0)
            # reshape in batches
            x_b = x.view(num_graphs, num_nodes_in_graph, num_feats)

            # sparse multiplicaitonof the weights
            # transformation = [M, N], N=nodes in the graph, D=dimensions of feat
            # X_b = [B, N, D]
            # make X_b = trans (x) X_b
            # pooling with batch: apply the single-graph transform `trans` to each graph in the batch
            # print('Trans',  trans)
            # print('trans tytpe', type(trans))
            trans_dense = trans.to_dense()
            x_b = torch.matmul(trans_dense, x_b)
            # back to concat batch
            x_b = x_b.view(num_graphs * num_nodes_pooling, num_feats)
            # compute the batch new,
            batch = torch.arange(
                num_graphs, device=x.device).repeat(num_nodes_pooling)
            return x_b, batch


class SpiralNetBase(nn.Module):
    def __init__(self):
        super(SpiralNetBase, self).__init__()
        self.hook = None
        self.embeddings = None

    def forward(self, data, get_embeddings=False):
        raise NotImplementedError("Subclasses must implement forward() to define the model's forward pass.")

    def reset_parameters(self):
        raise NotImplementedError("Subclasses must implement reset_parameters() to initialize model parameters.")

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


class SpiralNetPP(SpiralNetBase):
    def __init__(self, signal_dim, layer_conf, downsize_dim=16, normalize=True, spiral_indices_list=None,
                 *args, **kwargs):
        super(SpiralNetPP, self).__init__()
        assert spiral_indices_list is not None, "Spiral indices must be provided"
        self.signal_dim = signal_dim
        self.layer_conf = layer_conf
        self.downsize_dim = downsize_dim
        self.normalize = normalize
        self.use_dense_bn = kwargs.get("use_dense_bn", False)
        self.dropout_rate = kwargs.get("dropout", 0.5)
        self.is_classification_head = kwargs.get("classification", False)
        self.global_pool = kwargs.get("global_pool", None)
        if self.global_pool is None:
            self.global_pool = 'mean_max'  # default

        self.spiral_indices_list = spiral_indices_list
        self.fc0 = nn.Linear(self.signal_dim, self.downsize_dim)
        self.conv1 = SpiralConv(self.downsize_dim, 32, spiral_indices_list)
        self.bn1 = nn.BatchNorm1d(32) if self.use_dense_bn else nn.Identity()
        self.conv2 = SpiralConv(32, 64, spiral_indices_list)
        self.bn2 = nn.BatchNorm1d(64) if self.use_dense_bn else nn.Identity()
        self.conv3 = SpiralConv(64, 128, spiral_indices_list)
        self.bn3 = nn.BatchNorm1d(128) if self.use_dense_bn else nn.Identity()
        if self.global_pool == 'mean_max':
            self.fc1 = nn.Linear(128 * 2, 256)
            self.fcbn1 = nn.BatchNorm1d(256) if self.use_dense_bn else nn.Identity()
        else:
            self.fc1 = nn.Linear(128, 256)
            self.fcbn1 = nn.BatchNorm1d(256) if self.use_dense_bn else nn.Identity()
        # embedding dimension
        self.embedding_dimension = 64

        self.fc2 = nn.Linear(256, self.embedding_dimension)
        if self.is_classification_head:
            num_classes = kwargs["num_classes"]
            self.fc3 = nn.Linear(self.embedding_dimension, num_classes)
        self.reset_parameters()

    def reset_parameters(self):
        self.conv1.reset_parameters()
        self.conv2.reset_parameters()
        self.conv3.reset_parameters()
        nn.init.xavier_uniform_(self.fc0.weight, gain=1)
        nn.init.xavier_uniform_(self.fc1.weight, gain=1)
        nn.init.xavier_uniform_(self.fc2.weight, gain=1)
        nn.init.constant_(self.fc0.bias, 0)
        nn.init.constant_(self.fc1.bias, 0)
        nn.init.constant_(self.fc2.bias, 0)
        if self.is_classification_head:
            nn.init.xavier_uniform_(self.fc3.weight, gain=1)
            nn.init.constant_(self.fc3.bias, 0)

    def forward(self, data, get_embeddings=False):
        x = data.x
        batch = data.batch if hasattr(data, 'batch') else None
        x = F.elu(self.fc0(x))
        x = F.elu(self.bn1(self.conv1(x, batch)))
        x = F.elu(self.bn2(self.conv2(x, batch)))
        x = F.elu(self.bn3(self.conv3(x, batch)))
        # compute the global features max over node dimensions
        if self.global_pool == 'mean_max':
            x_mean = global_mean_pool(x, batch)
            x_max = global_max_pool(x, batch)
            x = torch.cat([x_mean, x_max], dim=-1)
        elif self.global_pool == 'mean':
            x = global_mean_pool(x, batch)
        elif self.global_pool == 'max':
            x = global_max_pool(x, batch)
        else:
            raise ValueError(f"Unknown global pooling method: {self.global_pool}")
        x = F.elu(self.fcbn1(self.fc1(x)))
        x = F.dropout(x, p=self.dropout_rate, training=self.training)
        x = self.fc2(x)
        if self.is_classification_head:
            x = self.fc3(x)
        if get_embeddings:
            x = self.embeddings
        if self.normalize:
            x = F.normalize(x, p=2, dim=-1)
        return x


class SpiralNetPPDown(SpiralNetBase):
    def __init__(self, signal_dim, layer_conf, downsize_dim=16, normalize=True, spiral_indices_list=None,
                 down_transforms=None,
                 *args, **kwargs):
        super(SpiralNetPPDown, self).__init__()
        assert spiral_indices_list is not None, "Spiral indices list must be provided"
        assert down_transforms is not None, "Downsampling transforms must be provided"
        self.signal_dim = signal_dim
        self.layer_conf = layer_conf
        self.downsize_dim = downsize_dim
        self.normalize = normalize
        self.use_dense_bn = kwargs.get("use_dense_bn", False)
        self.dropout_rate = kwargs.get("dropout", 0.5)
        self.is_classification_head = kwargs.get("classification", False)
        self.global_pool = kwargs.get("global_pool", None)
        if self.global_pool is None:
            self.global_pool = 'mean_max'  # default

        # register indices non trainable parameters
        # this a harcoded model with 3 downsampling layers
        self.register_buffer("down_transforms_0", down_transforms[0])
        self.register_buffer("down_transforms_1", down_transforms[1])
        self.register_buffer("down_transforms_2", down_transforms[2])

        self.fc0 = nn.Linear(self.signal_dim, self.downsize_dim)
        self.conv1 = SpiralConv(self.downsize_dim, 32, spiral_indices_list[0])
        self.bn1 = nn.BatchNorm1d(32) if self.use_dense_bn else nn.Identity()
        self.pool1 = Pool()
        self.conv2 = SpiralConv(32, 64, spiral_indices_list[1])
        self.bn2 = nn.BatchNorm1d(64) if self.use_dense_bn else nn.Identity()
        self.pool2 = Pool()
        self.conv3 = SpiralConv(64, 128, spiral_indices_list[2])
        self.bn3 = nn.BatchNorm1d(128) if self.use_dense_bn else nn.Identity()
        self.pool3 = Pool()
        if self.global_pool == 'mean_max':
            in_dim_fc1 = 128 * 2
        else:
            in_dim_fc1 = 128
        self.fc1 = nn.Linear(in_dim_fc1, 256)
        self.fcbn1 = nn.BatchNorm1d(256) if self.use_dense_bn else nn.Identity()
        # embedding dimension
        self.embedding_dimension = 64
        self.fc2 = nn.Linear(256, self.embedding_dimension)
        if self.is_classification_head:
            num_classes = kwargs["num_classes"]
            self.fc3 = nn.Linear(self.embedding_dimension, num_classes)
        self.reset_parameters()

    def reset_parameters(self):
        self.conv1.reset_parameters()
        self.conv2.reset_parameters()
        self.conv3.reset_parameters()
        nn.init.xavier_uniform_(self.fc0.weight, gain=1)
        nn.init.xavier_uniform_(self.fc1.weight, gain=1)
        nn.init.xavier_uniform_(self.fc2.weight, gain=1)
        nn.init.constant_(self.fc0.bias, 0)
        nn.init.constant_(self.fc1.bias, 0)
        nn.init.constant_(self.fc2.bias, 0)
        if self.is_classification_head:
            nn.init.xavier_uniform_(self.fc3.weight, gain=1)
            nn.init.constant_(self.fc3.bias, 0)

    def forward(self, data, get_embeddings=False):
        x = data.x
        batch = data.batch if hasattr(data, 'batch') else None
        # first block
        x = F.elu(self.fc0(x))
        x = F.elu(self.bn1(self.conv1(x, batch)))
        x, batch = self.pool1(x, self.down_transforms_0, batch)
        # second block
        x = F.elu(self.bn2(self.conv2(x, batch)))
        x, batch = self.pool2(x, self.down_transforms_1, batch)
        # third block
        x = F.elu(self.bn3(self.conv3(x, batch)))
        x, batch = self.pool3(x, self.down_transforms_2, batch)
        # x = F.elu(self.bn1(self.pool1(self.conv1(x, batch))))
        # x = F.elu(self.bn2(self.pool2(self.conv2(x, batch))))
        # x = F.elu(self.bn3(self.pool3(self.conv3(x, batch))))
        # compute the global features max over node dimensions
        if self.global_pool == 'mean_max':
            x_mean = global_mean_pool(x, batch)
            x_max = global_max_pool(x, batch)
            x = torch.cat([x_mean, x_max], dim=-1)
        elif self.global_pool == 'mean':
            x = global_mean_pool(x, batch)
        elif self.global_pool == 'max':
            x = global_max_pool(x, batch)
        else:
            raise ValueError(f"Unknown global pooling method: {self.global_pool}")
        x = F.elu(self.fcbn1(self.fc1(x)))
        x = F.dropout(x, p=self.dropout_rate, training=self.training)
        x = self.fc2(x)
        if self.is_classification_head:
            x = self.fc3(x)

        if get_embeddings:
            x = self.embeddings

        if self.normalize:
            x = F.normalize(x, p=2, dim=-1)
        return x

class SpiralNetV5(SpiralNetBase):

    """ SpiralNet++ variant with four layers and pool"""
    def __init__(self, signal_dim, layer_conf, downsize_dim=16, normalize=True, spiral_indices_list=None,
                 down_transforms=None,
                 *args, **kwargs):

        super(SpiralNetV5, self).__init__()
        assert spiral_indices_list is not None, "Spiral indices list must be provided"
        assert down_transforms is not None, "Downsampling transforms must be provided"
        self.signal_dim = signal_dim
        self.layer_conf = layer_conf
        self.downsize_dim = downsize_dim
        self.normalize = normalize
        self.use_dense_bn = kwargs.get("use_dense_bn", False)
        self.dropout_rate = kwargs.get("dropout", 0.5)
        self.is_classification_head = kwargs.get("classification", False)
        self.global_pool = kwargs.get("global_pool", None)
        if self.global_pool is None:
            self.global_pool = 'mean_max'  # default

        # register indices non trainable parameters
        # this a harcoded model with 3 downsampling layers
        self.register_buffer("down_transforms_0", down_transforms[0])
        self.register_buffer("down_transforms_1", down_transforms[1])
        self.register_buffer("down_transforms_2", down_transforms[2])
        self.register_buffer("down_transforms_3", down_transforms[3])

        self.fc0 = nn.Linear(self.signal_dim, self.downsize_dim)
        self.conv1 = SpiralConv(self.downsize_dim, 32, spiral_indices_list[0])
        self.bn1 = nn.BatchNorm1d(32) if self.use_dense_bn else nn.Identity()
        self.pool1 = Pool()
        self.conv2 = SpiralConv(32, 64, spiral_indices_list[1])
        self.bn2 = nn.BatchNorm1d(64) if self.use_dense_bn else nn.Identity()
        self.pool2 = Pool()
        self.conv3 = SpiralConv(64, 128, spiral_indices_list[2])
        self.bn3 = nn.BatchNorm1d(128) if self.use_dense_bn else nn.Identity()
        self.pool3 = Pool()
        self.conv4 = SpiralConv(128, 256, spiral_indices_list[3])
        self.bn4 = nn.BatchNorm1d(256) if self.use_dense_bn else nn.Identity()
        self.pool4 = Pool()

        if self.global_pool == 'mean_max':
            in_dim_fc1 = 256 * 2
        else:
            in_dim_fc1 = 256
        self.fc1 = nn.Linear(in_dim_fc1, 256)
        self.fcbn1 = nn.BatchNorm1d(256) if self.use_dense_bn else nn.Identity()
        # embedding dimension
        self.embedding_dimension = 64
        self.fc2 = nn.Linear(256, self.embedding_dimension)
        if self.is_classification_head:
            num_classes = kwargs["num_classes"]
            self.fc3 = nn.Linear(self.embedding_dimension, num_classes)
        self.reset_parameters()

    def reset_parameters(self):
        self.conv1.reset_parameters()
        self.conv2.reset_parameters()
        self.conv3.reset_parameters()
        self.conv4.reset_parameters()
        nn.init.xavier_uniform_(self.fc0.weight, gain=1)
        nn.init.xavier_uniform_(self.fc1.weight, gain=1)
        nn.init.xavier_uniform_(self.fc2.weight, gain=1)
        nn.init.constant_(self.fc0.bias, 0)
        nn.init.constant_(self.fc1.bias, 0)
        nn.init.constant_(self.fc2.bias, 0)
        if self.is_classification_head:
            nn.init.xavier_uniform_(self.fc3.weight, gain=1)
            nn.init.constant_(self.fc3.bias, 0)

    def forward(self, data, get_embeddings=False):
        x = data.x
        batch = data.batch if hasattr(data, 'batch') else None
        # first block
        x = F.elu(self.fc0(x))
        x = F.elu(self.bn1(self.conv1(x, batch)))
        x, batch = self.pool1(x, self.down_transforms_0, batch)
        # second block
        x = F.elu(self.bn2(self.conv2(x, batch)))
        x, batch = self.pool2(x, self.down_transforms_1, batch)
        # third block
        x = F.elu(self.bn3(self.conv3(x, batch)))
        x, batch = self.pool3(x, self.down_transforms_2, batch)
        # forth block
        x = F.elu(self.bn4(self.conv4(x, batch)))
        x, batch = self.pool4(x, self.down_transforms_3, batch)
        # compute the global features max over node dimensions
        if self.global_pool == 'mean_max':
            x_mean = global_mean_pool(x, batch)
            x_max = global_max_pool(x, batch)
            x = torch.cat([x_mean, x_max], dim=-1)
        elif self.global_pool == 'mean':
            x = global_mean_pool(x, batch)
        elif self.global_pool == 'max':
            x = global_max_pool(x, batch)
        else:
            raise ValueError(f"Unknown global pooling method: {self.global_pool}")
        x = F.elu(self.fcbn1(self.fc1(x)))
        x = F.dropout(x, p=self.dropout_rate, training=self.training)
        x = self.fc2(x)
        if self.is_classification_head:
            x = self.fc3(x)

        if get_embeddings:
            x = self.embeddings

        if self.normalize:
            x = F.normalize(x, p=2, dim=-1)
        return x

class SpiralNetV4(SpiralNetPP):
    """SpiralNet++ variant with three laters no pool"""
    def __init__(self, signal_dim, layer_conf, downsize_dim=16, normalize=True, spiral_indices_list=None,
                 *args, **kwargs):
        super(SpiralNetV4, self).__init__(signal_dim, layer_conf,
                                          downsize_dim=downsize_dim, normalize=normalize, spiral_indices_list=spiral_indices_list,
                 *args, **kwargs)


class SpiralNetV3(SpiralNetPPDown):
    """SpirnalNet++ variant with three layers and pool"""

    def __init__(self, signal_dim, layer_conf, downsize_dim=16, normalize=True, spiral_indices_list=None,
                 down_transforms=None,
                 *args, **kwargs):
        super(SpiralNetV3, self).__init__(signal_dim, layer_conf, downsize_dim=downsize_dim,
                                          normalize=normalize, spiral_indices_list=spiral_indices_list,
                 down_transforms=down_transforms,
                 *args, **kwargs)
        self.reset_parameters()


class SpiralNetV2(SpiralNetBase):
    """ SpiralNet++ variant two layers and no pool"""

    def __init__(self, signal_dim, layer_conf, downsize_dim=16, normalize=True, spiral_indices_list=None,
                 down_transforms=None,
                 *args, **kwargs):
        super(SpiralNetV2, self).__init__()
        assert spiral_indices_list is not None, "Spiral indices must be provided"
        self.signal_dim = signal_dim
        self.layer_conf = layer_conf
        self.downsize_dim = downsize_dim
        self.normalize = normalize
        self.use_dense_bn = kwargs.get("use_dense_bn", False)
        self.dropout_rate = kwargs.get("dropout", 0.5)
        self.is_classification_head = kwargs.get("classification", False)
        self.global_pool = kwargs.get("global_pool", None)
        if self.global_pool is None:
            self.global_pool = 'mean_max'  # default

        self.spiral_indices_list = spiral_indices_list
        self.fc0 = nn.Linear(self.signal_dim, self.downsize_dim)
        self.conv1 = SpiralConv(self.downsize_dim, 32, spiral_indices_list)
        self.bn1 = nn.BatchNorm1d(32) if self.use_dense_bn else nn.Identity()
        self.conv2 = SpiralConv(32, 64, spiral_indices_list)
        self.bn2 = nn.BatchNorm1d(64) if self.use_dense_bn else nn.Identity()
        if self.global_pool == 'mean_max':
            self.fc1 = nn.Linear(64 * 2, 256)
            self.fcbn1 = nn.BatchNorm1d(256) if self.use_dense_bn else nn.Identity()
        else:
            self.fc1 = nn.Linear(64, 256)
            self.fcbn1 = nn.BatchNorm1d(256) if self.use_dense_bn else nn.Identity()
        # embedding dimension
        self.embedding_dimension = 64

        self.fc2 = nn.Linear(256, self.embedding_dimension)
        if self.is_classification_head:
            num_classes = kwargs["num_classes"]
            self.fc3 = nn.Linear(self.embedding_dimension, num_classes)
        self.reset_parameters()

    def reset_parameters(self):
        self.conv1.reset_parameters()
        self.conv2.reset_parameters()
        nn.init.xavier_uniform_(self.fc0.weight, gain=1)
        nn.init.xavier_uniform_(self.fc1.weight, gain=1)
        nn.init.xavier_uniform_(self.fc2.weight, gain=1)
        nn.init.constant_(self.fc0.bias, 0)
        nn.init.constant_(self.fc1.bias, 0)
        nn.init.constant_(self.fc2.bias, 0)
        if self.is_classification_head:
            nn.init.xavier_uniform_(self.fc3.weight, gain=1)
            nn.init.constant_(self.fc3.bias, 0)

    def forward(self, data, get_embeddings=False):
        x = data.x
        batch = data.batch if hasattr(data, 'batch') else None
        x = F.elu(self.fc0(x))
        x = F.elu(self.bn1(self.conv1(x, batch)))
        x = F.elu(self.bn2(self.conv2(x, batch)))
        # compute the global features max over node dimensions
        if self.global_pool == 'mean_max':
            x_mean = global_mean_pool(x, batch)
            x_max = global_max_pool(x, batch)
            x = torch.cat([x_mean, x_max], dim=-1)
        elif self.global_pool == 'mean':
            x = global_mean_pool(x, batch)
        elif self.global_pool == 'max':
            x = global_max_pool(x, batch)
        else:
            raise ValueError(f"Unknown global pooling method: {self.global_pool}")
        x = F.elu(self.fcbn1(self.fc1(x)))
        x = F.dropout(x, p=self.dropout_rate, training=self.training)
        x = self.fc2(x)
        if self.is_classification_head:
            x = self.fc3(x)
        if get_embeddings:
            x = self.embeddings
        if self.normalize:
            x = F.normalize(x, p=2, dim=-1)
        return x



class SpiralNetPPV1(SpiralNetBase):
    """ SpiralNet++ variant one layer and no pool """
    def __init__(self, signal_dim, layer_conf, downsize_dim=16, normalize=True, spiral_indices_list=None,
                 down_transforms=None,
                 *args, **kwargs):
        super(SpiralNetPPV1, self).__init__()
        assert spiral_indices_list is not None, "Spiral indices list must be provided"
        self.signal_dim = signal_dim
        self.layer_conf = layer_conf
        self.downsize_dim = downsize_dim
        self.normalize = normalize
        self.use_dense_bn = kwargs.get("use_dense_bn", False)
        self.dropout_rate = kwargs.get("dropout", 0.5)
        self.is_classification_head = kwargs.get("classification", False)
        self.global_pool = kwargs.get("global_pool", None)
        if self.global_pool is None:
            self.global_pool = 'mean_max'  # default

        self.fc0 = nn.Linear(self.signal_dim, 16)

        self.conv1 = SpiralConv(16, 32, spiral_indices_list)
        self.bn1 = nn.BatchNorm1d(32) if self.use_dense_bn else nn.Identity()

        if self.global_pool == 'mean_max':
            in_dim_fc1 = 32 * 2
        else:
            in_dim_fc1 = 32

        self.fc1 = nn.Linear(in_dim_fc1, 256)
        self.fcbn1 = nn.BatchNorm1d(256) if self.use_dense_bn else nn.Identity()
        # embedding dimension
        self.embedding_dimension = 64
        self.fc2 = nn.Linear(256, self.embedding_dimension)
        if self.is_classification_head:
            num_classes = kwargs["num_classes"]
            self.fc3 = nn.Linear(self.embedding_dimension, num_classes)
        self.reset_parameters()

    def reset_parameters(self):
        self.conv1.reset_parameters()
        nn.init.xavier_uniform_(self.fc0.weight, gain=1)
        nn.init.xavier_uniform_(self.fc1.weight, gain=1)
        nn.init.xavier_uniform_(self.fc2.weight, gain=1)
        nn.init.constant_(self.fc0.bias, 0)
        nn.init.constant_(self.fc1.bias, 0)
        nn.init.constant_(self.fc2.bias, 0)
        if self.is_classification_head:
            nn.init.xavier_uniform_(self.fc3.weight, gain=1)
            nn.init.constant_(self.fc3.bias, 0)

    def forward(self, data, get_embeddings=False):
        x = data.x
        batch = data.batch if hasattr(data, 'batch') else None
        # first block
        x = F.elu(self.fc0(x))
        x = F.elu(self.bn1(self.conv1(x, batch)))
        # compute the global features max over node dimensions
        if self.global_pool == 'mean_max':
            x_mean = global_mean_pool(x, batch)
            x_max = global_max_pool(x, batch)
            x = torch.cat([x_mean, x_max], dim=-1)
        elif self.global_pool == 'mean':
            x = global_mean_pool(x, batch)
        elif self.global_pool == 'max':
            x = global_max_pool(x, batch)
        else:
            raise ValueError(f"Unknown global pooling method: {self.global_pool}")
        x = F.elu(self.fcbn1(self.fc1(x)))
        x = F.dropout(x, p=self.dropout_rate, training=self.training)
        x = self.fc2(x)
        if self.is_classification_head:
            x = self.fc3(x)

        if get_embeddings:
            x = self.embeddings

        if self.normalize:
            x = F.normalize(x, p=2, dim=-1)
        return x
