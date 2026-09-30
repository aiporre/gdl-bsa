import torch
from torch import nn
from torch_geometric import transforms as T
# from torch_geometric.nn import MessagePassing, knn_graph, global_max_pool
from torch_geometric.transforms import KNNGraph


class STN3d(nn.Module):
    # tranformers of 3x3 matrix used to transform the point cloud adds rotation invariance I think
    # this is based on the original PointNet paper and ode from charles34, almost verbatim to the code
    # of fxia22, i need to cite this
    def __init__(self, d=3):
        # d is the dimension of the point cloud, usually 3 for x,y,z
        super(STN3d, self).__init__()
        self.conv_backbone = nn.Sequential()
        self.d = d
        self.d2 = d * d  # 3x3 matrix
        layer_conf = [self.d] + [64, 128, 1024]  # TODO: make this a parameter
        for i in range(3):
            u = layer_conf[i]
            u_next = layer_conf[i + 1]
            self.conv_backbone.append(nn.Conv1d(u, u_next, kernel_size=1))
            self.conv_backbone.append(nn.BatchNorm1d(u_next))
            self.conv_backbone.append(nn.ReLU())
        # max pooling to get the global feature
        self.max_pool = nn.AdaptiveMaxPool1d(output_size=1)
        # now the liner layers
        dense_conf = [1024, 512, 256] + [
            self.d2]  # 9 is the output dimension for the 3x3 matrix TODO: make this a parameter
        self.dense_output = nn.Sequential()
        for i in range(len(dense_conf) - 1):
            u = dense_conf[i]
            u_next = dense_conf[i + 1]
            self.dense_output.append(nn.Linear(u, u_next))
            if i < len(dense_conf) - 2:
                self.dense_output.append(nn.BatchNorm1d(u_next))
                self.dense_output.append(nn.ReLU())
        # identity matrix as the initial transformation
        I = torch.eye(self.d, dtype=torch.float32).view(1, self.d2)
        self.identity = nn.Parameter(I, requires_grad=False)  # no need to train this

    def forward(self, pos, batch):
        # x shape (N, 3)
        B = batch.max().item() + 1
        x = pos.reshape(B, self.d, -1)  # (B, 3, N)
        x = self.conv_backbone(x)  # (B, 1024, N)
        x = self.max_pool(x)  # (B, 1024, 1)
        x = x.view(B, -1)  # (B, 1024)
        x = self.dense_output(x)  # (B, 9)
        x = x.view(-1, self.d2)  # (B, 3, 3)
        x = x + self.identity.to(x.device)  # add
        x = x.view(-1, self.d, self.d)
        return x  # (B, 3, 3) transformation matrix


class PointNetEncoder(nn.Module):
    def __init__(self, feature_transform=False, d=3, k=0, layer_conf=None):
        super(PointNetEncoder, self).__init__()
        if layer_conf is None:
            layer_conf = [64, 128, 1024]
            self.feat_transform_dim = 64  # default feature transform dimension
        else:
            assert isinstance(layer_conf, list), "layer_conf should be a list of integers"
            assert len(layer_conf) >= 3, "layer_conf should have at least 3 elements"
            self.feat_transform_dim = layer_conf[0]  # first layer dimension is used for feature transform
        self.feature_transform = feature_transform
        self.stn = STN3d(d=d+k)  # Spatial Transformer Network for 3D points, D can be other dimensions
        self.d = d  # dimension of the point cloud, usually 3 for x,y,z
        self.k = k  # dimension of the featues of the point cloud, usually 0 for no features
        # conv block

        # layer_conf = [64, 128, 1024] # TODO: make this a parameter
        self.first_conv = nn.Sequential()
        self.first_conv.append(nn.Conv1d(self.d + self.k, layer_conf[0], kernel_size=1))
        self.first_conv.append(nn.BatchNorm1d(layer_conf[0]))
        self.first_conv.append(nn.ReLU())
        self.conv_backbone = nn.Sequential()
        for i in range(len(layer_conf) - 1):
            u = layer_conf[i]
            u_next = layer_conf[i + 1]
            self.conv_backbone.append(nn.Conv1d(u, u_next, kernel_size=1))
            self.conv_backbone.append(nn.BatchNorm1d(u_next))
            if i != len(layer_conf)-2:
                self.conv_backbone.append(nn.ReLU())
        if self.feature_transform:
            self.fstn = STN3d(d=self.feat_transform_dim)

    def forward(self, x, pos, batch):
        B = batch.max().item() + 1
        N = pos.shape[0] // B
        pos_x = None
        if x is not None:
            # reshape x to (B, d, N)
            pos_x = torch.cat([pos, x], dim=-1)  # pos_x is (B*N, Feat_dims+ d)
            pos_T = self.stn(pos_x, batch)  # (B, d, d) , transformation matrix for position
            pos_x = pos_T @ pos_x.reshape(B, -1, N)  # (B, d, N) transformed position
        else:
            pos_T = self.stn(pos, batch)  # (B, d, d) , transformation matrix for position
            pos = pos_T @ pos.reshape(B, -1, N)  # (B, d, N) transformed position
        # now the first convolution block
        if pos_x is not None:
            # x = x.reshape(B, -1, N)  # (B, d, N)
            # pos_x = torch.cat([pos, x], dim=1)  # pos_x is (B*N, Feat_dims+ d)
            pos_x = self.first_conv(pos_x)  # (B, 64, N)
        else:
            pos_x = self.first_conv(pos)

        if self.feature_transform:
            feat_T = self.fstn(pos_x, batch)  # (B, 64, 64) transformation matrix for features
            pos_x = feat_T @ pos_x  # (B, 64, N)
        else:
            feat_T = None
        # now the backbone convolutions
        pos_x = self.conv_backbone(pos_x)
        pos_x = torch.max(pos_x, dim=-1, keepdim=True)[0]
        pos_x = pos_x.view(B, -1)  # (B, 1024)
        return pos_x, pos_T, feat_T


class PointNetBasic(torch.nn.Module):
    def __init__(self, signal_dim, layer_conf=None, points_dim=3, normalize=True, feature_transform=False, *args, **kwargs):
        super().__init__()
        self.signal_dim = signal_dim  # dimension of the features of the point cloud, usually 544 if shot, use 0 for no features
        self.points_dim = points_dim
        self.layer_conf = layer_conf if layer_conf is not None else [[64, 128, 1024],
                                                                     [512, 256, 64]]  # default layer configuration
        self.normalize = normalize

        self.use_dense_bn = kwargs.get("use_dense_bn", False)
        dropout_rate = kwargs.get("dropout", 0.5)
        # first block is the downsize block is pointnet decoder
        self.encoder = PointNetEncoder(feature_transform=feature_transform, d=points_dim, k=self.signal_dim,
                                       layer_conf=self.layer_conf[0])
        self.backbone_output_dim = layer_conf[0][-1]  # output dimension of the backbone
        # second is the  output dense
        dense_conf = self.layer_conf[1]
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

        # transformer Knn Graph k=5
        # TODO: make it oconfigudatioble the k for pointnet_basic, pointnet_args {"knn_k": 5}
        self.transformer = T.Compose([KNNGraph(k=6)])

    def forward(self, data, get_embeddings=False):
        data = self.transform_data(data)
        x, pos, batch, edge_index = data.x, data.pos, data.batch, data.edge_index

        if self.signal_dim == 0:
            x = None
        pos_x, pos_T, feat_T = self.encoder(x, pos, batch)  # (B, 1024), (B, 3, 3), (B, 64, 64)
        x = self.output_dense(pos_x)
        return x

    #
    def transform_data(self, data):
        return self.transformer(data)

    def config_embeddings(self, layer_name):
        """
        register a forward hook to get the embeddings from a specific layer.

        """

        def get_embeddings_hook(module, input, output):
            self.embeddings = output

        is_layer_name_in = False
        layer = None
        for name, layer in self.named_modules():
            if name == layer_name:
                is_layer_name_in = True
                break
        assert is_layer_name_in, f"Layer {layer_name} not found in the model. Available layers: {[name for name, _ in self.named_modules()]}"
        assert layer is not None, f"Layer {layer_name} is None. Please check the model definition."

        hook = layer.register_forward_hook(get_embeddings_hook)
        self.hook = hook
        return hook
