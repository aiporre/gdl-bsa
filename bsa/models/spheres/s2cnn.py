# pylint: disable=E1101,R,C
import torch.nn as nn
import torch.nn.functional as F

from bsa.s2cnn import s2_equatorial_grid, S2Convolution, so3_equatorial_grid, SO3Convolution, so3_integrate

class S2CNNModel(nn.Module):
    def __init__(self, signal_dim, layer_conf, downsize_dim=16, normalize=True, pseudo_dim=3, *args, **kwargs):
        super().__init__()
        self.signal_dim = signal_dim
        self.downsize_dim = downsize_dim
        self.normalize = normalize
        self.use_dense_bn = kwargs.get("use_dense_bn", False)
        dropout_rate = kwargs.get("dropout", 0.5)

        # create first layer downsize with norm and relu
        if downsize_dim < 1:
            self.downsize_dim = signal_dim
            self.downsize = nn.Identity()
        else:
            self.downsize = nn.Sequential(
                nn.Conv2d(self.signal_dim, self.downsize_dim, kernel_size=1, bias=False),
                nn.BatchNorm2d(self.downsize_dim, affine=True),
                nn.ReLU()
            )
        # this are configurations of the layers
        self.backbone_conf = layer_conf[0]  # Example: [(n_channels, bandwidth)]
        self.output_dense_conf = layer_conf[1]  # Example: [512, 256, embedding_dim]
        self.features = [conf[0] for conf in self.backbone_conf]
        self.bandwidths = [conf[1] for conf in self.backbone_conf]

        assert len(self.bandwidths) == len(self.features)

        sequence = []

        # S2 layer
        grid = s2_equatorial_grid(max_beta=0, n_alpha=2 * self.bandwidths[0], n_beta=1)
        sequence.append(S2Convolution(self.features[0], self.features[1], self.bandwidths[0], self.bandwidths[1], grid))

        # SO3 layers
        for l in range(1, len(self.features) - 1):
            nfeature_in = self.features[l]
            nfeature_out = self.features[l + 1]
            b_in = self.bandwidths[l]
            b_out = self.bandwidths[l + 1]

            sequence.append(nn.BatchNorm3d(nfeature_in, affine=True))
            sequence.append(nn.ReLU())
            grid = so3_equatorial_grid(max_beta=0, max_gamma=0, n_alpha=2 * b_in, n_beta=1, n_gamma=1)
            sequence.append(SO3Convolution(nfeature_in, nfeature_out, b_in, b_out, grid))

        sequence.append(nn.BatchNorm3d(self.features[-1], affine=True))
        sequence.append(nn.ReLU())

        self.backbone = nn.Sequential(*sequence)

        # Output layer
        in_channels = self.features[-1]
        output_dense_layers = nn.ModuleList()
        in_channels = in_channels  # after global max and mean pool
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
    def forward(self, data, get_embeddings=False):  # pylint: disable=W0221
        x, bc = data[0], data[1]
        x = self.downsize(x)  # [batch, downsize_dim]
        x = self.backbone(x)  # [batch, feature, beta, alpha, gamma]
        x = so3_integrate(x)  # [batch, feature]

        x = self.output_dense(x)

        if get_embeddings:
            x = self.embeddings

        if self.normalize:
            x = F.normalize(x, p=2, dim=-1)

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
