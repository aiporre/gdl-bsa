# based on SuperSecureHuman implementation
import timm
from torch import nn


class MultiViewCNN(nn.Module):
    def __init__(self, signal_dim, layer_conf, downsize_dim=16, normalize=True, *args, **kwargs):
        super(MultiViewCNN, self).__init__()
        self.signal_dim = signal_dim
        self.layer_conf = layer_conf  if layer_conf is not None else ["resnet18", (512, 64)]
        self.downsize_dim = downsize_dim
        self.normalize = normalize
        self.use_dense_bn = kwargs.get("use_dense_bn", False)
        dropout_rate = kwargs.get("dropout", 0.5)
        self.global_pool = kwargs.get("global_pool", None)
        if self.global_pool is None:
            self.global_pool = "max"
        if self.global_pool not in ("max", "mean"):
            raise ValueError(f"Unknown global_pool value: {self.global_pool}. Use 'max' or 'mean'.")

        # Downsize the input signal dimension
        self.downsize = nn.Conv2d(self.signal_dim, self.downsize_dim, kernel_size=1) if downsize_dim > 0 else nn.Identity()

        # backbone_conf
        backbone_conf = self.layer_conf[0]
        if isinstance(backbone_conf, str):
            self.backbone = timm.create_model(backbone_conf, pretrained=True)
        else:
            raise ValueError("Unsupported backbone_conf type. Please use a valid timm model name.")
        self.backbone.global_pool = nn.Identity()  # Disable global pooling in the backbone
        self.backbone.fc = nn.Identity()  # Disable the final fully connected layer
        self._freeze_backbone()

        # creates a CNN after pooling
        self.last_conv = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        dense_output_conf = self.layer_conf[1]
        output_dense_layer = nn.ModuleList()
        output_dense_layer.append(nn.Flatten())
        for i, out_channels in enumerate(dense_output_conf):
            if i == 0:
                in_channels = 512 * 3 * 3  # assuming the last conv output is 512x2x2
            else:
                in_channels = dense_output_conf[i - 1]
            if i < len(dense_output_conf) - 1:
                if self.use_dense_bn:
                    layer = nn.Sequential(
                        nn.Linear(in_channels, out_channels),
                        nn.BatchNorm1d(out_channels),
                        nn.ReLU(),
                        nn.Dropout(dropout_rate)
                    )
                else:
                    layer = nn.Sequential(
                        nn.Linear(in_channels, out_channels),
                        nn.ReLU(),
                        nn.Dropout(dropout_rate)
                    )
            else:
                layer = nn.Linear(in_channels, out_channels)
            output_dense_layer.append(layer)
        self.output_dense = nn.Sequential(*output_dense_layer)

        # placeholder for embeddings
        self.embeddings = None
        self.hook = None

    def forward(self, x):
        # views should be of shape [B, V, C, H, W]
        # where B is batch size, V is number of views, C is channels, H is height, and W is width

        B, V, C, H, W = x.shape
        x = x.view(B * V, C, H, W)  # Reshape for processing

        # Get features for each view
        features = self.backbone(x)

        # Reshape features to [B, V, C', H', W']
        features = features.view(B, V, features.shape[1], features.shape[2], features.shape[3])

        # Pool across views
        if self.global_pool == "max":
            pooled_features, _ = features.max(dim=1)  # This is the view pooling
        elif self.global_pool == "mean":
            pooled_features = features.mean(dim=1)
        else:
            raise ValueError("Unsupported global_pool type. Use 'max' or 'mean'.")

        x = self.last_conv(pooled_features)
        x = self.output_dense(x)
        if self.normalize:
            x = nn.functional.normalize(x, p=2, dim=-1)
        return x



    def _freeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = False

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
