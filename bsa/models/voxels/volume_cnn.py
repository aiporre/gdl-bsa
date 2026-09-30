# implement a  3D CNN model for brain structure analysis using PyTorch

import torch
import torch.nn as nn
import torch.nn.functional as F

class conv3d_block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, no_relu=False):
        super(conv3d_block, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.no_relu = no_relu

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        if not self.no_relu:
            x = self.relu(x)
        return x

class first_block(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(first_block, self).__init__()
        self.conv11 = conv3d_block(in_channels, 32)
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)
        self.conv12 = conv3d_block(32, 32)
        self.conv13 = conv3d_block(32, 32, no_relu=True)  # No ReLU for skip connection
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv11(x)
        x = self.pool(x)
        z = x # for skip conneciotn
        x = self.conv12(x)
        x = self.conv13(x)
        # concat
        x = torch.cat((x, z), dim=1)
        x = self.relu(x)
        return x

class hidden_block(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(hidden_block, self).__init__()
        self.conv11 = conv3d_block(in_channels,out_channels )
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)
        self.conv12 = conv3d_block(out_channels, out_channels, no_relu=True)  # No ReLU for skip connection
        self.relu = nn.ReLU(inplace=True)
        self.conv_skip_forward = conv3d_block(out_channels, out_channels, kernel_size=1, stride=1, padding=0, no_relu=True)

    def forward(self, x):
        z = x  # for skip conneciotn
        z = self.conv_skip_forward(z)
        z = self.pool(z)
        # main path
        x = self.conv11(x)
        x = self.pool(x)
        x = self.conv12(x)
        # concat
        x = torch.cat((x, z), dim=1)
        x = self.relu(x)
        return x


class BrainStructureCNN(nn.Module):
    def __init__(self, signal_dim=1, layer_conf=None, normalize=True, *args, **kwargs):
        super(BrainStructureCNN, self).__init__()
        layer_conf = ["sarasuaCNN", [512, 64]] if layer_conf is None else layer_conf
        assert layer_conf[0] == "sarasuaCNN", "Only backbone disponible is sarasua et al 2022 CNN, use `sarasuaCNN`"
        self.num_embeddings = layer_conf[1][-1]
        self.normalize = normalize
        self.dropout = 0.0 if 'dropout' not in kwargs else kwargs['dropout']

        # Convolutional layers
        self.first_block = first_block(signal_dim, 32) # first block output channels 32+32=64
        self.hidden_block1 = hidden_block(64, 64) # same here 64+64=128
        self.hidden_block2 = hidden_block(128, 128) # same here 128+128=256


        # G Avg Pooling layer
        self.gapool = nn.AdaptiveAvgPool3d((1, 1, 1))

        # Fully connected layers
        in_channels = 256  # after last hidden block
        fc_layers = nn.ModuleList()
        for fc_out in layer_conf[1][:-1]:
            fc_layers.append(nn.Linear(in_channels, fc_out))
            # fc_layers.append(nn.BatchNorm1d(fc_out))
            fc_layers.append(nn.ReLU(inplace=True))
            fc_layers.append(nn.Dropout(p=self.dropout))
            in_channels = fc_out
        fc_layers.append(nn.Linear(in_channels, layer_conf[1][-1]))  # final layer without activation
        self.output_dense = nn.Sequential(*fc_layers)
        # placeholder for embeddings
        self.embeddings = None
        self.hook = None


    def forward(self, inputs, get_signal=True):
        x, coords = inputs
        # Convolutional layers with ReLU and pooling
        x = self.first_block(x)
        x = self.hidden_block1(x)
        x = self.hidden_block2(x)
        # Flatten the tensor
        x = self.gapool(x)
        x = x.view(x.size(0), -1)  # Flatten    # I think this is not necessary after GAPool
        # Fully connected layers with dropout
        x = self.output_dense(x)
        if self.normalize:
            x = F.normalize(x, p=2, dim=1)  # L2 normalization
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
    # Test the model with a random input
    model = BrainStructureCNN(signal_dim=1, layer_conf=["sarasuaCNN", [512, 10]], normalize=True)
    print(model)
    input_tensor = torch.randn(1, 1,256,256,256 )  # Example input tensor
    output = model(input_tensor)
    print(output.shape)  # Should output torch.Size([1,10])
    # compute the  of the output embeddings

