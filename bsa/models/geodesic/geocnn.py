import os

import numpy as np
import torchvision.transforms
from bsa.geoconv.layers.angular_max_pooling import AngularMaxPooling
from bsa.geoconv.layers.conv_dirac import ConvDirac
from bsa.geoconv.layers.conv_geodesic import ConvGeodesic
from bsa.geoconv.layers.conv_zero import ConvZero

from torch import nn
from torcheval.metrics.functional import multiclass_accuracy

import torch
import sys

from bsa.utils_models import get_backbone, get_mlp


def custom_exp_scheduler(opt, step, decay_rate=0.95, decay_steps=500):
    """Smooth exponential scheduler"""
    opt.param_groups[0]["lr"] = opt.param_groups[0]["initial_lr"] * decay_rate ** (step / decay_steps)


def print_mem():
    mem = torch.cuda.memory_allocated()
    max_mem = torch.cuda.max_memory_allocated()
    return f"{mem / 1024 ** 2:.3f} MB / Max memory: {max_mem / 1024 ** 2:.3f} MB"


class Normalization(nn.Module):

    def __init__(self, dataset, normalization_preload_file=None):
        super().__init__()
        if normalization_preload_file is None or os.path.exists(normalization_preload_file):
            self.mean, self.var = 0, 0
            n_samples = 0

            for s in dataset:
                n_samples += s.shape[0]
                s = torch.sum(s, dim=0)
                self.mean += s
            self.mean = self.mean / n_samples

            dataset.reset()
            for s in dataset:
                self.var += torch.sum((s - self.mean) ** 2, dim=0)
            self.var = self.var / (n_samples)
            if normalization_preload_file is not None:
                mean_var = np.array([self.mean.numpy(), self.var.numpy()])
                np.save(normalization_preload_file, mean_var)
        else:
            mean_var = np.load(normalization_preload_file)
            self.mean = torch.from_numpy(mean_var[0])
            self.var = torch.from_numpy(mean_var[1])

    def forward(self, inputs):
        return (inputs - self.mean) / self.var


class CovarianceLayer(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return self.compute_covariances(x)

    def compute_covariances(self, signal):
        # signal is PxN
        # print(signal.shape)
        # compute the mean along vertices N
        mean = torch.mean(signal, dim=0)
        # compute the PxP integration along the vertices N
        # print('shape of :NOne', mean[:, None].shape)
        # print('signal shape', signal.shape)
        # A = torch.einsum("ij->j", )
        # print("signal[0] = ", signal[0])
        # print("mean = ", mean)
        A = signal - mean
        # print("A[0] = ", A[0])
        # print('A shape: ', A.shape)
        cov = torch.einsum("ij,jk->ik", A.T, A)
        # concatenate the cov P*P vector
        cov = cov.flatten()
        # print('the shape of the covariance matrix:', cov.shape)
        return cov


class GeodesicCNN(nn.Module):
    def __init__(self, signal_dim, kernel_size, template_radius, adapt_data, layer_conf=None, downsize_dim=64,
                 variant="dirac", num_vertices=6890,
                 compute_cov=False, normalize=True, *args, **kwargs):
        super().__init__()
        self.signal_dim = signal_dim
        self.kernel_size = kernel_size
        self.template_radius = template_radius
        self.use_dense_bn = kwargs.get("use_dense_bn", False)
        dropout_rate = kwargs.get("dropout", 0.5)
        self.global_pool = kwargs.get("global_pool", None)
        if self.global_pool is None:
            self.global_pool = "cov"

        if variant == "dirac":
            self.layer_type = ConvDirac
        elif variant == "geodesic":
            self.layer_type = ConvGeodesic
        elif variant == "zero":
            self.layer_type = ConvZero
        else:
            raise RuntimeError("Select a layer type from: ['dirac', 'geodesic', 'zero']")

        if layer_conf is None:
            self.output_dims = [96, 256, 384, 384]
            self.rotation_deltas = [1 for _ in range(len(self.output_dims))]
        else:
            geo_layer_conf = [x for x in layer_conf if isinstance(x, tuple)]
            if len(geo_layer_conf) == 0:
                print('warning no geodesic layer found')
                self.output_dims = []
                self.rotation_deltas = []
            else:
                self.output_dims, self.rotation_deltas = list(zip(*geo_layer_conf))
        self.downsize_dim = downsize_dim
        self.input_dims = [self.downsize_dim]
        self.input_dims.extend(self.output_dims)

        #################
        # Handling Input
        #################
        # self.normalize = Normalization(adapt_data)
        if signal_dim == 0:
            raise ValueError("Signal dimension must be greater than 0")
        if self.downsize_dim > 0:
            self.downsize_dense = nn.Linear(in_features=self.signal_dim, out_features=self.downsize_dim)
            self.downsize_bn = nn.BatchNorm1d(num_features=self.downsize_dim)
            self.downsize_activation = nn.ReLU()
        else:
            # put identities
            self.downsize_dense = nn.Identity()
            self.downsize_bs = nn.Identity()
            self.downsize_activation = nn.Identity()
            self.downsize_dim = self.signal_dim

        #############
        # ISC Layers
        #############
        # self.do_layers = nn.ModuleList()
        self.isc_layers = nn.ModuleList()
        self.bn_layers = nn.ModuleList()
        self.amp_layers = nn.ModuleList()
        for idx in range(len(self.output_dims)):
            # self.do_layers.append(nn.Dropout(p=0.2))  # TODO MAKE THIS CONFIGURABLE. It was 0,2
            # self.do_layers.append(nn.Dropout(p=0.0))
            self.isc_layers.append(
                self.layer_type(
                    input_shape=[(None, self.input_dims[idx]), (None, kernel_size[0], kernel_size[1], 3, 2)],
                    amt_templates=self.output_dims[idx],
                    template_radius=self.template_radius,
                    activation="relu",
                    rotation_delta=self.rotation_deltas[idx]
                )
            )
            self.bn_layers.append(nn.BatchNorm1d(num_features=self.output_dims[idx]))
            self.amp_layers.append(AngularMaxPooling())

        #########
        # Output
        #########
        self.compute_cov = compute_cov
        self.cov = CovarianceLayer()
        if self.global_pool == 'cov':
            self.cov_outdim = self.output_dims[-1] ** 2 if len(self.output_dims) > 0 else self.downsize_dim ** 2
        elif  self.global_pool == 'mean_max':
            self.cov_outdim = self.output_dims[-1] * 2 if len(self.output_dims) > 0 else self.downsize_dim * 2
        else:
            self.cov_outdim = self.output_dims[-1] if len(self.output_dims) > 0 else self.downsize_dim

        if layer_conf is None:
            self.output_dense = nn.Linear(in_features=64, out_features=16)
            print('Warning layer config is not the dense layer wih a 64,16 MLP')
        else:
            dense_conf = []
            for c in reversed(layer_conf):
                if isinstance(c, int):
                    print('new layer dense', c)
                    dense_conf.append(c)
                if isinstance(c, tuple):
                    print('stop founding the dense layer')
                    break
            dense_conf = list(reversed(dense_conf))
            print('dense layer is ', dense_conf)
            if len(dense_conf) > 0:
                nn_list = torch.nn.ModuleList()
                for i in range(len(dense_conf)):
                    if i == 0:
                        nn_list.append(nn.Linear(in_features=self.cov_outdim, out_features=dense_conf[i]))
                    else:
                        nn_list.append(nn.Linear(in_features=dense_conf[i - 1], out_features=dense_conf[i]))
                    # bn
                    if i < len(dense_conf) - 1:
                        nn_list.append(nn.BatchNorm1d(num_features=dense_conf[i])) if self.use_dense_bn else None
                        nn_list.append(nn.ReLU())
                        nn_list.append(nn.Dropout(p=dropout_rate))
                self.output_dense = nn.Sequential(*nn_list)
            else:
                # desnse is a by pass
                print('Warning the dense layer is a by pass no dense config detected.')
                self.output_dense = torch.nn.Identity()

        # self.output_dense = nn.Linear(in_features=384, out_features=6890)
        self.output_only_embedding = False
        # normalization layer
        self.normalize = normalize
        self.embeddings = None
        self.hook = None

        # if self.compute_cov:
        #     self.output_dense = CovarianceLayer()
        # else:
        #     self.output_dense = nn.Linear(in_features=self.output_dims[-1], out_features=num_vertices)

    def to(self, device, *args, **kwargs):
        super().to(device, *args, **kwargs)
        # move the normalization layer to the device
        # self.normalize.mean = self.normalize.mean.to(device)
        # self.normalize.var = self.normalize.var.to(device)

    def forward(self, inputs, get_signal=False):
        # check if batch dimension is present
        signal, bc = inputs
        if len(signal.shape) == 3:
            # loop and cat the signals
            signals = []
            B = signal.shape[0]
            for i in range(B):
                signals.append(self._forward(signal[i], bc[i], get_signal))
            signal = torch.stack(signals, dim=0)
            if self.output_only_embedding:
                return signal
            signal = self.output_dense(signal)
            # if self.hook is not None:
            #     # this overwrites the signal with embeddings
            #     signal = self.embeddings
            if self.normalize:
                signal = torch.nn.functional.normalize(signal, dim=-1)
            return signal
        else:
            signal = self._forward(signal, bc, get_signal)
            if self.output_only_embedding:
                return signal
            signal = self.output_dense(signal)
            # if self.hook is not None:
            #     # this overwrites the signal with embeddings
            #     signal = self.embeddings
            if self.normalize:
                signal = torch.nn.functional.normalize(signal, dim=-1)
            return signal

    def _forward(self, signal, bc, get_signal=False):

        #################
        # Handling Input
        #################
        # signal = self.normalize(signal)
        signal = self.downsize_dense(signal)
        signal = self.downsize_bn(signal)
        signal = self.downsize_activation(signal)

        ###############
        # Forward pass
        ###############
        for idx in range(len(self.output_dims)):
            # signal = self.do_layers[idx](signal)
            signal = self.isc_layers[idx]([signal, bc])
            signal = self.amp_layers[idx](signal)
            # transpose signal to N, C, L format if singal is in N, L, C format
            signal = self.bn_layers[idx](signal)

        #########
        # Output
        #########
        if get_signal:
            return signal
        else:
            # return self.output_dense(signal)
            if self.global_pool == 'cov':
                signal = self.cov(signal)
            elif self.global_pool == 'mean':
                signal = torch.mean(signal, dim=0)
            elif self.global_pool == 'max':
                signal = torch.max(signal, dim=0)
            elif self.global_pool == 'mean_max':
                mean_signal = torch.mean(signal, dim=0)
                max_signal = torch.max(signal, dim=0)[0]
                signal = torch.cat([mean_signal, max_signal], dim=-1)
            else:
                raise RuntimeError("Select a valid global pooling method: ['cov', 'mean', 'max', 'mean_max']")

            return signal

    def train_loop(self,
                   dataset,
                   loss_fn,
                   opt,
                   decay_rate,
                   decay_steps,
                   verbose=True,
                   epoch=None,
                   prev_steps=None,
                   device=None):
        self.train()
        epoch_accuracy = 0.
        epoch_loss = 0.
        mean_accuracy = 0.
        mean_loss = 0.

        for step, ((signal, bc), gt) in enumerate(dataset):
            # move signal and gt to device
            signal = signal.to(device)
            bc = bc.to(device)
            pred = self([signal, bc])
            pred = pred.unsqueeze(0)
            gt = gt.to(device)
            gt = gt.unsqueeze(0)
            loss = loss_fn(pred, gt)
            opt.zero_grad()
            loss.backward()
            opt.step()

            custom_exp_scheduler(opt, prev_steps + step, decay_rate=decay_rate, decay_steps=decay_steps)

            # Statistics
            epoch_accuracy = epoch_accuracy + multiclass_accuracy(pred.squeeze(), gt.squeeze()).detach()
            epoch_loss = epoch_loss + loss.detach()

            # I/O
            mean_accuracy = epoch_accuracy / (step + 1)
            mean_loss = epoch_loss / (step + 1)
            if verbose:
                sys.stdout.write(
                    f"\rEpoch: {epoch} - "
                    f"Training step: {step} - "
                    f"Loss {mean_loss:.4f} - "
                    f"Accuracy {mean_accuracy:.4f}"
                    f" - Memory: {print_mem()}"
                )

        return {"epoch_loss": mean_loss, "epoch_accuracy": mean_accuracy}

    def validation_loop(self, dataset, loss_fn, verbose=True):
        self.eval()

        with torch.no_grad():
            val_loss = 0.
            val_accuracy = 0.

            for step, ((signal, bc), gt) in enumerate(dataset):
                pred = self([signal, bc])

                # Statistics
                val_accuracy = val_accuracy + multiclass_accuracy(pred, gt).detach()
                val_loss = val_loss + loss_fn(pred, gt).detach()

            # I/O
            mean_accuracy = val_accuracy / (step + 1)
            mean_loss = val_loss / (step + 1)
            if verbose:
                sys.stdout.write(
                    f" - Val.-Loss: {mean_loss:.4f} - "
                    f"Val.-Accuracy: {mean_accuracy:.4f}"
                )
        return {"val_epoch_loss": mean_loss, "val_epoch_accuracy": mean_accuracy}

    def set_output_only_embedding(self, output_only_embedding):
        self.output_only_embedding = output_only_embedding
        return self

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


class DuplicateChannel(nn.Module):
    def __init__(self, num_output_channels):
        super().__init__()
        self.num_input_channels = 1
        self.num_output_channels = num_output_channels

    def forward(self, x):
        # assert the number of channels in the input is 1

        if len(x.shape) == 4:  # N, C, H, W format
            assert x.shape[1] == self.num_input_channels
            if self.num_input_channels == 1:
                x = x.repeat(1, self.num_output_channels, 1, 1)
        elif len(x.shape) == 3:  # C, H, W format
            assert x.shape[0] == self.num_input_channels
            if self.num_input_channels == 1:
                x = x.repeat(self.num_output_channels, 1, 1)
        return x


class MetricLearningCNN(nn.Module):
    def __init__(self,
                 adapt_data=None,
                 layer_conf=None,
                 downsize_dim=2,
                 backbone="vgg16",
                 compute_cov=True,
                 *args, **kwargs):
        super().__init__()
        # get number of channels in data
        self.in_channels = None

        if adapt_data is not None:
            x, y = adapt_data[0]
            print(x.shape)
            print(y)
            self.in_channels = x.shape[0]
            assert self.in_channels == 1 or self.in_channels == 3, "The number of channels in the input data must be 1 or 3"
        if layer_conf is None:
            self.conv_dims = [(96, 1), (256, 1), (384, 1), (384, 1)]
            self.hidden_dims = [1024]
            self.num_outputs = self.hidden_dims.pop(-1)
        else:
            def is_tuple(x):
                return isinstance(x, tuple)

            self.conv_dims = [x for x in layer_conf if is_tuple(x)]
            self.hidden_dims = [x for x in layer_conf if not is_tuple(x)]
            self.num_outputs = self.hidden_dims.pop(-1)
        if len(self.hidden_dims) == 0:
            self.hidden_dims = None

        self.downsize_dim = downsize_dim

        self.compute_cov = compute_cov
        self.adapt_data = adapt_data
        if backbone == "cnn":
            self.backbone, self.transform = get_backbone(
                model_name='cnn',
                num_outputs=None,  # self.num_outputs,
                freeze="yes",
                pretrained=False,
                conv_only=True,
                layers=None,
                conv_dims=self.conv_dims

            )
        else:
            self.backbone, self.transform = get_backbone(
                model_name=backbone,
                num_outputs=None,  # self.num_outputs,
                freeze="yes",
                pretrained=True,
                conv_only=True,
                layers=None,
                conv_dims=None
            )
        if self.in_channels != 3:
            self.D = DuplicateChannel(num_output_channels=3)
        else:
            self.D = None
        self.fc = get_mlp(self.backbone.num_features, self.num_outputs, layers=self.hidden_dims)

    def forward(self, x):
        if self.in_channels != 3:
            x = self.D(x)
        if not has_batch_dimension(x):
            x = x.unsqueeze(0)
        x = self.transform(x)
        x = self.backbone(x)
        x = self.fc(x)
        return x


def has_batch_dimension(x):
    return len(x.shape) == 4


class ImcnnSkipConnections(GeodesicCNN):
    """
    This is a modified version of Imcnn that adds skip connections between the layers.
    It is used to test the performance of skip connections in the Imcnn architecture.
    """

    def __init__(self, signal_dim, kernel_size, template_radius, adapt_data, layer_conf=None, downsize_dim=64,
                 variant="dirac", num_vertices=6890,
                 compute_cov=False, normalize=True, *args, **kwargs):
        super().__init__(signal_dim, kernel_size, template_radius, adapt_data, layer_conf, downsize_dim, variant,
                         num_vertices,
                         compute_cov, normalize, *args, **kwargs)
        self.skip_connections = nn.ModuleList()
        for idx in range(len(self.output_dims)):
            self.skip_connections.append(nn.Linear(self.input_dims[idx], self.output_dims[idx]))

    def _forward(self, signal, bc, get_signal=False):
        #################
        # Handling Input
        #################
        # signal = self.normalize(signal)
        signal = self.downsize_dense(signal)
        signal = self.downsize_activation(signal)
        signal = self.downsize_bn(signal)

        ###############
        # Forward pass
        ###############
        for idx in range(len(self.output_dims)):
            skip_signal = self.skip_connections[idx](signal)
            # signal = self.do_layers[idx](signal)
            signal = self.conv_layers[idx]([signal, bc])
            signal = self.amp_layers[idx](signal)
            # transpose signal to N, C, L format if singal is in N, L, C format
            signal = self.bn_layers[idx](signal)
            signal += skip_signal

        #########
        # Output
        #########
        if get_signal:
            return signal
        else:
            # return self.output_dense(signal)
            signal = self.cov(signal)
            if self.output_only_embedding:
                return signal
            signal = self.output_dense(signal)
            if self.hook is not None:
                # this overwrites the signal with embeddings
                signal = self.embeddings
            return signal


def get_imcnn(signal_dim, kernel_size, template_radius, adapt_data, layer_conf=None, downsize_dim=64, variant="dirac",
              num_vertices=6890,
              compute_cov=False, normalize=True, *args, **kwargs):
    """

    Factory function to create an Imcnn model.
    :param signal_dim:
    :param kernel_size:
    :param template_radius:
    :param adapt_data:
    :param layer_conf:
    :param downsize_dim:
    :param variant:
    :param num_vertices:
    :param compute_cov:
    :param normalize:
    :param args:
    :param kwargs:
    :return:
    """
    return GeodesicCNN(signal_dim, kernel_size, template_radius, adapt_data, layer_conf, downsize_dim, variant, num_vertices,
                       compute_cov, normalize, *args, **kwargs)
