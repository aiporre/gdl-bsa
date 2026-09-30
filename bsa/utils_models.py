import math
from collections import OrderedDict

import torch
from torch import nn as nn
from torchvision import models, transforms


def get_output_size(model, input_size):
    B = 1  # batch_size
    if isinstance(input_size, int):
        input_size_1 = (B, 3, input_size, input_size)
    else:
        input_size_1 = [B] + list(input_size)
    x = torch.randn(input_size_1)
    y = model(x)
    return tuple(y.shape)


def get_mlp(num_inputs, num_outputs, layers=None, dropout=0.5, add_flatten=True):
    layers = [1024] if layers is None else layers
    instances = []
    if add_flatten:
        instances.append(nn.Flatten())
    for l in layers:
        instances.append(nn.Linear(num_inputs, l))
        instances.append(nn.ReLU())
        if dropout > -1:
            instances.append(nn.Dropout(dropout))
        num_inputs = l
    instances.append(nn.Linear(num_inputs, num_outputs))
    return nn.Sequential(*instances)


class PlainLayer(nn.Module):
    @staticmethod
    def forward(x):
        return x


def print_trainable_parameters(model):
    for n, p in model.named_parameters():
        if p.requires_grad:
            print('name:', n, 'shape:', p.shape)


def freeze_model(model):
    for p in model.parameters():
        p.requires_grad = False
    return model


def freeze_before_conv(model, last_conv):
    for n, p in model.named_parameters():
        if n.startswith(last_conv):
            break
        p.requires_grad = False
    return model


class SmallCNN(nn.Module):
    # four layers convolutiona network with input 224x224x3
    def __init__(self, num_outputs, conv_dims, hidden_dims, input_size, use_global_pool=False, *args, **kwargs):
        super(SmallCNN, self).__init__()
        self.use_global_pool = use_global_pool
        if isinstance(input_size, tuple):
            in_channels = input_size[0]
        else:
            in_channels = 3
        modules = []
        for conv_out_channels, kernel_size in conv_dims:
            componets = OrderedDict()
            componets['conv'] = nn.Conv2d(in_channels, out_channels=conv_out_channels, kernel_size=kernel_size,
                                          stride=1, padding=1)
            componets['batchnorm'] = nn.BatchNorm2d(conv_out_channels)
            componets['relu'] = nn.LeakyReLU()
            componets['maxpool'] = nn.MaxPool2d(2, 2)
            modules.append(
                nn.Sequential(componets
                              )
            )
            in_channels = conv_out_channels
        backbone_componets = OrderedDict()
        for i, m in enumerate(modules):
            backbone_componets[f'layer{i}'] = m
        self.backbone = nn.Sequential(backbone_componets)
        if not self.use_global_pool:
            self.num_features = math.prod(get_output_size(self.backbone, input_size))
        else:
            self.num_features = conv_dims[-1][0]  # format is (out_channels, kernel_size)

        fc_layers_dims = hidden_dims
        if len(fc_layers_dims) > 0:
            # TODO: dropout should be a parameter
            self.fc = get_mlp(self.num_features, num_outputs, layers=fc_layers_dims, dropout=0.2)
        else:
            self.fc = PlainLayer()

    def forward(self, x):
        x = self.backbone(x)
        if not self.use_global_pool:
            x = torch.flatten(x, 1)
        else:
            x = nn.functional.adaptive_max_pool2d(x, output_size=1)
        x = self.fc(x)
        return x


def get_backbone(model_name, num_outputs, freeze='No', pretrained=True, conv_only=False, layers=None, conv_dims=None,
                 input_size=None, *args, **kwargs):
    """
    Get backbone model for metric learning
    :param input_size:
    :param model_name:
    :param num_outputs:
    :param freeze:
    :param pretrained:
    :param conv_only:
    :param layers:
    :param conv_dims:
    :return:
    """
    # assert the num_outputs is given when layers is not None
    if layers is not None:
        assert num_outputs is not None, 'num_outputs should be given when layers is not None'
    print(f'Creating model {model_name} with {num_outputs} outputs')
    print('Warning: if layers is not None, num_outputs is not used')
    if conv_only:
        print('Warning: conv_only is True, num_outputs and layers is not used')
    if model_name == 'resnet101':
        weights = models.ResNet101_Weights.DEFAULT if pretrained else None
        T = weights.transforms()
        backbone = models.resnet101(weights=weights)
        if freeze == 'yes':
            freeze_model(backbone)
        elif freeze != 'no':
            backbone = freeze_before_conv(backbone, last_conv=freeze)
            print(f"Freezing all layers before {freeze}")
        num_features = backbone.fc.in_features
        backbone.num_features = num_features
        backbone.fc = PlainLayer() if conv_only else get_mlp(num_features, num_outputs, layers=layers)
        print(' trainable parameters:')
        print_trainable_parameters(backbone)
    elif model_name == 'resnet50':
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        T = weights.transforms()
        backbone = models.resnet50(weights=weights)
        if freeze == 'yes':
            backbone = freeze_model(backbone)
        elif freeze != 'no':
            backbone = freeze_before_conv(backbone, last_conv=freeze)
            print(f"Freezing all layers before {freeze}")
        num_features = backbone.fc.in_features
        backbone.num_features = num_features
        backbone.fc = PlainLayer() if conv_only else get_mlp(num_features, num_outputs,
                                                             layers=layers)  # nn.Linear(num_features, num_outputs)
        print(' trainable parameters:')
        print_trainable_parameters(backbone)
    elif model_name == 'resnet18':
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        T = weights.transforms()
        backbone = models.resnet18(weights=weights)
        if freeze == 'yes':
            backbone = freeze_model(backbone)
        elif freeze != 'no':
            backbone = freeze_before_conv(backbone, last_conv=freeze)
            print(f"Freezing all layers before {freeze}")
            print_trainable_parameters(backbone)
        num_features = backbone.fc.in_features
        backbone.num_features = num_features
        backbone.fc = PlainLayer() if conv_only else get_mlp(num_features, num_outputs,
                                                             layers=layers)  # nn.Linear(num_features, num_outputs)
        print(' trainable parameters:')
        print_trainable_parameters(backbone)
    elif model_name == 'vgg19':
        weights = models.VGG19_Weights.DEFAULT if pretrained else None
        T = weights.transforms()
        backbone = models.vgg19(weights=weights)
        if freeze == 'yes':
            backbone = freeze_model(backbone)
        elif freeze != 'no':
            backbone = freeze_before_conv(backbone, last_conv=freeze)
            print(f"Freezing all layers before {freeze}")
            print_trainable_parameters(backbone)
        num_features = 512 * 7 * 7  # backbone.classifier.in_features
        backbone.num_features = num_features
        backbone.classifier = PlainLayer() if conv_only else get_mlp(num_features,
                                                                     num_outputs)  # nn.Linear(num_features, num_outputs)
        print(' trainable parameters:')
        print_trainable_parameters(backbone)
    elif model_name == 'efficientnet-b0':
        weights = models.EfficientNet_B0_Weights.DEFAULT
        T = weights.transforms()
        backbone = models.efficientnet_b0(weights=weights)
        if freeze == 'yes':
            backbone = freeze_model(backbone)
        elif freeze != 'no':
            backbone = freeze_before_conv(backbone, last_conv=freeze)
            print(f"Freezing all layers before {freeze}")
            print_trainable_parameters(backbone)
        num_features = backbone.classifier[1].in_features
        backbone.num_features = num_features
        backbone.classifier = PlainLayer() if conv_only else get_mlp(num_features,
                                                                     num_outputs)  # nn.Linear(num_features, num_outputs)
        print(' trainable parameters:')
        print_trainable_parameters(backbone)
    elif model_name == 'efficientnet-b1':
        weights = models.EfficientNet_B1_Weights.DEFAULT if pretrained else None
        T = weights.transforms()
        backbone = models.efficientnet_b1(weights=weights)
        if freeze == 'yes':
            backbone = freeze_model(backbone)
        elif freeze != 'no':
            backbone = freeze_before_conv(backbone, last_conv=freeze)
            print(f"Freezing all layers before {freeze}")
            print_trainable_parameters(backbone)
        num_features = backbone.classifier[1].in_features
        backbone.num_features = num_features
        backbone.classifier = PlainLayer() if conv_only else get_mlp(num_features, num_outputs)
        print(' trainable parameters:')
        print_trainable_parameters(backbone)
    elif model_name == 'efficientnet-b2':
        weights = models.EfficientNet_B2_Weights.DEFAULT if pretrained else None
        T = weights.transforms()
        backbone = models.efficientnet_b2(weights=weights)
        if freeze == 'yes':
            backbone = freeze_model(backbone)
        elif freeze != 'no':
            backbone = freeze_before_conv(backbone, last_conv=freeze)
            print(f"Freezing all layers before {freeze}")
            print_trainable_parameters(backbone)
        num_features = backbone.classifier[1].in_features
        backbone.num_features = num_features
        backbone.classifier = PlainLayer() if conv_only else get_mlp(num_features, num_outputs)
        print(' trainable parameters:')
        print_trainable_parameters(backbone)

    elif model_name == 'vgg16':
        weights = models.VGG16_Weights.DEFAULT if pretrained else None
        T = weights.transforms()
        backbone = models.vgg16(weights=weights)
        if freeze == 'yes':
            backbone = freeze_model(backbone)
        elif freeze != 'no':
            backbone = freeze_before_conv(backbone, last_conv=freeze)
            print(f"Freezing all layers before {freeze}")
            print_trainable_parameters(backbone)
        num_features = 512 * 7 * 7  # backbone.classifier.in_features
        backbone.num_features = num_features
        backbone.classifier = PlainLayer() if conv_only else get_mlp(num_features, num_outputs, layers=layers,
                                                                     add_flatten=True)  # nn.Linear(num_features, num_outputs)
        print(' trainable parameters:')
        print_trainable_parameters(backbone)
    elif model_name == 'cnn':
        conv_dims = [(96, 1), (256, 1), (384, 1), (384, 1)] if conv_dims is None else conv_dims
        use_global_pooling = False if 'use_global_pooling' not in kwargs else kwargs['use_global_pooling']
        backbone = SmallCNN(num_outputs, conv_dims=conv_dims, hidden_dims=[],
                            input_size=(3, 224, 224) if input_size is None else input_size,
                            use_global_pool=use_global_pooling)
        T = create_pretrained_transforms()
        backbone.fc = PlainLayer() if conv_only else get_mlp(backbone.num_features, num_outputs,
                                                             layers=layers)  # nn.Linear(num_features, num_outputs)
    else:
        raise Exception(f'model name {model_name} is not defined')
    print('Created backbone model: ', model_name)
    print('Number of trainable parameters:', sum(p.numel() for p in backbone.parameters() if p.requires_grad))
    return backbone, T


def create_pretrained_transforms():
    """
    Create transforms for pretrained models simple that includes normalization and resizing to 224x224

    :return:
    """
    T = transforms.Compose([
        transforms.Resize(240),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    return T
