import os
import torch
from pathlib import Path
from torchvision.transforms import v2 as T
from torchvision.transforms.v2 import Compose
import subprocess

from bsa.config import Config
from bsa.datasets.multiviewimages import MVImagesDataset
from bsa.datasets.transforms.resize import SpatialTransformer3D
from bsa.metriclearning.autoencoder_learner import AutoencoderLearner
from bsa.models.voxels.volume_cnn import BrainStructureCNN
from bsa.models.multiview.mvcnn import MultiViewCNN

C = Config()

from bsa.datasets.cifar10_data_set import Cifar10Dataset
from bsa.datasets.faust_data_set import FaustImagesDataset, FaustDataset

if C.torch_geometric:
    from bsa.datasets.hipptg_data_set import HippImagesDataset, HippDataset
    from bsa.datasets.cylindertg_data_set import CylinderDataset
    from bsa.models.pointcloud.pointnet_transformer import PointNetTransformers
    from bsa.models.pointcloud.pointnet_basic import PointNetBasic
    from bsa.models.pointcloud.pointnet_pp import PointNetPP
    from bsa.preprocessing.preprocess_torch_geo import preprocess_tg
else:
    from bsa.datasets.hipp_data_set import HippImagesDataset, HippDataset
    from bsa.datasets.cylinder_data_set import CylinderDataset
from bsa.metriclearning.classification_learner import ClassificationLearner
from bsa.metriclearning.metric_learner import MetricLearner, EmbeddingDataset
from bsa.datasets.mnist_data_set import MNISTDataset

from bsa.models.geodesic.geocnn import MetricLearningCNN, GeodesicCNN

if C.torch_geometric:
    pass
from bsa.preprocessing.preprocess_cylinders import preprocess_cylinders
from bsa.preprocessing.preprocess_hipp import preprocess_hipp
from bsa.preprocessing.preprocess_shapenet40 import preprocess_shapenet40
from bsa.preprocessing.preprocess_spheres import preprocess_spheres
from bsa.datasets.shapenet40_data_set import Shapenet40Dataset

from bsa.datasets.spheres_data_set import SphereDataset

if C.torch_geometric:
    from bsa.datasets.transforms.builder import pointnet_transform


def get_output_dense_from_weights(weights):
    matrices_w = []
    for k in weights.keys():
        if k.startswith('output_dense') and k.endswith('weight'):
            print(k)
            print(weights[k].shape)
            u, v = weights[k].shape
            matrices_w.append([v, u])
    modules = torch.nn.ModuleList()
    for i, (u, v) in enumerate(matrices_w):
        modules.append(torch.nn.Linear(u, v))
        if i < len(matrices_w) - 1:
            modules.append(torch.nn.ReLU())
    output_dense = torch.nn.Sequential(*modules)
    return output_dense


def comparare_output_dense(weights, output_dense):
    matrice_w = []
    for k in weights.keys():
        if k.startswith('output_dense') and k.endswith('weight'):
            print(k)
            print(weights[k].shape)
            if len(weights[k].shape) == 1:
                # this is a bias
                continue
            u, v = weights[k].shape

            matrice_w.append([v, u])
    weights_output_dense = output_dense.state_dict()
    matrices_w_2 = []
    for k in weights_output_dense.keys():
        if k.endswith('weight'):
            print(k)
            print(weights_output_dense[k].shape)
            if len(weights_output_dense[k].shape) == 1:
                # this is a bias
                continue
            u, v = weights_output_dense[k].shape
            matrices_w_2.append([v, u])

    return matrice_w == matrices_w_2


def replace_matching_layers(output_dense_target, output_dense_source):
    """
    Replace matching layers in output_dense_target with layers from output_dense_source.
    :param output_dense_target: target output dense layer
    :param output_dense_source: source output dense layer
    :return: modified output_dense_target
    """
    for name, layer in output_dense_target.named_children():
        if isinstance(layer, torch.nn.Linear):
            if name in output_dense_source._modules:
                source_layer = output_dense_source._modules[name]
                if isinstance(source_layer, torch.nn.Linear):
                    layer.weight = source_layer.weight
                    layer.bias = source_layer.bias
            else:
                print(f"Layer {name} not found in source. Keeping target layer.")
    return output_dense_target


class Factory:
    def __init__(self, config_file=None, *args, **kwargs):
        if config_file is not None:  # BUG: THIS IS HACK!!! FIX IT
            print('getting configuration from the config file')
            self.config = C.descriptors
            self.C = C
            self.data_dir = self.C.training["data_dir"]
            self.layer_conf = self.config["layer_conf"]
            self.downsize_dim = self.config["downsize_dim"]
            self.backbone_name = self.config["backbone_name"]
            self.signal_dim = self.config["signal_dim"]
            self.n_radial = self.config["n_radial"]
            self.n_angular = self.config["n_angular"]
            self.num_vertices = self.config["num_vertices"]
            self.variant = self.config["variant"]
            self.num_classes = self.config["num_classes"]
            self.model_name = self.config["model"]
            # in images?
            self.in_images = self.C.training["in_images"]
            self.template_radius = self.config["template_radius"] if "template_radius" in self.config else None
            self.batch_size = self.C.training["batch_size"]
            self.init_lr = self.C.training["init_lr"]
            self.weight_decay = self.C.training.get("weight_decay")
            self.learner = self.C.training["learner"]
            self.logging_dir = self.C.training["logging_dir"]
            self.dataset_name = self.C.dataset_config['dataset_name']
            self.registration_path = self.C.dataset_config['registration_path']
            self.compute_shot = self.config['compute_shot']
            self.geodesic_diameters_path = self.config['geodesic_diameters_path']
            self.precomputed_gpc_radius = self.config['precomputed_gpc_radius']
            self.processes = self.config['processes']
            self.add_noise = self.config['add_noise']
            self.feature_function = C.preprocess_config['feature_function']
            self.spherical_coordinate_method = C.preprocess_config['spherical_coordinate_method']
            self.normalize = self.config['normalize']
            self.global_pool = self.config['global_pool']
            self.embeddings_plot_freq = C.training['embeddings_plot_freq']
            self.distance = self.C.training['distance']
            self.embeddings_layer_name = self.C.training['embeddings_layer_name']
            self.preprocess_method = self.C.preprocess_config['method']
            self.steps_budget = self.C.training.get('steps_budget', -1)
            self.grad_accum_steps = self.C.training.get('grad_accum_steps')
            # self.in_shape = self.config['in_shape'] if 'in_shape' in self.config else None
        else:
            self.config = None
            self.C = None
            # getting data from kargs TODO: maybe not the best way to do this to have two ways to get the data
            self.data_dir = kwargs["data_dir"]
            self.layer_conf = kwargs["layer_conf"]
            self.downsize_dim = kwargs["downsize_dim"]
            self.backbone_name = kwargs["backbone_name"]
            self.signal_dim = kwargs["signal_dim"]
            self.n_radial = kwargs["n_radial"]
            self.n_angular = kwargs["n_angular"]
            self.num_vertices = kwargs["num_vertices"]
            self.variant = kwargs["variant"]
            self.num_classes = kwargs["num_classes"]
            self.model_name = kwargs["model_name"]
            # in images?
            self.in_images = kwargs["in_images"]
            self.template_radius = kwargs["template_radius"] if "template_radius" in kwargs else None
            self.batch_size = kwargs["batch_size"]
            self.init_lr = kwargs["init_lr"]
            self.weight_decay = kwargs.get("weight_decay")  # default to 0.0 if not provided
            self.learner = kwargs["learner"]
            self.logging_dir = kwargs["logging_dir"]
            self.dataset_name = kwargs['dataset_name']
            self.registration_path = kwargs['registration_path']
            self.compute_shot = kwargs['compute_shot']
            self.geodesic_diameters_path = kwargs['geodesic_diameters_path']
            self.precomputed_gpc_radius = kwargs['precomputed_gpc_radius']
            self.processes = kwargs['processes']
            self.add_noise = kwargs['add_noise']
            self.feature_function = kwargs['feature_function']
            self.spherical_coordinate_method = kwargs['spherical_coordinate_method']
            self.normalize = kwargs['normalize']
            self.embeddings_plot_freq = kwargs.get('embeddings_plot_freq')
            self.distance = kwargs.get('distance')
            self.embeddings_layer_name = kwargs['embeddings_layer_name']
            self.preprocess_method = kwargs.get('preprocess_method', 'preprocess_shapenet40')
            self.steps_budget = kwargs.get('steps_budget', -1)
            self.global_pool= kwargs.get('global_pool', None)
            self.grad_accum_steps = kwargs.get('grad_accum_steps', 1)
            # self.in_shape = kwargs['in_shape'] if 'in_shape' in kwargs else None

    def make_model(self, DSet, device, *args, **kwargs):
        # create the model

        kwargs["dropout"] = C.descriptors["dropout"]
        kwargs["use_dense_bn"] = C.descriptors["use_dense_bn"]
        kwargs['global_pool'] = self.global_pool

        if "metric_learning_cnn" == self.model_name:
            # this is for iamges
            model = MetricLearningCNN(
                adapt_data=DSet(self.data_dir, set_type=0, device=device, *args, **kwargs),
                layer_conf=self.layer_conf,
                downsize_dim=self.downsize_dim,
                backbone=self.backbone_name,
                *args,
                **kwargs
            )
            model_name = f'MetricLearningCNN_{self.backbone_name}'
        elif self.model_name == 'mvcnn':
            model = MultiViewCNN(signal_dim=self.signal_dim,
                                 layer_conf=self.layer_conf,
                                 downsize_dim=self.downsize_dim,
                                 normalize=self.normalize,
                                 *args, **kwargs)
            model_name = 'mvcnn_' + self.backbone_name
        elif self.model_name == 'imcnn':
            preprocess_zip = f"{self.data_dir}.zip"
            model = GeodesicCNN(
                signal_dim=self.signal_dim,
                kernel_size=(self.n_radial, self.n_angular),
                template_radius=self.template_radius,
                adapt_data=DSet(preprocess_zip, set_type=0, only_signal=True, num_vertices=self.num_vertices,
                                device=device, *args, **kwargs),
                layer_conf=self.layer_conf,
                downsize_dim=self.downsize_dim,
                variant=self.variant,
                num_vertices=self.num_vertices,
                compute_cov=True,
                normalize=self.normalize,
                dropout=C.descriptors["dropout"],
                use_dense_bn=C.descriptors["use_dense_bn"],
                # * args,
                # **kwargs
            )
            model_name = 'imcnn_' + self.variant
        elif self.model_name.startswith('pointnet'):
            if "Transformer" in self.model_name:
                model = PointNetTransformers(
                    signal_dim=self.signal_dim,
                    layer_conf=self.layer_conf,
                    downsize_dim=self.downsize_dim,
                    normalize=self.normalize,
                    *args,
                    **kwargs
                )
                model_name = 'pointnetTransformer'
            elif "Basic" in self.model_name:
                kwargs['points_dim'] = C.training['pointnet_args']['points_dim']
                kwargs['feature_transform'] = C.training['pointnet_args']['feature_transform']
                model = PointNetBasic(
                    signal_dim=self.signal_dim,
                    layer_conf=self.layer_conf,
                    downsize_dim=self.downsize_dim,
                    normalize=self.normalize,
                    *args,
                    **kwargs
                )
                model_name = 'pointnetBasic'
            elif "PP" in self.model_name:
                model = PointNetPP(
                    signal_dim=self.signal_dim,
                    layer_conf=self.layer_conf,
                    downsize_dim=self.downsize_dim,
                    normalize=self.normalize,
                    *args,
                    **kwargs
                )
                model_name = 'pointnetPP'
            else:
                raise ValueError(f"Unknown pointnet model name: {self.model_name}")
        elif 'spiral' == self.model_name:
            from bsa.models.mesh.spiralcnn import SpiralNetPP, SpiralNetPPDown
            from bsa.spiralnet.utils import compute_spiral_indices, compute_spiral_indices_with_pools
            from bsa.models.mesh.spiralcnn import SpiralNetPPV1, SpiralNetV2, SpiralNetV3, SpiralNetV4, SpiralNetV5
            # compute the spiral indices

            preprocess_zip = f"{self.data_dir}.zip"
            sample = \
            DSet(preprocess_zip, set_type=3, device=device, num_vertices=self.num_vertices, batch_channel=False, *args,
                 **kwargs)[0]
            print('sprial args', C.training['spiral_args'])
            print('spiral architecture: ', self.layer_conf)
            
            # Hard-coded python bin path to run the spiral, since geoconvTG doen't fit with psbody.
            home = os.path.expanduser("~")
            python_bin = f"{home}/anaconda3/envs/spiral/bin/python"

            # check the spiral file
            def get_spiral_parameters(spiral_file, is_pool=False):
                """Get the spiral paramters, indices, and down transforms if is_pool is True, otherwise just the indices
                    if is_pool is True the it needs to compute the pickled file, internally it deals if the file
                    exist or not. so I just need to make sure tha the root_dir exists.
                """

                if is_pool:
                    if spiral_file is None:
                        # create a spiral file name based on the parameters
                        spiral_dir = "spiral_data_" + str(self.layer_conf)
                    else:
                        spiral_dir = C.training['spiral_args']['spiral_file']
                        if Path(spiral_dir).is_file():
                            raise ValueError(f"Spiral file {spiral_dir} is a file, but it should be a directory containing the spiral indices and transforms.")
                    spiral_file = os.path.join(spiral_dir, "spiral_indices.pkl")
                    # now create the spiral file if it doesn't exist
                    if not Path(spiral_file).is_file():
                        # make dir
                        os.makedirs(spiral_dir, exist_ok=True)
                        print(f"Spiral file {spiral_file} does not exist. Creating it...")
                        # running the script to create the spiral file
                        assert len(C.training[
                                       "spiral_args"]) > 0, "Spiral arguments must be provided to create the spiral file"
                        assert len(C.training["spiral_args"][
                                       "pools"]) > 0, "Pooling factors must be provided to create the spiral file"
                        assert len(C.training["spiral_args"][
                                       "spiral_lengths"]) > 0, "Spiral lengths must be provided to create the spiral file"
                        # check both files are the same
                        assert len(C.training["spiral_args"]["pools"]) == len(C.training["spiral_args"][
                                                                                  "spiral_lengths"]), "Length of pooling factors and spiral lengths must be the same to create the spiral file"
                        # run comand in terminal
                        config_file_name = os.path.join(spiral_dir, "config.ini")
                        C.save_to_file(config_file_name)
                        command = (f"{python_bin} scripts/create_spiral_pool_data.py "
                                   f"--reference_mesh_path {C.descriptors['reference_mesh_path']} "
                                   f"--spiral_length {C.training['spiral_args']['spiral_length']} "
                                   f"--dilation {C.training['spiral_args']['dilation']} "
                                   f"--pools {' '.join(map(str, C.training['spiral_args']['pools']))} "
                                   f"--root_dir {spiral_dir}")
                        print(f"Running command: {command}")
                        command_list = [x for x in command.split(" ") if
                                        x]  # split the command into a list and remove empty strings
                        subprocess.run(command_list)
                        # check file is created
                        assert Path(spiral_file).is_file(), f"Spiral file {spiral_file} was not created."
                    else:
                        print(f"Spiral file {spiral_file} exists. Loading it...")
                    template_file = C.descriptors['reference_mesh_path']
                    # this will create the file or loaded
                    _spiral_indices_list, _down_trans, _ = compute_spiral_indices_with_pools(template_file,
                                                                                             C.training['spiral_args'][
                                                                                                 'dilation'],
                                                                                             spiral_lengths=
                                                                                             C.training['spiral_args'][
                                                                                                 'spiral_lengths'],
                                                                                             pools=
                                                                                             C.training['spiral_args'][
                                                                                                 'pools'],
                                                                                             root_dir=spiral_dir)

                else:
                    # if no pooling the spiral file is not needed, we can compute the indices on the fly
                    if spiral_file is not None:
                        print(f"Spiral file {spiral_file} provided but not needed since the model does not require pooling. Ignoring it.")
                    else:
                        print("Model does not require pooling, computing spiral indices on the fly.")
                    _spiral_indices_list = compute_spiral_indices(sample[0][0],
                                                         spiral_length=C.training['spiral_args']['spiral_length'],
                                                         dilation=C.training['spiral_args']['dilation'])
                    _down_trans = None
                return _spiral_indices_list, _down_trans

            # now we switch between the model version V1 to V5
            
            if self.layer_conf == "V1":
                print("Using spiral net pp without pooling one layer")
                spiral_indices_list, _ = get_spiral_parameters(C.training['spiral_args']['spiral_file'], is_pool=False)
                model = SpiralNetPPV1(
                            signal_dim=self.signal_dim,
                            layer_conf=self.layer_conf,
                            downsize_dim=self.downsize_dim,
                            normalize=self.normalize,
                            spiral_indices_list=spiral_indices_list,
                            classification = C.training['spiral_args'].get("classification", False),
                            num_classes = C.descriptors["num_classes"],
                            *args,
                            **kwargs
                        )
            elif self.layer_conf == "V2":
                print("Using spiral net PP varia with two layers and no pool")
                spiral_indices_list, _ = get_spiral_parameters(C.training['spiral_args']['spiral_file'], is_pool=False)
                model = SpiralNetV2(
                    signal_dim=self.signal_dim,
                    layer_conf=self.layer_conf,
                    downsize_dim=self.downsize_dim,
                    normalize=self.normalize,
                    spiral_indices_list=spiral_indices_list,
                    classification=C.training['spiral_args'].get("classification", False),
                    num_classes=C.descriptors["num_classes"],
                    *args,
                    **kwargs
                )
            elif self.layer_conf == "V3":
                print("Using SpirnalNet++ variant with three layers and pool")

                spiral_indices_list, down_trans = get_spiral_parameters(C.training['spiral_args']['spiral_file'], is_pool=True)
                model = SpiralNetV3(
                        signal_dim=self.signal_dim,
                        layer_conf=self.layer_conf,
                        downsize_dim=self.downsize_dim,
                        normalize=self.normalize,
                        spiral_indices_list=spiral_indices_list,
                        down_transforms=down_trans,
                        classification=C.training['spiral_args'].get("classification", False),
                        num_classes=C.descriptors["num_classes"],
                        *args,
                        **kwargs
                    )
            elif self.layer_conf == "V4":
                print("Using SpirnalNet++ variant with three layers and no pool")
                spiral_indices_list, _ = get_spiral_parameters(C.training['spiral_args']['spiral_file'], is_pool=False)
                model = SpiralNetV4(
                    signal_dim=self.signal_dim,
                    layer_conf=self.layer_conf,
                    downsize_dim=self.downsize_dim,
                    normalize=self.normalize,
                    spiral_indices_list=spiral_indices_list,
                    classification=C.training['spiral_args'].get("classification", False),
                    num_classes=C.descriptors["num_classes"],
                    *args,
                    **kwargs
                )
            elif self.layer_conf == "V5":
                print("Using SpirnalNet++ variant with four layers and pool")
                spiral_indices_list, down_trans = get_spiral_parameters(C.training['spiral_args']['spiral_file'], is_pool=True)
                model = SpiralNetV5(
                    signal_dim=self.signal_dim,
                    layer_conf=self.layer_conf,
                    downsize_dim=self.downsize_dim,
                    normalize=self.normalize,
                    spiral_indices_list=spiral_indices_list,
                    down_transforms=down_trans,
                    classification=C.training['spiral_args'].get("classification", False),
                    num_classes=C.descriptors["num_classes"],
                    *args,
                    **kwargs
                )
            else:
                raise ValueError("Unknown spiral architecture version: " + self.layer_conf)
            # if C.training['spiral_args']['spiral_file'] is not None:
            #     root_dir = C.training['spiral_args']['spiral_file'] # ./spiral_data/
            #     spiral_file = os.path.join(root_dir, "spiral_indices.pkl")
            #     assert Path(spiral_file).is_file(), f"Spiral file {spiral_file} does not exist."
            #     template_file = C.descriptors['reference_mesh_path']
            #     spiral_indices_list, down_trans,_  = compute_spiral_indices_with_pools(template_file,
            #                                                                                   c.training['spiral_args']['dilation'],
            #                                                                                   spiral_lengths=c.training['spiral_args']['spiral_lengths'],
            #                                                                                   pools=c.training['spiral_args']['pools'],
            #                                                                                     root_dir=root_dir
            #                                                                                   )
            #     model = SpiralNetPPDown(
            #         signal_dim=self.signal_dim,
            #         layer_conf=self.layer_conf,
            #         downsize_dim=self.downsize_dim,
            #         normalize=self.normalize,
            #         spiral_indices_list=spiral_indices_list,
            #         down_transforms=down_trans,
            #         classification=C.training['spiral_args'].get("classification", False),
            #         num_classes=C.descriptors["num_classes"],
            #         *args,
            #         **kwargs
            #     )
            # else:
            #     spiral_indices = compute_spiral_indices(sample[0][0],
            #                                             spiral_length=C.training['spiral_args']['spiral_length'],
            #                                             dilation=C.training['spiral_args']['dilation'])
            #
            #     model = SpiralNetPP(
            #         signal_dim=self.signal_dim,
            #         layer_conf=self.layer_conf,
            #         downsize_dim=self.downsize_dim,
            #         normalize=self.normalize,
            #         spiral_indices=spiral_indices,
            #         classification = C.training['spiral_args'].get("classification", False),
            #         num_classes = C.descriptors["num_classes"],
            #         *args,
            #         **kwargs
            #     )
            model_name = 'spiral'

        elif self.model_name == "monet":
            from bsa.models.geodesic.monet import MoNet
            monet_args = C.training['monet_args']
            model = MoNet(
                signal_dim=self.signal_dim,
                layer_conf=self.layer_conf,
                downsize_dim=self.downsize_dim,
                normalize=self.normalize,
                pseudo_dim=monet_args['pseudo_dim'],
                *args,
                **kwargs
            )
            model_name = 'monet'

        elif self.model_name == "gcn_simple":
            from bsa.models.graph.gcn_simple import GCNSimple
            model = GCNSimple(
                signal_dim=self.signal_dim,
                layer_conf=self.layer_conf,
                downsize_dim=self.downsize_dim,
                normalize=self.normalize,
                *args,
                **kwargs
            )
            model_name = "gcnsimple"
        elif self.model_name == "splinecnn":
            from bsa.models.graph.splinecnn import SplineCNN
            spline_args = C.training['spline_args']
            model = SplineCNN(
                signal_dim=self.signal_dim,
                layer_conf=self.layer_conf,
                downsize_dim=self.downsize_dim,
                normalize=self.normalize,
                pseudo_dim=spline_args['pseudo_dim'],
                degree= spline_args['degree'],
                open_spline = spline_args['open_spline'],
                *args,
                **kwargs
            )
            model_name = 'splinecnn'
        elif self.model_name == "s2cnn":
            from bsa.models.spheres.s2cnn import S2CNNModel
            model = S2CNNModel(
                signal_dim=self.signal_dim,
                layer_conf=self.layer_conf,
                downsize_dim=self.downsize_dim,
                normalize=self.normalize,
                *args,
                **kwargs
            )
            model_name = 's2cnn'

        elif self.model_name == "bscnn":
            model = BrainStructureCNN(signal_dim=self.signal_dim,
            layer_conf=self.layer_conf, normalize=self.normalize, *args, **kwargs)
            model_name = 'bscnn'
        elif self.model_name == "gcndense":
            from bsa.models.graph.gcn import GCN as GCNDense
            model = GCNDense(signal_dim=self.signal_dim,
                             layer_conf=self.layer_conf,
                             downsize_dim=self.downsize_dim,
                             normalize=self.normalize,
                             *args,
                             **kwargs)
            model_name = 'gcndense'
        else:
            raise ValueError(f"Unknown model name: {self.model_name}")
        model.to(device)
        print('model created')
        print(model)
        # load model weight if provided
        if 'model_path' in kwargs and kwargs['model_path'] is not None:
            print('loading model weights from: ', kwargs['model_path'])
            weights = torch.load(kwargs['model_path'])
            output_dense_original = None
            if comparare_output_dense(weights, model.output_dense):
                print('output dense is the same')
            else:
                output_dense_from_weights = get_output_dense_from_weights(weights)
                output_dense_original = model.output_dense
                model.output_dense = output_dense_from_weights
            try:
                model.load_state_dict(weights, strict=False)
            except RuntimeError as e:
                print(f"Error loading model weights: {e}")
                print("Model backbone is not compatible with the loaded weights.")
                for name, param in model.named_parameters():
                    if param.requires_grad:
                        print(name)
                print('versus')
                for name, param in model.named_parameters():
                    if param.requires_grad:
                        print(name)
                print('continuing with the model without loading the weights')
            if output_dense_original is not None:
                model.output_dense = replace_matching_layers(output_dense_original, model.output_dense)
                print('output dense restored to original')

        # print the trainable parameters
        self._print_safe_trainable_parameters(model)
        print('Setting device to: ', device)
        model.to(device)
        return model, model_name

    def _print_safe_trainable_parameters(self, model):
        from torch.nn.parameter import UninitializedParameter
        def second_attempt():
            try:
                total_params = 0
                uninitialized_params = 0
                for p in model.parameters():
                    if p.requires_grad:
                        if isinstance(p, UninitializedParameter):
                            print("Found uninitialized parameter, won't be use for the count.")
                            uninitialized_params += 1
                        else:
                            total_params += p.numel()
                if uninitialized_params > 0:
                    print(f"Trainable parameters (excluding {uninitialized_params} uninitialized): {total_params}")
                else:
                    print(f"Trainable parameters: {total_params}")
                # now the names
                for name, param in model.named_parameters():
                    if param.requires_grad:
                        if isinstance(param, UninitializedParameter):
                            print(f"{name} is uninitialized")
                        else:
                            print(name)
            except Exception as e:
                print(f"Second attempt also failed due to: {e}")
                print("Skipping detailed parameter count.")
        try:
            print('Trainable parameters: ', sum(p.numel() for p in model.parameters() if p.requires_grad))
            for name, param in model.named_parameters():
                if param.requires_grad:
                    print(name)
        except ValueError as e:
            print(f"Could not print trainable parameters due to: {e}")
            print("I will attempt something more safe")
            second_attempt()
        except Exception as e:
            print(f"Could not print trainable parameters due to: {e}")
        finally:
            print("Continuing...")


    def make_trainer(self, DSet, model, device,
                     exp_number,
                     *args,
                     **kwargs
                     ):

        if self.learner == 'MetricLearner':
            Learner = MetricLearner
            kwargs["steps_budget"] = self.steps_budget
            kwargs["grad_accum_steps"] = self.grad_accum_steps
        elif self.learner == "AutoencoderLearner":
            Learner = AutoencoderLearner
            kwargs['embeddings_layer_name'] = self.embeddings_layer_name
        elif self.learner == 'ClassificationLearner':
            Learner = ClassificationLearner
            kwargs['embeddings_layer_name'] = self.embeddings_layer_name
        else:
            raise ValueError(f"Unknown learner: {self.learner}")
        preprocess_zip = f"{self.data_dir}.zip"
        metric_trainer = Learner(
            model=model,
            dataset=DSet(self.data_dir if self.in_images else preprocess_zip, set_type=0, device=device,
                         num_vertices=self.num_vertices, batch_channel=False, *args, **kwargs),
            device=device,
            decay_rate=0.99,
            decay_steps=500,
            prev_steps=0,
            init_lr=self.init_lr,
            batch_size=self.batch_size,
            in_images=self.in_images,
            logging_dir=self.logging_dir,
            exp_number=exp_number,
            embeddings_plot_freq=self.embeddings_plot_freq,
            weight_decay=self.weight_decay,
            distace=self.distance,
            normalize=self.normalize,
            *args,
            **kwargs
        )
        return metric_trainer

    def create_dataset(self):

        if self.dataset_name.endswith("_sphere"):
            assert self.dataset_name.startswith("hippocampus_") or self.dataset_name.startswith(
                "faust") or self.dataset_name.startswith("shapenet40")
            if self.in_images:
                raise NotImplementedError("Sphere with images is not implemented")
            # DEVNOTE: the HippDataset will be used for all the sphere datasets toward a dataset class for data structure
            DSet = SphereDataset
        elif self.dataset_name == 'cylinders' or self.dataset_name == 'cylinders_tg':
            if self.in_images:
                raise ValueError('cylinder with images in not implemented')
            DSet = CylinderDataset
            print('loaded cylinder dataset')
        elif self.dataset_name in ['hippocampus_age', 'hippocampus_age_tg', 'hippocampus_adni', 'hippocampus_adni_tg']:
            # TODO: change to a general hippocampus not _ blah blah            # TODO: change to a general hippocampus not _ blah blah
            DSet = HippImagesDataset if self.in_images else HippDataset
            print('loaded hipp dataset')
        elif self.dataset_name == "mv": # TODO: this will be hippocampus_mv, cylinders_mv, faust_mv, shapenet40_mv and so
            DSet = MVImagesDataset
        elif self.dataset_name == 'faust':
            DSet = FaustImagesDataset if self.in_images else FaustDataset
            print('loaded faust dataset')
        elif self.dataset_name == 'shapenet40':
            if self.in_images:
                raise NotImplementedError("Shapenet40 with images is not implemented")
            DSet = Shapenet40Dataset
            print('loaded shapenet40 dataset')
        elif self.dataset_name == 'mnist':
            DSet = MNISTDataset if self.in_images else None  # MnistDatasetSphere TODO: here impel eneed to implement the sphere
            print('loaded mnist dataset')
        elif self.dataset_name == 'embeddings':
            DSet = EmbeddingDataset
            print('loaded embeddings dataset')
        elif self.dataset_name == 'cifar10':
            DSet = Cifar10Dataset
            print('loaded cifar10 dataset')
        else:
            raise ValueError(f"Unknown dataset name: {self.dataset_name}")
        return DSet

    def preprocess_data(self):
        template_radius = None
        # if (not self.in_images and self.dataset_name == 'cylinders' or self.dataset_name == 'faust'
        #         or self.dataset_name == 'shapenet40' or self.dataset_name == 'hippocampus_age' or self.dataset_name.endswith(
        #         "_sphere") or self.dataset_name.endswith('tg') or self.dataset_name == 'hippocampus_adni'):
        if not self.in_images: # then requires preprocessing
            preprocess_zip = f"{self.data_dir}.zip"
            if not Path(preprocess_zip).is_file():
                # TODO: fix name to general mesh, eg. preocess_mesh
                # if self.dataset_name == "shapenet40":
                if self.preprocess_method == "preprocess_shapenet40":
                    template_radius = preprocess_shapenet40(
                        n_radial=self.n_radial,
                        n_angular=self.n_angular,
                        target_dir=preprocess_zip[:-4],
                        registration_path=self.registration_path,
                        shot=self.compute_shot,
                        geodesic_diameters_path=self.geodesic_diameters_path,
                        precomputed_gpc_radius=self.precomputed_gpc_radius,
                        processes=self.processes,
                        add_noise=self.add_noise
                    )
                # elif self.dataset_name == "hippocampus_age" or self.dataset_name == "hippocampus_adni":
                elif self.preprocess_method == "preprocess_hipp":
                    template_radius = preprocess_hipp(
                        n_radial=self.n_radial,
                        n_angular=self.n_angular,
                        target_dir=preprocess_zip[:-4],
                        registration_path=self.registration_path,
                        shot=self.compute_shot,
                        geodesic_diameters_path=self.geodesic_diameters_path,
                        precomputed_gpc_radius=self.precomputed_gpc_radius,
                        processes=self.processes,
                        add_noise=self.add_noise
                    )
                # elif self.dataset_name.endswith("_sphere"):
                #     assert self.dataset_name.startswith("hippocampus_age") or self.dataset_name.startswith(
                #         "faust") or self.dataset_name.startswith("shapenet40")
                elif self.preprocess_method == "preprocess_spheres":
                    template_radius = preprocess_spheres(
                        meshes_dir=self.registration_path,
                        target_dir=preprocess_zip[:-4],
                        feature_function=self.feature_function,
                        precomputed_gpc_radius=self.precomputed_gpc_radius,
                        spherical_coordinate_method=self.spherical_coordinate_method,
                    )
                # elif self.dataset_name.endswith('tg'):
                #     # preprocess with torch geometric
                #     assert self.dataset_name.startswith("hippocampus_age") or self.dataset_name.startswith(
                #         "faust") or self.dataset_name.startswith("shapenet40") or self.dataset_name.startswith(
                #         "cylinders") or self.dataset_name.startswith("hippocampus_adni")
                elif self.preprocess_method == "preprocess_tg":
                    template_radius = preprocess_tg(meshes_dir=self.registration_path,
                                                    target_dir=preprocess_zip[:-4],
                                                    feature_function=self.feature_function)
                elif self.preprocess_method == "preprocess_cylinders":
                    template_radius = preprocess_cylinders(
                        n_radial=self.n_radial,
                        n_angular=self.n_angular,
                        target_dir=preprocess_zip[:-4],
                        registration_path=self.registration_path,
                        shot=self.compute_shot,
                        geodesic_diameters_path=self.geodesic_diameters_path,
                        precomputed_gpc_radius=self.precomputed_gpc_radius,
                        processes=self.processes,
                        add_noise=self.add_noise
                    )
                elif self.preprocess_method == "preprocess_mv":
                    print("Preprocessing for multi-view dataset is not implemented yet.")
                    pass
                else:
                    raise ValueError(f"Unknown preprocessing method: {self.preprocess_method}")
            else:
                print(f"Found preprocess-results: '{preprocess_zip}'. Skipping preprocessing.")
        else:
            print(f"dataset {self.dataset_name} doesn't need preprocessing")

        return template_radius

    def create_transforms(self):
        # create the transforms based on model
        if self.model_name == 'MetricLearningCNN':
            transforms = None
        elif self.model_name == 'imcnn':
            transforms = None
        elif self.model_name == 'pointnetTransformer' or self.model_name == 'pointnetBasic' or self.model_name == 'pointnetPP':
            transforms = pointnet_transform()
        elif self.model_name == 'spiral':
            transforms = None
        elif self.model_name == 'gcndense':
            transforms = None
        elif self.model_name == 'bscnn':
            transforms = T.Compose([
                SpatialTransformer3D(mode='nearest', new_size=(128, 128, 128)),
            ])
        elif self.model_name == 'mvcnn':
            transforms = T.Compose([
                T.ToTensor(),
                T.Resize((224, 224)),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        elif self.model_name == 'monet':
            # this transformer is used for the dataloader and the model if thas the case
            from bsa.models.graph.graph_transforms import PolarCoordinatesTransformer
            from torch_geometric.transforms import Polar, Cartesian, Compose, KNNGraph
            if C.training['monet_args']['transform'].lower() == 'polar':
                transforms = PolarCoordinatesTransformer()
            elif C.training['monet_args']['transform'].lower() == 'cartesian':
                transforms = Cartesian(cat=False)
                # transforms = Compose([KNNGraph(k=6), Cartesian(cat=False)])
            else:
                transforms = None
        elif self.model_name == 'gcn_simple':
            # this uses cartesion by default
            from torch_geometric.transforms import Polar, Cartesian, Compose, KNNGraph
            transforms = Cartesian(cat=False)
        elif self.model_name == 'splinecnn':
                # this transformer is used for the dataloader and the model if thas the case
                from bsa.models.graph.graph_transforms import PolarCoordinatesTransformer
                from torch_geometric.transforms import Polar, Cartesian, Compose, KNNGraph
                if C.training['spline_args']['transform'].lower() == 'polar':
                    transforms = PolarCoordinatesTransformer()
                elif C.training['spline_args']['transform'].lower() == 'cartesian':
                    #transforms = Compose([KNNGraph(k=6), Cartesian(cat=False)])
                    transforms = Compose([ Cartesian(cat=False)])
                else:
                    transforms = None
        elif self.model_name == 's2cnn':
            # S2CNN does not require any specific transforms, but you can add any if needed
            transforms = None
        else:
            raise ValueError(f"Unknown model name: {self.model_name}")

        return transforms
