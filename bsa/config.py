import configparser
from ast import literal_eval
from pathlib import Path
from threading import Lock

from bsa.singleton import SingletonMeta


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "config.ini"


def read_config(config_file=None):
    config_file = DEFAULT_CONFIG_PATH if config_file is None else Path(config_file)
    config = configparser.ConfigParser()
    if not config.read(config_file):
        raise FileNotFoundError(f"Configuration file not found: {config_file}")
    return config


class Config(metaclass=SingletonMeta):
    config = None
    descriptors = None
    training = None
    dataset_config = None
    preprocess_config = None
    torch_geometric = False

    _instances = {}

    _lock: Lock = Lock()

    def set_config(self, config):
        self.config = config
        descriptors = {}
        dataset_config = {}
        if 'layer_conf' in config['DESCRIPTORS']:
            descriptors['layer_conf'] = literal_eval(config['DESCRIPTORS']['layer_conf'])
        if "num_vertices" in config['DESCRIPTORS']:
            descriptors['num_vertices'] = int(config['DESCRIPTORS']['num_vertices'])
        if "processes" in config['DESCRIPTORS']:
            descriptors['processes'] = int(config['DESCRIPTORS']['processes'])
        if "signal_dim" in config['DESCRIPTORS']:
            descriptors['signal_dim'] = int(config['DESCRIPTORS']['signal_dim'])
        if "downsize_dim" in config['DESCRIPTORS']:
            descriptors['downsize_dim'] = int(config['DESCRIPTORS']['downsize_dim'])
        else:
            descriptors['downsize_dim'] = -1
        if "precomputed_gpc_radius" in config['DESCRIPTORS']:
            descriptors['precomputed_gpc_radius'] = float(config['DESCRIPTORS']['precomputed_gpc_radius'])
        if "template_radius" in config['DESCRIPTORS']:
            descriptors['template_radius'] = float(config['DESCRIPTORS']['template_radius'])
        if "n_radial" in config['DESCRIPTORS']:
            descriptors['n_radial'] = int(config['DESCRIPTORS']['n_radial'])
        if "n_angular" in config['DESCRIPTORS']:
            descriptors['n_angular'] = int(config['DESCRIPTORS']['n_angular'])
        if "compute_shot" in config['DESCRIPTORS']:
            descriptors['compute_shot'] = literal_eval(config['DESCRIPTORS']['compute_shot'])
        if "model" in config['DESCRIPTORS']:
            descriptors['model'] = config['DESCRIPTORS']['model']
        if "variant" in config['DESCRIPTORS']:
            descriptors['variant'] = config['DESCRIPTORS']['variant']
        if "reference_mesh_path" in config['DESCRIPTORS']:
            descriptors['reference_mesh_path'] = config['DESCRIPTORS']['reference_mesh_path']
        if "geodesic_diameters_path" in config['DESCRIPTORS']:
            descriptors['geodesic_diameters_path'] = config['DESCRIPTORS']['geodesic_diameters_path']
        if "backbone_name" in config['DESCRIPTORS']:
            descriptors['backbone_name'] = config['DESCRIPTORS']['backbone_name']

        if "num_classes" in config['DESCRIPTORS']:
            descriptors['num_classes'] = int(config['DESCRIPTORS']['num_classes'])

        if "add_noise" in config['DESCRIPTORS']:
            descriptors['add_noise'] = literal_eval(config['DESCRIPTORS']['add_noise'])

        if "manifold_bin" in config['REMESHING']:
            descriptors['manifold_bin'] = config['REMESHING']['manifold_bin']

        if 'in_shape' in config['DESCRIPTORS']:
            descriptors['in_shape'] = literal_eval(config['DESCRIPTORS']['in_shape'])

        if 'normalize' in config['DESCRIPTORS']:
            descriptors['normalize'] = literal_eval(config['DESCRIPTORS']['normalize'])
        else:
            descriptors['normalize'] = True

        if 'global_pool' in config['DESCRIPTORS']:
            descriptors['global_pool'] = config['DESCRIPTORS']['global_pool']
        else:
            descriptors['global_pool'] = None

        if 'embeddings_dim' in config['DESCRIPTORS']:
            descriptors['embeddings_dim'] = int(config['DESCRIPTORS']['embeddings_dim'])
        else:
            print('WARNING: No embeddings_dim found in config. Using default value of 64.')
            descriptors['embeddings_dim'] = 64

        if "dropout" in config['DESCRIPTORS']:
            descriptors['dropout'] = float(config['DESCRIPTORS']['dropout'])
        else:
            descriptors['dropout'] = 0.5
        if "use_dense_bn" in config['DESCRIPTORS']:
            descriptors['use_dense_bn'] = literal_eval(config['DESCRIPTORS']['use_dense_bn'])
        else:
            descriptors['use_dense_bn'] = False


        if 'LIBRARIES' in config and 'torch_geometric' in config['LIBRARIES']:
            self.torch_geometric = literal_eval(config['LIBRARIES']['torch_geometric'])
        else:
            self.torch_geometric = False

        if "registration_path" in config['DATASET']:
            dataset_config['registration_path'] = config['DATASET']['registration_path']
        if 'dataset_path' in config['DATASET']:
            dataset_config['dataset_path'] = config['DATASET']['dataset_path']
        if 'label_name' in config['DATASET']:
            dataset_config['label_name'] = config['DATASET']['label_name']
        if 'label_path' in config['DATASET']:
            dataset_config['label_path'] = config['DATASET']['label_path']
        if 'hippocampus_side' in config['DATASET']:
            dataset_config['hippocampus_side'] = config['DATASET']['hippocampus_side']
        else:
            dataset_config['hippocampus_side'] = 'both'
        if 'filter_code' in config['DATASET']:
            dataset_config['filter_code'] = literal_eval(config['DATASET']['filter_code'])
        else:
            dataset_config['filter_code'] = None
        if "dataset_name" in config['DATASET']:
            dataset_config['dataset_name'] = config['DATASET']['dataset_name']

        if "dataset_type_0_size" in config['DATASET']:
            dataset_config['dataset_type_0_size'] = int(config['DATASET']['dataset_type_0_size'])
        if "dataset_type_1_size" in config['DATASET']:
            dataset_config['dataset_type_1_size'] = int(config['DATASET']['dataset_type_1_size'])
        if "dataset_type_2_size" in config['DATASET']:
            dataset_config['dataset_type_2_size'] = int(config['DATASET']['dataset_type_2_size'])
        if "dataset_type_3_size" in config['DATASET']:
            dataset_config['dataset_type_3_size'] = int(config['DATASET']['dataset_type_3_size'])
        if "features" in config['DATASET']:
            dataset_config['features'] = config['DATASET']['features']
        else:
            dataset_config['features'] = "shot"
            
        if "map_label_to_binary" in config['DATASET']:
            dataset_config['map_label_to_binary'] = True
        else:
            dataset_config['map_label_to_binary'] = False

        # transforms configurations
        if "transforms" in config['DATASET']:
            dataset_config['transforms'] = literal_eval(config['DATASET']['transforms'])
            assert all([isinstance(t, str) for t in dataset_config['transforms']]), "All transforms should be strings."
        else:
            dataset_config['transforms'] = []
        if "standardize_x" in config['DATASET']:
            dataset_config['standardize_x'] = literal_eval(config['DATASET']['standardize_x'])
        else:
            dataset_config['standardize_x'] = False

        # use_partitionss
        if "use_partitions" in config['DATASET']:
            dataset_config['use_partitions'] = literal_eval(config['DATASET']['use_partitions'])
        else:
            dataset_config['use_partitions'] = False

        # partition_dirs
        if "partitions_dirs" in config['DATASET']:
            dataset_config['partitions_dirs'] = literal_eval(config['DATASET']['partitions_dirs'])
        else:
            dataset_config['partitions_dirs'] = []
        # partitions_split
        if "partitions_split" in config['DATASET']:
            dataset_config['partitions_split'] = literal_eval(config['DATASET']['partitions_split'])
        else:
            dataset_config['partitions_split'] = None
        # use folds
        if "use_folds" in config['DATASET']:
            dataset_config['use_folds'] = literal_eval(config['DATASET']['use_folds'])
        else:
            dataset_config['use_folds'] = False
        if "fold_number" in config['DATASET']:
            dataset_config['fold_number'] = int(config['DATASET']['fold_number'])
        else:
            dataset_config['fold_number'] = 1

        if "only_timepoint" in config['DATASET']:
            dataset_config['only_timepoint'] = literal_eval(config['DATASET']['only_timepoint'])
        else:
            dataset_config['only_timepoint'] = False



        # training
        training = {}
        assert "TRAINING" in config, "Training section is missing in the config file"
        if "epochs_total" in config['TRAINING']:
            training['epochs_total'] = int(config['TRAINING']['epochs_total'])
        else:
            training['epochs_total'] = 100
        if "init_lr" in config['TRAINING']:
            training['init_lr'] = float(config['TRAINING']['init_lr'])
        else:
            training['init_lr'] = 0.00165
        if "weight_decay" in config['DESCRIPTORS']:
            training['weight_decay'] = float(config['DESCRIPTORS']['weight_decay'])
        else:
            training['weight_decay'] = 0.005
        if "early_stop" in config['TRAINING']:
            training['early_stop'] = int(config['TRAINING']['early_stop'])
        else:
            training['early_stop'] = -1

        if "steps_budget" in config['TRAINING']:
            training['steps_budget'] = int(config['TRAINING']['steps_budget'])
        else:
            training['steps_budget'] = -1

        if "in_images" in config['TRAINING']:
            training['in_images'] = literal_eval(config['TRAINING']['in_images'])
        else:
            training['in_images'] = False
        if "skip_training" in config['TRAINING']:
            training['skip_training'] = literal_eval(config['TRAINING']['skip_training'])
        if "learner" in config['TRAINING']:
            training['learner'] = config['TRAINING']['learner']

        if 'batch_size' in config['TRAINING']:
            training['batch_size'] = int(config['TRAINING']['batch_size'])
        else:
            training['batch_size'] = 32

        if "grad_accum_steps" in config['TRAINING']:
            training['grad_accum_steps'] = int(config['TRAINING']['grad_accum_steps'])
        else:
            training['grad_accum_steps'] = 1

        if 'weight_decay' in config['TRAINING']:
            training['weight_decay'] = float(config['TRAINING']['weight_decay'])
        else:
            training['weight_decay'] = 0.0001
        if 'seeds' in config['TRAINING']:
            training['seeds'] = literal_eval(config['TRAINING']['seeds'])
        else:
            training['seeds'] = [10, 20, 30, 40, 50]  # default seeds
        if 'embeddings_plot_freq' in config['TRAINING']:
            training['embeddings_plot_freq'] = int(config['TRAINING']['embeddings_plot_freq'])
        else:
            training['embeddings_plot_freq'] = 5
        if "data_dir" in config['TRAINING']:
            training['data_dir'] = config['TRAINING']['data_dir']
        if "logging_dir" in config['TRAINING']:
            training['logging_dir'] = config['TRAINING']['logging_dir']

        if "distance" in config['TRAINING']:
            training['distance'] = config['TRAINING']['distance']
        else:
            training['distance'] = 'euclidean'
            
        if "is_train_in_epochs" in config['TRAINING']:
            training['is_train_in_epochs'] = literal_eval(config['TRAINING']['is_train_in_epochs'])
        else:
            training['is_train_in_epochs'] = True

        if "loss" in config['TRAINING']:
            training['loss'] = config['TRAINING']['loss']
        else:
            training['loss'] = 'tripplet'
        if "loss_args" in config['TRAINING']:
            training['loss_args'] = literal_eval(config['TRAINING']['loss_args'])
        else:
            training['loss_args'] = {}

        if "miner" in config['TRAINING']:
            training['miner'] = config['TRAINING']['miner']
        else:
            training['miner'] = 'triplet'
        if "miner_args" in config['TRAINING']:
            training['miner_args'] = literal_eval(config['TRAINING']['miner_args'])
        else:
            training['miner_args'] = {}

        if "embeddings_layer_name" in config['TRAINING']:
            training['embeddings_layer_name'] = config['TRAINING']['embeddings_layer_name']

        if "hyperparameter_tuning" in config['TRAINING']:
            training['hyperparameter_tuning'] = literal_eval(config['TRAINING']['hyperparameter_tuning'])
        else:
            training['hyperparameter_tuning'] = False

        if "printing_dataset_stats" in config['TRAINING']:
            training['printing_dataset_stats'] = literal_eval(config['TRAINING']['printing_dataset_stats'])
        else:
            training['printing_dataset_stats'] = False

        if "spiral_args" in config['TRAINING']:
            training['spiral_args'] = literal_eval(config['TRAINING']['spiral_args'])
        else:
            training['spiral_args'] = {
                'dilation': 1,
                'spiral_length': 20,
            }
            
            
        
        if "monet_args" in config['TRAINING']:
            training['monet_args'] = literal_eval(config['TRAINING']['monet_args'])
        else:
            training['monet_args'] = {
                "pseudo_dim": 3,
            }
        if "spline_args" in config['TRAINING']:
            training['spline_args'] = literal_eval(config['TRAINING']['spline_args'])
        else:
            training['spline_args'] = {
                "pseudo_dim": 3,
                "degree": 2,
                "open_spline": False,
                "transform": "cartesian"  # can be "polar" or "cartesian"
            }
        if "pointnet_args" in config['TRAINING']:
            training['pointnet_args'] = literal_eval(config['TRAINING']['pointnet_args'])
        else:
            training['pointnet_args'] = {
                "feature_transform": False,
                "points_dim": 3
            }
        # parsing the PREPROCESSING     section
        preprocessing_config = {}
        # spherical_coordinate_method
        if 'spherical_coordinate_method' in config['PREPROCESSING']:
            preprocessing_config['spherical_coordinate_method'] = config['PREPROCESSING']['spherical_coordinate_method']
        else:
            preprocessing_config['spherical_coordinate_method'] = None

        if "bandwidth" in config['PREPROCESSING']:
            preprocessing_config['bandwidth'] = float(config['PREPROCESSING']['bandwidth'])
        else:
            preprocessing_config['bandwidth'] = 64

        if 'feature_function' in config['PREPROCESSING']:
            preprocessing_config['feature_function'] = config['PREPROCESSING']['feature_function']
        else:
            preprocessing_config['feature_function'] = None

        # flag to compute adj_t
        if 'compute_adj_t' in config['PREPROCESSING']:
            preprocessing_config['compute_adj_t'] = literal_eval(config['PREPROCESSING']['compute_adj_t'])
        else:
            preprocessing_config['compute_adj_t'] = False

        if 'compute_polar_coords' in config['PREPROCESSING']:
            preprocessing_config['compute_polar_coords'] = literal_eval(config['PREPROCESSING']['compute_polar_coords'])
        else:
            preprocessing_config['compute_polar_coords'] = False


        if 'n_processes' in config['PREPROCESSING']:
            preprocessing_config['n_processes'] = int(config['PREPROCESSING']['n_processes'])
        else:
            preprocessing_config['n_processes'] = 1

        if 'method' in config['PREPROCESSING']:
            preprocessing_config['method'] = config['PREPROCESSING']['method']
        else:
            print('WARNING: No method found in PREPROCESSING config. Using default value of empty string.')
            preprocessing_config['method'] = ''

        if 'manifold_bin' in config["REMESHING"]:
            preprocessing_config['manifold_bin'] = config['REMESHING']['manifold_bin']

        # put variables
        self.dataset_config = dataset_config
        self.descriptors = descriptors
        self.preprocess_config = preprocessing_config
        self.training = training

    def is_config(self):
        return self.config is not None


    def save_to_file(self, filename):
        # saves the current config reverting the structure to the original one
        assert self.config is not None, "Config is not set."
        save_config_to_ini(self, filename)

    def __str__(self):
        desc_text = "Config \n Descriptors: \n"
        for k, v in self.descriptors.items():
            desc_text += f"{k}: {v}\n"
        for k, v in self.dataset_config.items():
            desc_text += f"Dataset {k}: {v}\n"
        for k, v in self.preprocess_config.items():
            desc_text += f"Preprocessing {k}: {v}\n"
        for k, v in self.training.items():
            desc_text += f"Training {k}: {v}\n"
        desc_text += f"Torch Geometric: {self.torch_geometric}\n"
        return desc_text


def save_config_to_ini(config_instance, filename):
    """
    Save the configuration from a Config instance to an .ini file.

    Args:
        config_instance (Config): The Config instance containing the configuration.
        filename (str): The path to the output .ini file.
    """
    config = configparser.ConfigParser()

    # Descriptors section
    config['DESCRIPTORS'] = {}
    for key, value in config_instance.descriptors.items():
        config['DESCRIPTORS'][key] = str(value)

    # DATASET section
    config['DATASET'] = {}
    for key, value in config_instance.dataset_config.items():
        config['DATASET'][key] = str(value)

    # PREPROCESSING section
    config['PREPROCESSING'] = {}
    for key, value in config_instance.preprocess_config.items():
        config['PREPROCESSING'][key] = str(value)

    # TRAINING section
    config['TRAINING'] = {}
    for key, value in config_instance.training.items():
        config['TRAINING'][key] = str(value)

    # LIBRARIES section
    config['LIBRARIES'] = {}
    config['LIBRARIES']['torch_geometric'] = str(config_instance.torch_geometric)

    # REMESHING section
    config['REMESHING'] = {}
    config['REMESHING']['manifold_bin'] = config_instance.descriptors.get('manifold_bin', '')

    # Write to file
    with open(filename, 'w') as configfile:
        config.write(configfile)
