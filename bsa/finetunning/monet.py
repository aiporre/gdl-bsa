import os
import time
import random


def create_config_file(margin, learning_rate, config_filename_template, layers_backbone=3,
                       downsize_dim=64, batch_size=32, model_type="monet", dropout=0.5,
                       weight_decay=0.001, num_centers= 1, la=0.1, gamma=25, use_miner=False,
                       features='shot',
                       **kwargs):
    # Create a new config file based on the template
    import configparser
    config = configparser.ConfigParser()
    config.read(config_filename_template)
    stage = kwargs.get('stage', None)
    # this for monet and spline and gcn
    attr_transform = kwargs.get('attr_transform', 'cartesian')  # for monet can be mlp or none
    kernel_size = kwargs.get('kernel_size', 5)

    m = str(margin)
    if stage is None:
        signature = f"{m}_{learning_rate}_{layers_backbone}_{downsize_dim}_{batch_size}_{dropout}_{weight_decay}_{num_centers}_{la}_{gamma}_{use_miner}_{features}"
    else:
        signature = f"{stage}_{m}_{learning_rate}_{layers_backbone}_{downsize_dim}_{batch_size}_{dropout}_{weight_decay}_{num_centers}_{la}_{gamma}_{use_miner}_{features}"
    # make kwargs has string
    kwargs_string = '_'.join([f"{key}_{value}" for key, value in kwargs.items()])
    kwargs_hash = abs(hash(kwargs_string)) % (10 ** 8)
    signature += f"_{kwargs_hash}"
    # configutation from fast HPO stages approach
    is_set_fraction = kwargs.get('is_set_fraction', False)  # if True, data_frac is set directly
    steps_budget = kwargs.get('steps_budget', 2000)
    data_frac = kwargs.get('data_frac', 1.0)
    full_dataset_size = kwargs.get('full_dataset_size', 10000)  # used to compute data_frac if needed
    config['TRAINING']['distance'] = 'cosine'
    config['TRAINING']['loss'] = 'soft_triplet'
    config['TRAINING']['loss_args'] =f"{{'margin': {m}, 'centers_per_class': {num_centers}, 'la': {la}, 'gamma': {gamma} }}"
    config['TRAINING']['miner'] = 'triplet'
    config['TRAINING']['miner_args'] = f"{{'margin': {m}, 'type_margin': 'semihard', 'use_miner': {use_miner} }}"
    config['TRAINING']['init_lr'] = str(learning_rate)
    config['TRAINING']['epochs_total'] = '30'
    config['TRAINING']['early_stop'] = '-1'
    config['TRAINING']['steps_budget'] = f'{steps_budget}'
    config['TRAINING']['seeds'] = '[10]'
    config['TRAINING']['batch_size'] = str(batch_size)
    config['TRAINING']['logging_dir'] = f'/path/to/logs/hpo/{model_type}/{signature}'
    config['DATASET']['standardize_x'] = "True" # TODO: I want global should help for global features important since we compare them directly not like classification for example. We are contrasting samples!.
    config['DATASET']['features'] = f'{features}' # coords, shot or none which are just ones.
    config['TRAINING']['weight_decay'] = str(weight_decay)
    # decide features in accoridn t featr
    if features == 'coords':
        config["DESCRIPTORS"]['signal_dim'] = '3'
    elif features == 'shot':
        config["DESCRIPTORS"]['signal_dim'] = '544'
    elif features == 'ones':
        config["DESCRIPTORS"]['signal_dim'] = '1'
    else:
        raise ValueError(f"features must be for monet cnn 'coords', 'shot' or 'ones', got {features}")
    # set data fraction
    if is_set_fraction:
        config['DATASET']['use_partitions'] = 'False'
        config['DATASET']['use_folds'] = 'False'
        config['DATASET']['data_frac'] = str(data_frac)  # not read but useful for just keeping track
        # datafrac defines the sizes in the types

        tr_size = int(full_dataset_size * data_frac * 0.8)
        val_size = int(full_dataset_size * data_frac * 0.1)
        ts_size =  int(full_dataset_size*data_frac)- tr_size- val_size
        config['DATASET']['dataset_type_0_size'] = str(tr_size)
        config['DATASET']['dataset_type_1_size'] = str(val_size)
        config['DATASET']['dataset_type_2_size'] = str(ts_size)
        config['DATASET']['dataset_type_3_size'] = str(tr_size)
    # create the directory if it does not exist
    os.makedirs(config['TRAINING']['logging_dir'], exist_ok=True) # TODO: check if needed

    # set the model specific parameters
    if attr_transform == 'cartesian':
        pseudo_dim = 3
    elif attr_transform == 'polar':
        pseudo_dim = 2
    else:
        raise ValueError(f"attr_transform must be 'polar' or 'cartesian', got {attr_transform}")
    config['TRAINING']['monet_args']  = f"{{'transform': '{attr_transform}', 'pseudo_dim': {pseudo_dim} }}"
    # set global pool
    global_pool = kwargs.get('global_pool', None)  # TODO name is not consistent with model naming
    if global_pool is not None:
        config['DESCRIPTORS']['global_pool'] = f'{global_pool}'
    config['DESCRIPTORS']['downsize_dim'] = str(downsize_dim)
    config['DESCRIPTORS']['dropout'] = str(dropout)
    use_dense_bn = kwargs.get('use_dense_bn', None)
    if use_dense_bn is not None:
        config['DESCRIPTORS']['use_dense_bn'] = f'{use_dense_bn}'

    if layers_backbone == 5:
        # config['DESCRIPTORS']['layer_conf'] = f'[[({downsize_dim}, 5, 0.5), (64, 5, 0.5), (128, 5, 0.5)],(256, 64)]'
        config['DESCRIPTORS'][
            'layer_conf'] = f'[[({downsize_dim}, {kernel_size}), (64, {kernel_size}), (128, {kernel_size}), (512, {kernel_size}), (1024, {kernel_size})],(256, 64)]'
    elif layers_backbone == 4:
        # same as in the paper splineCNN for FAUST, I don't need to use the same as in the paper for MONET
        # kernel size 5, 25% pooling pooling and 1->32->64->64->64>.... 4 times
        config['DESCRIPTORS'][
            'layer_conf'] = f'[[({downsize_dim}, {kernel_size}, 0.25), (64, {kernel_size}, 0.25), (128, {kernel_size}, 0.25), (256, {kernel_size}, 0.25), (512, {kernel_size}, 0.25), (1024, {kernel_size}, 0.25)],(256, 64)]'
    elif layers_backbone == 3:
        config['DESCRIPTORS']['layer_conf'] = f'[[({downsize_dim}, {kernel_size}), (64, {kernel_size}), (128, {kernel_size})],(256, 64)]'
        # config['DESCRIPTORS']['layer_conf'] = f'[ ({downsize_dim}, 8), (64, 8), (32, 8), 64]'
    elif layers_backbone == 2:
        config['DESCRIPTORS']['layer_conf'] = f'[[({downsize_dim}, {kernel_size}), (64, {kernel_size})],(256, 64)]'
        # config['DESCRIPTORS']['layer_conf'] = f'[ ({downsize_dim}, 8), (64, 8), 64]'
    elif layers_backbone == 1:
        config['DESCRIPTORS']['layer_conf'] = f'[[({downsize_dim}, {kernel_size})],(256, 64)]'
        # config['DESCRIPTORS']['layer_conf'] = f'[ ({downsize_dim}, 8), 64]'
    else:
        raise ValueError(f"layers_backbone must be 1, 2 or 3, got {layers_backbone}")
    config_name = f"hypertunning_configs/{model_type}/config_trial_{signature}.ini"
    os.makedirs(os.path.dirname(config_name), exist_ok=True)
    with open(config_name, 'w') as configfile:
        config.write(configfile)
    # sleep 10 seconds to avoid overwriting issues in case of parallel runs in the server the file system is a bit slow
    delay = random.uniform(0, 5)
    time.sleep(delay)

    return config_name
