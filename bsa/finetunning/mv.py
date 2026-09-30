import os
def create_config_file(margin, learning_rate, config_filename_template, layers_backbone=3,
                       downsize_dim=64, batch_size=32, model_type="geodesic", dropout=0.5,
                       weight_decay=0.001, num_centers= 1, la=0.5, gamma=0.5, use_miner=True,
                       **kwargs):
    # Create a new config file based on the template
    assert layers_backbone == 1, "Only layers_backbone=1 is supported for now"
    import configparser
    config = configparser.ConfigParser()
    config.read(config_filename_template)
    stage = kwargs.get('stage', None)
    m = str(margin)
    if stage is None:
        signature = f"{m}_{learning_rate}_{layers_backbone}_{downsize_dim}_{batch_size}_{dropout}"
    else:
        signature = f"{stage}_{m}_{learning_rate}_{layers_backbone}_{downsize_dim}_{batch_size}_{dropout}"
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
    config['TRAINING']['loss_args'] =f"{{'margin': {m}, 'centers_per_class': {num_centers}, 'la': {la}, 'gamma': {gamma}}}"
    config['TRAINING']['miner'] = 'triplet'
    config['TRAINING']['miner_args'] = f"{{'margin': {m}, 'type_margin': 'semihard', 'use_miner': {use_miner} }}"
    config['TRAINING']['init_lr'] = str(learning_rate)
    config['TRAINING']['epochs_total'] = '30'
    config['TRAINING']['early_stop'] = '-1'
    config['TRAINING']['steps_budget'] = f'{steps_budget}'
    config['TRAINING']['seeds'] = '[10]'
    config['TRAINING']['batch_size'] = str(batch_size)
    config['TRAINING']['logging_dir'] = f'/path/to/logs/hpo/{model_type}/{signature}'
    config['DATASET']['standardize_x'] = 'True' # TODO: I want global should help for global features important since we compare them directly not like classification for example. We are contrasting samples!.
    config['DATASET']['features'] = 'coords' # coords, shot or none which are just ones.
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
    # set global pool
    global_pool = kwargs.get('global_pool', None)  # TODO name is not consistent with model naming
    if global_pool is not None:
        config['DESCRIPTORS']['global_pool'] = f'{global_pool}'
    # create the directory if it does not exist
    os.makedirs(config['TRAINING']['logging_dir'], exist_ok=True) # TODO: check if needed
    config['DESCRIPTORS']['downsize_dim'] = str(downsize_dim)
    config['DESCRIPTORS']['dropout'] = str(dropout)
    use_dense_bn = kwargs.get('use_dense_bn', None)
    if use_dense_bn is not None:
        config['DESCRIPTORS']['use_dense_bn'] = f'{use_dense_bn}'
    config['DESCRIPTORS']['layer_conf'] = f'[ "resnet18", (256, 64)]'
    # TODO: enable this again later no HPO for layers_backbone
    # if layers_backbone == 5:
    #     config['DESCRIPTORS']['layer_conf'] = f'[ "resnet18", (256, 64)]'
    # elif layers_backbone == 4:
    #     config['DESCRIPTORS']['layer_conf'] = f'[ ({downsize_dim}, 8), (8,8), (16, 8), (32, 8), 64]'
    #     # config['DESCRIPTORS']['layer_conf'] = f'[ ({downsize_dim}, 8), (8,1), (64, 8), (32, 8), 64]'
    # elif layers_backbone == 3:
    #     config['DESCRIPTORS']['layer_conf'] = f'[ ({downsize_dim}, 8), (8,8), (16, 8), 64]'
    #     # config['DESCRIPTORS']['layer_conf'] = f'[ ({downsize_dim}, 8), (64, 8), (32, 8), 64]'
    # elif layers_backbone == 2:
    #     config['DESCRIPTORS']['layer_conf'] = f'[ ({downsize_dim}, 8), (8,8), 64]'
    #     # config['DESCRIPTORS']['layer_conf'] = f'[ ({downsize_dim}, 8), (64, 8), 64]'
    # elif layers_backbone == 1:
    #     config['DESCRIPTORS']['layer_conf'] = f'[ ({downsize_dim}, 8), 64]'
    #     # config['DESCRIPTORS']['layer_conf'] = f'[ ({downsize_dim}, 8), 64]'
    # else:
    #     raise ValueError(f"layers_backbone must be 1, 2 or 3, got {layers_backbone}")
    config_name = f"hypertunning_configs/{model_type}/config_trial_{signature}.ini"
    os.makedirs(os.path.dirname(config_name), exist_ok=True)
    with open(config_name, 'w') as configfile:
        config.write(configfile)
    return config_name
