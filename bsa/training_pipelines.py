# from geoconv_examples.mpi_faust.tensorflow.faust_data_set import load_preprocessed_faust
# from geoconv_examples.mpi_faust.tensorflow.model import Imcnn
# from geoconv_examples.mpi_faust.data.preprocess_faust import preprocess_faust
from bsa.datasets.cylinder_data_set import CylinderDataset
from bsa.embeddings import embedding_evaluation
from bsa.factory import Factory
from bsa.datasets.faust_data_set import FaustDataset
from bsa.datasets.faust_data_set import FaustImagesDataset
from bsa.metriclearning.metric_learner import MetricLearner
from bsa.models.geodesic.geocnn import GeodesicCNN, MetricLearningCNN
from bsa.preprocessing.preprocess_embeddings import preprocess_embeddings
from bsa.preprocessing.preprocess_cylinders import preprocess_cylinders
from bsa.geoconv.metrics import princeton_benchmark
from collections import deque

from pathlib import Path
from torch import nn

import torch
import numpy as np
import sys
import json
import os
from bsa.config import Config, read_config

config = read_config()
C = Config()
C.set_config(config)


def train_shape_correspondance(reference_mesh_path,
                               signal_dim,
                               preprocessed_data,
                               n_radial=5,
                               n_angular=8,
                               registration_path="",
                               compute_shot=True,
                               geodesic_diameters_path="",
                               precomputed_gpc_radius=0.037,
                               template_radius=0.027744965069279016,
                               logging_dir="./imcnn_training_logs",
                               processes=1,
                               init_lr=0.00165,
                               weight_decay=0.005,
                               layer_conf=None,
                               model="dirac",
                               add_noise=False,
                               reference_mesh_diameter=2.2093810817030244,
                               early_stop=20,
                               num_vertices=6890,
                               dataset_name='cylinders'):
    """Trains one singular IMCNN

    Parameters
    ----------
    reference_mesh_path: str
        The path to the reference mesh file.
    signal_dim: int
        The dimensionality of the mesh signal
    preprocessed_data: str
        The path to the pre-processed data. If you have not pre-processed your data so far and saved it under the given
        path, this script will execute pre-processing for you. For this to work, you need to pass the arguments which
        are annotated with '[REQUIRED FOR PRE-PROCESSING]'. If pre-processing is not required, you can ignore those
        arguments.
    reference_mesh_diameter: float
        [REQUIRED FOR BENCHMARKING] The geodesic diameter of the reference mesh. Defaults to the diameter of the first
        registration mesh (tr_reg_000.ply) in the training set of the FAUST data set. If other reference mesh is
        selected, adjust this parameter accordingly!
    n_radial: int
        [REQUIRED FOR PRE-PROCESSING] The amount of radial coordinates for the template.
    n_angular: int
        [REQUIRED FOR PRE-PROCESSING] The amount of angular coordinates for the template.
    registration_path: str
        [REQUIRED FOR PRE-PROCESSING] The path of the training-registration files in the FAUST data set.
    compute_shot: bool
        [REQUIRED FOR PRE-PROCESSING] Whether to compute SHOT-descriptors during preprocessing as the mesh signal
    geodesic_diameters_path: str
        [REQUIRED FOR PRE-PROCESSING] The path to pre-computed geodesic diameters for the FAUST-registration meshes.
    precomputed_gpc_radius: float
        [REQUIRED FOR PRE-PROCESSING] The GPC-system radius to use for GPC-system computation. If not provided, the
        script will calculate it.
    template_radius: float
        [OPTIONAL] The template radius of the ISC-layer (the one used during preprocessing, defaults to radius for FAUST
        data set).
    logging_dir: str
        [OPTIONAL] The path to the folder where logs will be stored
    processes: int
        [OPTIONAL] The amount of concurrent processes. Affects preprocessing and Princeton benchmark.
    init_lr: float
        [OPTIONAL] Initial learning rate.
    weight_decay: float
        [OPTIONAL] Weight decay.
    layer_conf: list
        [OPTIONAL] List of tuples: The first entry references the output dimensions of the i-th ISC-layer, The second
        entry references of skips between each rotation while computing the convolution (rotation delta).
    model: str
        [OPTIONAL] Which model variant (['dirac', 'geodesic', 'zero']) shall be tuned.
    add_noise: bool
        [OPTIONAL] Adds Gaussian noise to the mesh data.
    """
    # Load data
    preprocess_zip = f"{preprocessed_data}.zip"
    if not Path(preprocess_zip).is_file():
        template_radius = preprocess_cylinders(
            n_radial=n_radial,
            n_angular=n_angular,
            target_dir=preprocess_zip[:-4],
            registration_path=registration_path,
            shot=compute_shot,
            geodesic_diameters_path=geodesic_diameters_path,
            precomputed_gpc_radius=precomputed_gpc_radius,
            processes=processes,
            add_noise=add_noise
        )
    else:
        print(f"Found preprocess-results: '{preprocess_zip}'. Skipping preprocessing.")

        # Check for GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if dataset_name == 'cylinders':
        DSet = CylinderDataset
    elif dataset_name == 'faust':
        DSet = FaustDataset
    else:
        raise ValueError(f"Unknown dataset name: {dataset_name}")

    seeds = [10, 20, 30, 40, 50]
    for exp_number in range(len(seeds)):
        # Set seeds
        torch.manual_seed(seeds[exp_number])
        np.random.seed(seeds[exp_number])
        sys.stdout.write(f"\n### Experiment no. {exp_number}")

        # Define model
        imcnn = GeodesicCNN(
            signal_dim=signal_dim,
            kernel_size=(n_radial, n_angular),
            template_radius=template_radius,
            adapt_data=DSet(preprocess_zip, set_type=0, only_signal=True, num_vertices=num_vertices,
                            device=device),
            layer_conf=layer_conf,
            variant=model,
            num_vertices=num_vertices
        )
        imcnn.to(device)
        # imcnn = torch.compile(imcnn)

        # Define loss, optimizer and scheduler
        loss_fn = nn.CrossEntropyLoss()
        opt = torch.optim.AdamW(
            params=imcnn.parameters(), lr=init_lr, weight_decay=weight_decay, eps=1e-07
        )
        opt.param_groups[0]["initial_lr"] = init_lr

        # Fit model
        training_history = {}
        best_loss = np.inf
        stale_counter = 0
        for epoch in range(200):
            sys.stdout.write("\n")  # pretty printing

            # Training
            train_data = DSet(preprocess_zip, set_type=0, device=device, num_vertices=num_vertices)
            train_dict = imcnn.train_loop(
                train_data,
                loss_fn,
                opt,
                decay_rate=0.99,
                decay_steps=500,
                verbose=True,
                epoch=epoch,
                prev_steps=epoch * 70,
                device=device
            )

            # Validation
            val_data = DSet(preprocess_zip, set_type=1, device=device, num_vertices=num_vertices)
            val_dict = imcnn.validation_loop(val_data, loss_fn, verbose=True)
            val_loss = val_dict["val_epoch_loss"].item()

            # Remember epoch statistics
            training_history[f"epoch_{epoch}"] = {
                "epoch": epoch,
                "loss": train_dict["epoch_loss"].item(),
                "Accuracy": train_dict["epoch_accuracy"].item(),
                "Validation Loss": val_loss,
                "Validation Accuracy": val_dict["val_epoch_accuracy"].item()
            }

            # Log best model
            if val_loss < best_loss:
                best_loss = val_loss
                imcnn_path = f"{logging_dir}/imcnn_exp_{exp_number}_epoch_{epoch}"
                torch.save(imcnn.state_dict(), imcnn_path)
                stale_counter = 0
            else:
                stale_counter += 1

            # Early stopping
            if stale_counter >= early_stop:
                sys.stdout.write("\nEarly stopping.")
                break

        print("\n")  # pretty printing

        # Log training statistics
        with open(f"{logging_dir}/training_history_{exp_number}.json", "w") as file:
            json.dump(training_history, file, indent=4)
        test_dataset = DSet(preprocess_zip, set_type=2, device=device, num_vertices=num_vertices)
        with torch.no_grad():
            princeton_benchmark(
                imcnn=imcnn,
                test_dataset=test_dataset,
                ref_mesh_path=reference_mesh_path,
                file_name=f"{logging_dir}/model_benchmark_{exp_number}",
                processes=processes,
                geodesic_diameter=reference_mesh_diameter,
                pytorch_model=True
            )
            test_dataset.reset()
            # embedding evaluation
            embedding_evaluation(
                imcnn=imcnn,
                test_dataset=test_dataset,
                file_name=f"{logging_dir}/model_embedding_{exp_number}",
                processes=processes,
                pytorch_model=True
            )


def train_image_descriptor(
        data_dir,
        logging_dir="./imcnn_training_logs",
        early_stop=20,
        epochs_total=200,
        num_vertices=6890,
        skip_training=False,
        dataset_name='faust',
        layer_conf=[1024, 512],
        downsize_dim=16,
        batch_size=16,
        init_lr=0.00165,
        processes=1):
    """Trains one singular CNN for images

    Parameters
    ----------

    """

    # Check for GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if dataset_name == 'cylinders':
        raise ValueError('cylinder with images in not implemented')
        DSet = CylinderDataset
        print('loaded cylinder dataset')
    elif dataset_name == 'faust':
        DSet = FaustImagesDataset
        print('loaded faust dataset')
    else:
        raise ValueError(f"Unknown dataset name: {dataset_name}")

    seeds = [10, 20, 30, 40, 50]
    for exp_number in range(len(seeds)):
        # Set seeds
        torch.manual_seed(seeds[exp_number])
        np.random.seed(seeds[exp_number])
        sys.stdout.write(f"\n### Experiment no. {exp_number}\n")

        # Define model
        cnn = MetricLearningCNN(
            adapt_data=DSet(data_dir, set_type=0, device=device),
            layer_conf=layer_conf,
            downsize_dim=downsize_dim,
            backbone='vgg16',
        )
        cnn.to(device)
        print('model created')
        print(cnn)
        # cnn = torch.compile(cnn)
        metric_trainer = MetricLearner(
            model=cnn,
            dataset=DSet(data_dir, set_type=0, device=device),
            decay_rate=0.99,
            decay_steps=500,
            prev_steps=0,
            init_lr=init_lr,
            batch_size=batch_size
        )
        # Fit model
        training_history = {}
        best_loss = np.inf
        stale_counter = 0
        if skip_training:
            print('skip training. we run the evaluation only')
        else:
            start_epoch, training_history = metric_trainer.load_checkpoint()
            for epoch in range( start_epoch, epochs_total): #range(epochs_total):
                sys.stdout.write("\n")  # pretty printing

                metric_trainer.dataset.reset()
                # Training
                train_dict = metric_trainer.train_loop(epoch=epoch)
                print('training results of iteration: ', train_dict)

                # Validation
                val_data = DSet(data_dir, set_type=1, device=device)
                val_dict = metric_trainer.validation_loop(val_data)
                # val_dict = cnn.validation_loop(val_data, loss_fn, verbose=True)
                val_loss = val_dict["val_epoch_loss"]

                # Remember epoch statistics
                training_history[f"epoch_{epoch}"] = {
                    "epoch": epoch,
                    "loss": train_dict["epoch_loss"],
                    "Accuracy": train_dict["epoch_accuracy"],
                    "Validation Loss": val_loss,
                    "Validation Accuracy": val_dict["val_epoch_accuracy"]
                }

                # Log best model
                if val_loss < best_loss:
                    best_loss = val_loss
                    imcnn_path = f"{logging_dir}/imcnn_exp_{exp_number}_epoch_{epoch}.pt"
                    torch.save(cnn.state_dict(), imcnn_path)
                    stale_counter = 0
                else:
                    stale_counter += 1

                # Early stopping
                if stale_counter >= early_stop:
                    sys.stdout.write("\nEarly stopping.")
                    break
                # save checkpoint
                metric_trainer.save_checkpoint(epoch, training_history)

        print("\n")  # pretty printing
        if skip_training:
            # load model
            models_path = [f for f in os.listdir(f"{logging_dir}") if
                           f.endswith('.pt') and f.startswith(f"imcnn_exp_{exp_number}")]
            if len(models_path) > 0:
                # sort by epoch_{} and take the last one
                models_path.sort(key=lambda x: int(x.split('_')[-1].split('.')[0]))
                imcnn_path = os.path.join(logging_dir, models_path[-1])
                print('loading model: ', imcnn_path)
                cnn.load_state_dict(torch.load(imcnn_path))
            else:
                print(f"Could not find model:. Skipping evaluation.")

        # Log training statistics
        with open(f"{logging_dir}/training_history_{exp_number}.json", "w") as file:
            json.dump(training_history, file, indent=4)
        test_dataset = DSet(data_dir, set_type=2, device=device)
        with torch.no_grad():
            # princeton_benchmark(
            #     cnn=cnn,
            #     test_dataset=test_dataset,
            #     ref_mesh_path=reference_mesh_path,
            #     file_name=f"{logging_dir}/model_benchmark_{exp_number}",
            #     processes=processes,
            #     geodesic_diameter=reference_mesh_diameter,
            #     pytorch_model=True
            # )
            test_dataset.reset()
            # embedding evaluation
            embedding_evaluation(
                imcnn=cnn,
                test_dataset=test_dataset,
                file_name=f"{logging_dir}/model_embedding_{exp_number}",
                processes=processes,
                pytorch_model=True,
                in_images=True
            )


def plot_shape_descriptor(exp_number,
                          logging_dir,
                          images_dir,
                          dataset_name='faust',
                          num_vertices=6890,
                          preprocessed_data=None,
                          projection='pca',
                          model_name=None,
                          model_path=None,
                          in_images=False):
    import matplotlib.pyplot as plt
    import numpy as np
    np.random.seed(1)
    torch.manual_seed(1)

    preprocess_zip = f"{preprocessed_data}.zip"
    if not Path(preprocess_zip).is_file():
        raise ValueError(f"Preprocessed data not found: {preprocess_zip}, run the training pipeline first.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if dataset_name == 'cylinders':
        raise ValueError('cylinder with images in not implemented yet, i need to create the images in the dataset dir')
        DSet = CylinderDataset
        print('loaded cylinder dataset')
    elif dataset_name == 'faust':
        DSet = FaustDataset
        print('loaded faust dataset')
    else:
        raise ValueError(f"Unknown dataset name: {dataset_name}")
    test_dataset = DSet(preprocess_zip, set_type=2, device=device, num_vertices=num_vertices)
    mesh_files_names = [f.replace('reg', 'scan').replace('.obj', '.png') for f in test_dataset.get_mesh_files()]
    images_files = [os.path.join(images_dir, f) for f in mesh_files_names]

    print('found # of images: ', len(images_files))
    for i, image_path in enumerate(images_files):
        print(f"image {i}: {image_path}")
    # front of file name
    file_name = f"{logging_dir}/model_embedding_{exp_number}"

    if projection == 'pca':
        x1x2 = np.loadtxt(f"{file_name}_pca.csv", delimiter=",")
        x1 = x1x2[:, 0]
        x2 = x1x2[:, 1]
    elif projection == 'umap':
        x1x2 = np.loadtxt(f"{file_name}_umap.csv", delimiter=",")
        x1 = x1x2[:, 0]
        x2 = x1x2[:, 1]
    elif projection == 'embeddings':
        x = np.load(f"{file_name}_cov.npy")  # np.random.rand(15)
        # x1 is first dimension
        x1 = x[:, 0]
        # x2 is second dimension
        x2 = x[:, 1]
    else:
        raise ValueError(f"Unknown projection: {projection}")
    y = np.squeeze(np.load(f"{file_name}_labels.npy"))
    print('y = ', y)
    names = np.array([f"Label {y[i]}" for i in range(len(y))])
    c = y  # = np.random.randint(1, 5, size=15)

    norm = plt.Normalize(1, max(y))
    cmap = plt.cm.viridis

    fig, ax = plt.subplots()
    sc = plt.scatter(x1, x2, c=y, s=100, cmap=cmap, norm=norm, label='PCA')

    annot = ax.annotate("", xy=(0, 0), xytext=(20, 20), textcoords="offset points",
                        bbox=dict(boxstyle="round", fc="w"),
                        arrowprops=dict(arrowstyle="->"))
    annot.set_visible(False)

    # ---> images dir:
    # scan all files png
    # create dataset

    def update_annot(ind):

        pos = sc.get_offsets()[ind["ind"][0]]
        annot.xy = pos
        text = "{}, {}".format(" ".join(list(map(str, ind["ind"]))),
                               " ".join([names[n] for n in ind["ind"]]))
        annot.set_text(text)
        annot.get_bbox_patch().set_facecolor(cmap(norm(c[ind["ind"][0]])))
        annot.get_bbox_patch().set_alpha(0.4)

    def hover(event):
        vis = annot.get_visible()
        if event.inaxes == ax:
            cont, ind = sc.contains(event)
            if cont:
                update_annot(ind)
                annot.set_visible(True)
                fig.canvas.draw_idle()
            else:
                if vis:
                    annot.set_visible(False)
                    fig.canvas.draw_idle()

    def click(event):
        print('click')
        vis = annot.get_visible()
        # if the event is in axes and contains the scatter plot plot the image of a cat.png
        if event.inaxes == ax:
            cont, ind = sc.contains(event)
            if cont:
                update_annot(ind)
                annot.set_visible(True)
                fig.canvas.draw_idle()
                # get the index of the image
                index = ind["ind"][0]
                # get the image name
                image_name = images_files[index]  # './cat.jpg'
                # read the image
                # image = plt.imread()
                image = plt.imread(image_name)
                # create a new figure
                fig2, ax2 = plt.subplots()
                # plot the image
                ax2.imshow(image)
                # show the image
                plt.show()

    fig.canvas.mpl_connect("motion_notify_event", hover)
    fig.canvas.mpl_connect("button_press_event", click)

    plt.show()


def train_descriptor(
        model_name=None,
        data_dir=None,
        logging_dir="./imcnn_training_logs",
        early_stop=20,
        epochs_total=200,
        num_vertices=6890,
        skip_training=False,
        dataset_name='faust',
        layer_conf=[1024, 512, 256, 128, 64],
        downsize_dim=16,
        batch_size=16,
        init_lr=0.00165,
        weight_decay=0.005,
        processes=1,
        signal_dim=None,
        reference_mesh_path=None,
        n_radial=5,
        n_angular=8,
        registration_path="",
        compute_shot=True,
        geodesic_diameters_path="",
        precomputed_gpc_radius=0.037,
        template_radius=0.027744965069279016,
        variant="dirac",
        backbone_name='vgg16',
        add_noise=False,
        reference_mesh_diameter=2.2093810817030244,
        in_images=False,
        num_classes=10,
        learner="MetricLearner",
        config_filename="",
        model_path=None,
        seeds=None,
        embeddings_plot_freq=5,  # TODO: check this erro!/
        distance='euclidean',
        normalize=True,
        # in_shape=None,
        # features='coords',
        *args,
        **kwargs):
    """Trains one singular descriptor (CNN for images or IMCNN for shapes)

    Parameters
    ----------
    data_dir: str
        The path to the data directory.
    logging_dir: str
        The path to the folder where logs will be stored.
    early_stop: int
        Number of epochs with no improvement after which training will be stopped.
    epochs_total: int
        Total number of epochs to train the model.
    num_vertices: int
        Number of vertices in the mesh.
    skip_training: bool
        Whether to skip training and only run evaluation.
    dataset_name: str
        Name of the dataset ('faust' or 'cylinders').
    layer_conf: list
        List of layer configurations.
    downsize_dim: int
        Dimension to downsize.
    batch_size: int
        Batch size for training.
    init_lr: float
        Initial learning rate.
    processes: int
        Number of concurrent processes.
    signal_dim: int, optional
        Dimensionality of the mesh signal (required for shape descriptor).
    reference_mesh_path: str, optional
        Path to the reference mesh file (required for shape descriptor).
    n_radial: int, optional
        Number of radial coordinates for the template (required for shape descriptor).
    n_angular: int, optional
        Number of angular coordinates for the template (required for shape descriptor).
    registration_path: str, optional
        Path of the training-registration files (required for shape descriptor).
    compute_shot: bool, optional
        Whether to compute SHOT-descriptors during preprocessing (required for shape descriptor).
    geodesic_diameters_path: str, optional
        Path to pre-computed geodesic diameters (required for shape descriptor).
    precomputed_gpc_radius: float, optional
        GPC-system radius for GPC-system computation (required for shape descriptor).
    template_radius: float, optional
        Template radius of the ISC-layer (required for shape descriptor).
    weight_decay: float, optional
        Weight decay.
    variant: str, optional
        Variant ('dirac', 'geodesic', 'zero') (required for shape descriptor).
    add_noise: bool, optional
        Whether to add Gaussian noise to the mesh data (required for shape descriptor).
    reference_mesh_diameter: float, optional
        Geodesic diameter of the reference mesh (required for shape descriptor).
    in_images: bool, optional
        Whether the data is in image format.
        :param model_name:
    """

    # check config filename if given
    if seeds is None:
        # seeds = [10, 20, 30, 40, 50]
        seeds = [10]
    if len(config_filename) > 0:
        os.path.exists(config_filename)
        print('loading config file: ', config_filename)
        config = read_config(config_filename)
        C.set_config(config)
        config = C.descriptors
        data_dir = C.training["data_dir"]
        logging_dir = C.training["logging_dir"]
        early_stop = C.training["early_stop"]
        epochs_total = C.training["epochs_total"]
        num_vertices = config["num_vertices"]
        skip_training = C.training["skip_training"]
        dataset_name = C.dataset_config["dataset_name"]
        processes = config["processes"]
        in_images = C.training["in_images"]
        seeds = C.training['seeds']
        kwargs['features'] = C.dataset_config['features']
        if hasattr(kwargs, 'fold_number'):
            C.dataset_config['fold_number'] = kwargs.get('fold_number')
            print('this will override value of config')

    else:
        assert model_name is not None, 'model name is required'
        assert data_dir is not None, 'data_dir is required'
        kwargs['features'] = kwargs.get('features', 'coords' if not in_images else 'none')

    # Check for GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print('the model is trainied in device: ', device)
    print('kwargs;', kwargs)
    if len(config_filename) > 0:
        factory = Factory(config_file=config_filename)
    else:
        factory = Factory(
            model_name=model_name,
            data_dir=data_dir,
            logging_dir=logging_dir,
            early_stop=early_stop,
            epochs_total=epochs_total,
            num_vertices=num_vertices,
            skip_training=skip_training,
            dataset_name=dataset_name,
            processes=processes,
            in_images=in_images,
            layer_conf=layer_conf,
            downsize_dim=downsize_dim,
            batch_size=batch_size,
            init_lr=init_lr,
            weight_decay=weight_decay,
            signal_dim=signal_dim,
            reference_mesh_path=reference_mesh_path,
            n_radial=n_radial,
            n_angular=n_angular,
            registration_path=registration_path,
            compute_shot=compute_shot,
            geodesic_diameters_path=geodesic_diameters_path,
            precomputed_gpc_radius=precomputed_gpc_radius,
            template_radius=template_radius,
            variant=variant,
            backbone_name=backbone_name,
            add_noise=add_noise,
            reference_mesh_diameter=reference_mesh_diameter,
            num_classes=num_classes,
            learner=learner,
            distance=distance,
            normalize=normalize,
                      # in_shape=in_shape,
                      * args
            ,
            steps_budget=-1,
            **kwargs
        )
    DSet = factory.create_dataset()
    transform = factory.create_transforms()
    kwargs['transform'] = transform # TODO: fix the order, not it is string somewher and a class somewhere else
    preprocess_zip = f'{data_dir}.zip'

    maybe_radius = factory.preprocess_data()
    print('RADIUS COMPUTED BY FACTORY: ', maybe_radius)
    if maybe_radius is not None:
        template_radius = maybe_radius
    if C.training["printing_dataset_stats"]:
        print('computing stats')
        # for training
        train_data = DSet(preprocess_zip, set_type=0, device=device, num_vertices=num_vertices, *args, **kwargs)
        train_data.reset()
        labels = [int(l) for _, l in train_data]
        counts_dict = {l: 0 for l in set(labels)}
        for l in labels:
            counts_dict[l] += 1
        # same fior validation
        val_data = DSet(preprocess_zip, set_type=1, device=device, num_vertices=num_vertices, *args, **kwargs)
        val_data.reset()
        labels = [int(l) for _, l in val_data]
        counts_dict_val = {l: 0 for l in set(labels)}
        for l in labels:
            counts_dict_val[l] += 1
        # same for testing
        test_data = DSet(preprocess_zip, set_type=2, device=device, num_vertices=num_vertices, *args, **kwargs)
        test_data.reset()
        labels = [int(l) for _, l in test_data]
        counts_dict_test = {l: 0 for l in set(labels)}
        for l in labels:
            counts_dict_test[l] += 1
        print('training data label distribution: ', counts_dict)
        print('validation data label distribution: ', counts_dict_val)
        print('testing data label distribution: ', counts_dict_test)
        # joint distribution
        joint_counts = {}
        for l in counts_dict.keys():
            joint_counts[l] = {
                'train': counts_dict.get(l, 0),
                'val': counts_dict_val.get(l, 0),
                'test': counts_dict_test.get(l, 0)
            }
        print('joint label distribution: ', joint_counts)
        # compute percentages
        joint_percentages = {}
        total_train = sum(counts_dict.values())
        total_val = sum(counts_dict_val.values())
        total_test = sum(counts_dict_test.values())
        for l in joint_counts.keys():
            joint_percentages[l] = {
                'train': joint_counts[l]['train'] / total_train * 100 if total_train > 0 else 0,
                'val': joint_counts[l]['val'] / total_val * 100 if total_val > 0 else 0,
                'test': joint_counts[l]['test'] / total_test * 100 if total_test > 0 else 0
            }
        print('joint label distribution percentages: ', joint_percentages)

    # seeds = [10, 20, 30, 40, 50]
    # TODO: make it configurable as input kargws
    # seeds = [10, 20]
    _datadir = data_dir
    final_metric = None
    best_accuracy = 0.
    print('........>>>>>>>', C)
    for exp_number in range(len(seeds)):
        # Set seeds
        torch.manual_seed(seeds[exp_number])
        np.random.seed(seeds[exp_number])
        sys.stdout.write(f"\n### Experiment no. {exp_number}\n")
        if dataset_name == 'embeddings':
            data_dir = os.path.join(_datadir, f"embeddings_{exp_number}")
        # Define model
        model, model_id = factory.make_model(DSet, device, model_path=model_path, *args, **kwargs)
        metric_trainer = factory.make_trainer(DSet, model, device, exp_number, *args, **kwargs)

        # Fit model
        training_history = {}
        best_loss = np.inf
        best_metric_for_early_stop= np.inf
        stale_counter = 0
        # Initialize deque with a max length of 5
        window = deque(maxlen=5)
        # I need the steps budget from config override the one in the arguments but if it's -1 we don't use it
        steps_budget = C.training["steps_budget"]
        if steps_budget == -1:
            steps_budget = kwargs.get('steps_budget', -1)


        if steps_budget>0:
            print("recompunting epochs total based on steps budget: ", steps_budget)
            n_batches = len(metric_trainer.dataset) // metric_trainer.batch_size
            epochs_total = steps_budget // n_batches + 1
            print('New epochs total: ', epochs_total)


        # Function to compute the moving average
        def moving_average(new_value):
            window.append(new_value)
            return sum(window) / len(window)

        if skip_training:
            print('skip training. we run the evaluation only')
        else:
            # load  checkpoint if exists
            start_epoch, training_history = metric_trainer.load_checkpoint()
            epoch = start_epoch
            TRAININ_IN_EPOCHS = C.training["is_train_in_epochs"]
            if TRAININ_IN_EPOCHS:
                if start_epoch > 0:
                    start_epoch = start_epoch + 1
                    print(f"Resuming training from epoch {start_epoch}")
                if start_epoch>= epochs_total:
                    print("Start epoch is greater than total epochs")
                    skip_training = True
                print(" Training will start from epoch: ", start_epoch," to total epochs: ", epochs_total, " i.e. ", epochs_total - start_epoch, " epochs")
                for epoch in range(start_epoch, epochs_total):  # range(epochs_total):
                    if skip_training:
                        break
                    sys.stdout.write("\n")  # pretty printing

                    metric_trainer.dataset.reset()
                    train_dict = metric_trainer.train_loop(epoch=epoch)
                    # additial training dataset overlaps but it doesn't have noise shuffle
                    small_train_data = DSet(data_dir if in_images else preprocess_zip, set_type=3, device=device,
                                            num_vertices=num_vertices, batch_channel=False, *args, **kwargs)
                    train_dict = metric_trainer.train_metrics(small_train_data, train_dict, epoch=epoch)
                    print('training results of iteration: ', train_dict)
                    # concat additional_train_dict to train_dict
                    val_data = DSet(data_dir if in_images else preprocess_zip, set_type=1, device=device,
                                    num_vertices=num_vertices, batch_channel=False, *args, **kwargs)
                    val_dict = metric_trainer.validation_loop(val_data, epoch=epoch, train_dataset=small_train_data)
                    metric_for_early_stop = val_dict.get("val_epoch_MAP", None)
                    val_loss = val_dict["val_epoch_loss"]
                    # train dict has a flag to stop the trianing
                    steps_budget_stop = train_dict.get('steps_budget_stop', False)

                    training_history[f"epoch_{epoch}"] = {
                        "epoch": epoch,
                        "loss": train_dict["epoch_loss"],
                        "Accuracy": train_dict["epoch_accuracy"],
                        "Validation Loss": val_loss,
                        "Validation Accuracy": val_dict["val_epoch_accuracy"]
                    }
                    # if C.training["hyperparameter_tuning"]:
                    #     # if hyperparameter tuning is enabled, we save the model every epoch
                    #     is_save_model = True
                    # else:
                    #     if metric_for_early_stop is not None:
                    #         # use moving average to smooth the validation loss
                    #         smooth_val_loss = moving_average(metric_for_early_stop)
                    #         is_save_model = smooth_val_loss < best_loss
                    #     else:
                    #         is_save_model = False

                    if metric_for_early_stop is not None:
                        # use moving average to smooth the validation loss
                        metric_for_early_stop_smooth = moving_average(metric_for_early_stop)
                        is_save_model = metric_for_early_stop_smooth < best_metric_for_early_stop
                    else:
                        is_save_model = False
                    if is_save_model:
                        print('New best model found! Saving the model.', metric_for_early_stop)
                        best_metric_for_early_stop = metric_for_early_stop
                        model_path = f"{logging_dir}/{model_id}_exp_{exp_number}_epoch_{epoch}.pt"
                        torch.save(model.state_dict(), model_path)
                        model_path = f"{logging_dir}/{model_id}_exp_{exp_number}_best.pt"
                        torch.save(model.state_dict(), model_path)
                        stale_counter = 0
                    else:
                        stale_counter += 1

                    if val_dict['val_epoch_accuracy'] is not None and best_accuracy < val_dict["val_epoch_accuracy"]:
                        best_accuracy = val_dict["val_epoch_accuracy"]

                    if val_loss is not None and best_loss > val_loss:
                        best_loss = val_loss
                    # this was for debugging models now we only look in validations
                    # if C.training["hyperparameter_tuning"]:
                    #     if best_accuracy < train_dict["epoch_accuracy"]:
                    #         best_accuracy = train_dict["epoch_accuracy"]
                    # else:
                    # #    use validation accuracy
                    # if val_dict['val_epoch_accuracy'] is not None and best_accuracy < val_dict["val_epoch_accuracy"]:
                    #     best_accuracy = val_dict["val_epoch_accuracy"]

                    if stale_counter >= early_stop and early_stop != -1:
                        sys.stdout.write("\nEarly stopping. Metric for early stop did not improve in the last {} epochs.\n".format(early_stop))
                        break
                    if steps_budget_stop:
                        sys.stdout.write(f"\nthe training is stopped at max budget {metric_trainer.steps_global}>{steps_budget}. ")
                        break
                    # save checkpoint
                    metric_trainer.save_checkpoint(epoch, training_history)
            else:
                def save_best_model(_model, _epoch):
                    # callback to save the best model
                    print('New best model found! Saving the model.' )
                    _model_path = f"{logging_dir}/{model_id}_exp_{exp_number}_epoch_{_epoch}.pt"
                    torch.save(_model.state_dict(), _model_path)
                    _model_path = f"{logging_dir}/{model_id}_exp_{exp_number}_best.pt"
                    torch.save(_model.state_dict(), _model_path)
                eval_every_steps = kwargs.get('eval_every_steps', 5)
                report_hook = kwargs.get('report_hook', None)
                val_data = DSet(data_dir if in_images else preprocess_zip, set_type=1, device=device,
                                num_vertices=num_vertices, batch_channel=False, *args, **kwargs)
                train_dict_steps = metric_trainer.train_loop_steps(eval_every_steps=eval_every_steps,
                                                                   report_hook=report_hook,
                                                                   debug_every_steps=200,
                                                                   save_best_model_callback=save_best_model,
                                                                   val_dataset=val_data)
                train_history_steps = train_dict_steps.get("training_history", {})
                for key, value in train_history_steps.items():
                    training_history[key] = value
                # final calculation of the metrics at the end of the training loop steps
                epoch = train_dict_steps["epoch"]
                best_loss = train_dict_steps["best_loss"]
                best_accuracy = train_dict_steps["best_accuracy"]
                best_metric_for_early_stop = None
                # additial training dataset overlaps but it doesn't have noise shuffle
                small_train_data = DSet(data_dir if in_images else preprocess_zip, set_type=3, device=device,
                                        num_vertices=num_vertices, batch_channel=False, *args, **kwargs)
                # concat additional_train_dict to train_dict internally
                train_dict = metric_trainer.train_metrics(small_train_data, train_dict_steps, epoch=epoch)
                print('training results of iteration: ', train_dict)
                # we need a new because the indices got overwritten during training
                val_data = DSet(data_dir if in_images else preprocess_zip, set_type=1, device=device,
                                num_vertices=num_vertices, batch_channel=False, *args, **kwargs)
                metric_trainer.embeddings_plot_freq=1
                val_dict = metric_trainer.validation_loop(val_data, epoch=epoch, train_dataset=small_train_data)
                training_history[f'epoch_{epoch}_last'] = {
                    "epoch": epoch,
                    'steps': train_dict["steps"],
                    'loss_epoch': train_dict["epoch_loss"],
                    "Accuracy": train_dict["epoch_accuracy"],
                    "Validation Loss": val_dict["val_epoch_loss"],
                    "Validation Accuracy": val_dict["val_epoch_accuracy"]
                }
                # merge with train history from steps
                metric_trainer.save_checkpoint(epoch, training_history)

            # save last model
            # model_path = f"{logging_dir}/{model_id}_exp_{exp_number}_last.pt"
            if not skip_training:
                model_last = f"{logging_dir}/{model_id}_exp_{exp_number}_epoch_{epoch}.pt"
                torch.save(model.state_dict(), model_last)
                # save last starts into a json file
                with open(f"{logging_dir}/{model_id}_exp_{exp_number}_last.json", "w") as file:
                    json.dump({"last_epoch": epoch,
                               "best_accuracy": best_accuracy,
                               "best_loss": best_loss,
                               "best_metric_for_early_stop": best_metric_for_early_stop}, file, indent=4)

        print("\n")  # pretty printing
        if skip_training and model_path is None:
            # TODO: here the model id should be given as input argument sometimes now this is deleted
            models_path = [f for f in os.listdir(f"{logging_dir}") if
                           f.endswith('.pt') and f.startswith(f"{model_id}_exp_{exp_number}") and not f.endswith('best.pt')]
            if len(models_path) > 0:
                models_path.sort(key=lambda x: int(x.split('_')[-1].split('.')[0]))
                model_path = os.path.join(logging_dir, models_path[-1])
                print('loading model: ', model_path)
                try:
                    model.load_state_dict(torch.load(model_path))
                except Exception as e:
                    print(f"Error loading model Continue evaluation with model not model untained.")
                model_path = None
                print('Warning model path is now none. The model_path only affets the first seed, you may want to change the order of the seeds accoridngly')
            else:
                print(f"Could not find model:. Skipping evaluation.")

        if not skip_training:
            with open(f"{logging_dir}/training_history_{exp_number}.json", "w") as file:
                json.dump(training_history, file, indent=4)

        test_dataset = DSet(data_dir if in_images else preprocess_zip, set_type=2, device=device,
                            num_vertices=num_vertices, *args, **kwargs)

        metric_testing, embs, labels = metric_trainer.testing_loop(test_dataset)

        with torch.no_grad():
            test_dataset.reset()
            try:
                embedding_evaluation(
                    imcnn=model,
                    test_dataset=test_dataset,
                    metric_learner=metric_trainer,
                    file_name=f"{logging_dir}/model_embedding_{exp_number}",
                    processes=processes,
                    pytorch_model=True,
                    in_images=in_images,
                    embs =embs,
                    labels=labels,
                    device=device
                )
            except Exception as e:
                print('Error during embedding evaluation: ', e, ' re run the config', C)
                embedding_evaluation(
                    imcnn=model,
                    test_dataset=test_dataset,
                    metric_learner=metric_trainer,
                    file_name=f"{logging_dir}/model_embedding_{exp_number}",
                    processes=processes,
                    pytorch_model=True,
                    in_images=in_images,
                    embs =embs,
                    labels=labels,
                    device=device,
                    plot=False
                )
            except Exception as e:
                print('Error during embedding evaluation: ', e, ' skipping embedding evaluation')
            finally:
                print('nothing works sorry no embeddings for you')

            if not skip_training and dataset_name != 'embeddings':
                all_dataset = DSet(data_dir if in_images else preprocess_zip, set_type=2, device=device,
                                   num_vertices=num_vertices, *args, **kwargs)
                preprocess_embeddings(f"{logging_dir}/embeddings_{exp_number}",
                                      all_dataset,
                                      metric_trainer)
    return best_accuracy

def eval_descriptors_txt(config_filename, emb_file, label_file, *args, **kwargs):
    # check config filename if given
    print('loading config file: ', config_filename)
    config = read_config(config_filename)
    C.set_config(config)
    config = C.descriptors
    # data_dir = C.training["data_dir"]
    logging_dir = C.training["logging_dir"]
    # num_vertices = config["num_vertices"]
    # skip_training = C.training["skip_training"]
    # dataset_name = C.dataset_config["dataset_name"]
    processes = config["processes"]
    in_images = C.training["in_images"]
    kwargs['features'] = C.dataset_config['features']


    # Check for GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print('the model is trainied in device: ', device)
    print('kwargs;', kwargs)
    factory = Factory(config_file=config_filename)
    DSet = factory.create_dataset()
    transform = factory.create_transforms()
    kwargs['transform'] = transform  # TODO: fix the order, not it is string somewher and a class somewhere else
    # preprocess_zip = f'{data_dir}.zip'

    maybe_radius = factory.preprocess_data()
    print('RADIUS COMPUTED BY FACTORY: ', maybe_radius)
    if maybe_radius is not None:
        template_radius = maybe_radius
    # _datadir = data_dir
    best_accuracy = 0.
    # Define model
    exp_number = 0
    model, model_id = factory.make_model(DSet, device, *args, **kwargs)
    # model = None
    metric_trainer = factory.make_trainer(DSet, model, device, exp_number, *args, **kwargs)
    files = (emb_file, label_file)
    metric_testing, embs, labels = metric_trainer.testing_loop(None, files=files)

    with torch.no_grad():
        try:
            embedding_evaluation(
                imcnn=model,
                test_dataset=[],
                metric_learner=metric_trainer,
                file_name=f"{logging_dir}/model_embedding_{exp_number}",
                processes=processes,
                pytorch_model=True,
                in_images=in_images,
                embs =embs,
                labels=labels,
                device=device
            )
        except Exception as e:
            print('Error during embedding evaluation: ', e, ' re run the config', C)
            embedding_evaluation(
                imcnn=model,
                test_dataset=[],
                metric_learner=metric_trainer,
                file_name=f"{logging_dir}/model_embedding_{exp_number}",
                processes=processes,
                pytorch_model=True,
                in_images=in_images,
                embs =embs,
                labels=labels,
                device=device,
                plot=False
            )
        except Exception as e:
            print('Error during embedding evaluation: ', e, ' skipping embedding evaluation')
        finally:
            print('nothing works sorry no embeddings for you')

    return best_accuracy

# # @Deprecated
# def train_shape_descriptor(
#         reference_mesh_path,
#         signal_dim,
#         preprocessed_data,
#         n_radial=5,
#         n_angular=8,
#         registration_path="",
#         compute_shot=True,
#         geodesic_diameters_path="",
#         precomputed_gpc_radius=0.037,
#         template_radius=0.027744965069279016,
#         logging_dir="./imcnn_training_logs",
#         processes=1,
#         init_lr=0.00165,
#         weight_decay=0.005,
#         layer_conf=None,
#         downsize_dim=16,
#         model="dirac",
#         add_noise=False,
#         reference_mesh_diameter=2.2093810817030244,
#         early_stop=20,
#         epochs_total=200,
#         num_vertices=6890,
#         skip_training=False,
#         dataset_name='cylinders',
#         batch_size=16):
#     """Trains one singular IMCNN
#
#     Parameters
#     ----------
#     reference_mesh_path: str
#         The path to the reference mesh file.
#     signal_dim: int
#         The dimensionality of the mesh signal
#     preprocessed_data: str
#         The path to the pre-processed data. If you have not pre-processed your data so far and saved it under the given
#         path, this script will execute pre-processing for you. For this to work, you need to pass the arguments which
#         are annotated with '[REQUIRED FOR PRE-PROCESSING]'. If pre-processing is not required, you can ignore those
#         arguments.
#     reference_mesh_diameter: float
#         [REQUIRED FOR BENCHMARKING] The geodesic diameter of the reference mesh. Defaults to the diameter of the first
#         registration mesh (tr_reg_000.ply) in the training set of the FAUST data set. If other reference mesh is
#         selected, adjust this parameter accordingly!
#     n_radial: int
#         [REQUIRED FOR PRE-PROCESSING] The amount of radial coordinates for the template.
#     n_angular: int
#         [REQUIRED FOR PRE-PROCESSING] The amount of angular coordinates for the template.
#     registration_path: str
#         [REQUIRED FOR PRE-PROCESSING] The path of the training-registration files in the FAUST data set.
#     compute_shot: bool
#         [REQUIRED FOR PRE-PROCESSING] Whether to compute SHOT-descriptors during preprocessing as the mesh signal
#     geodesic_diameters_path: str
#         [REQUIRED FOR PRE-PROCESSING] The path to pre-computed geodesic diameters for the FAUST-registration meshes.
#     precomputed_gpc_radius: float
#         [REQUIRED FOR PRE-PROCESSING] The GPC-system radius to use for GPC-system computation. If not provided, the
#         script will calculate it.
#     template_radius: float
#         [OPTIONAL] The template radius of the ISC-layer (the one used during preprocessing, defaults to radius for FAUST
#         data set).
#     logging_dir: str
#         [OPTIONAL] The path to the folder where logs will be stored
#     processes: int
#         [OPTIONAL] The amount of concurrent processes. Affects preprocessing and Princeton benchmark.
#     init_lr: float
#         [OPTIONAL] Initial learning rate.
#     weight_decay: float
#         [OPTIONAL] Weight decay.
#     layer_conf: list
#         [OPTIONAL] List of tuples: The first entry references the output dimensions of the i-th ISC-layer, The second
#         entry references of skips between each rotation while computing the convolution (rotation delta).
#     model: str
#         [OPTIONAL] Which model variant (['dirac', 'geodesic', 'zero']) shall be tuned.
#     add_noise: bool
#         [OPTIONAL] Adds Gaussian noise to the mesh data.
#     """
#     from warnings import warn
#     warn('This function is deprecated, use train_descriptor instead', DeprecationWarning)
#     # Load data
#     preprocess_zip = f"{preprocessed_data}.zip"
#     if not Path(preprocess_zip).is_file():
#         template_radius = preprocess_cylinders(
#             n_radial=n_radial,
#             n_angular=n_angular,
#             target_dir=preprocess_zip[:-4],
#             registration_path=registration_path,
#             shot=compute_shot,
#             geodesic_diameters_path=geodesic_diameters_path,
#             precomputed_gpc_radius=precomputed_gpc_radius,
#             processes=processes,
#             add_noise=add_noise
#         )
#     else:
#         print(f"Found preprocess-results: '{preprocess_zip}'. Skipping preprocessing.")
#
#         # Check for GPU
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#
#     if dataset_name == 'cylinders':
#         DSet = CylinderDataset
#         print('loaded cylinder dataset')
#     elif dataset_name == 'faust':
#         DSet = FaustDataset
#         print('loaded faust dataset')
#     else:
#         raise ValueError(f"Unknown dataset name: {dataset_name}")
#
#     seeds = [10, 20, 30, 40, 50]
#     for exp_number in range(len(seeds)):
#         # Set seeds
#         torch.manual_seed(seeds[exp_number])
#         np.random.seed(seeds[exp_number])
#         sys.stdout.write(f"\n### Experiment no. {exp_number}\n")
#
#         # Define model
#         imcnn = Imcnn(
#             signal_dim=signal_dim,
#             kernel_size=(n_radial, n_angular),
#             template_radius=template_radius,
#             adapt_data=DSet(preprocess_zip, set_type=0, only_signal=True, num_vertices=num_vertices,
#                             device=device),
#             layer_conf=layer_conf,
#             downsize_dim=downsize_dim,
#             variant=model,
#             num_vertices=num_vertices,
#             compute_cov=True
#         )
#         imcnn.to(device)
#         print('model created')
#         print(imcnn)
#         # imcnn = torch.compile(imcnn)
#         metric_trainer = MetricLearner(
#             model=imcnn,
#             dataset=DSet(preprocess_zip, set_type=0, device=device, num_vertices=num_vertices),
#             decay_rate=0.99,
#             decay_steps=500,
#             prev_steps=0,
#             init_lr=init_lr,
#             batch_size=batch_size
#         )
#         # Fit model
#         training_history = {}
#         best_loss = np.inf
#         stale_counter = 0
#         if skip_training:
#             print('skip training. we run the evaluation only')
#         else:
#             for epoch in range(epochs_total):
#                 sys.stdout.write("\n")  # pretty printing
#
#                 metric_trainer.dataset.reset()
#                 # Training
#
#                 train_dict = metric_trainer.train_loop(epoch=epoch)
#                 print('training results of iteration: ', train_dict)
#
#                 # Validation
#                 val_data = DSet(preprocess_zip, set_type=1, device=device, num_vertices=num_vertices)
#                 val_dict = metric_trainer.validation_loop(val_data)
#                 # val_dict = imcnn.validation_loop(val_data, loss_fn, verbose=True)
#                 val_loss = val_dict["val_epoch_loss"]
#
#                 # Remember epoch statistics
#                 training_history[f"epoch_{epoch}"] = {
#                     "epoch": epoch,
#                     "loss": train_dict["epoch_loss"],
#                     "Accuracy": train_dict["epoch_accuracy"],
#                     "Validation Loss": val_loss,
#                     "Validation Accuracy": val_dict["val_epoch_accuracy"]
#                 }
#
#                 # Log best model
#                 if val_loss < best_loss:
#                     best_loss = val_loss
#                     imcnn_path = f"{logging_dir}/imcnn_exp_{exp_number}_epoch_{epoch}.pt"
#                     torch.save(imcnn.state_dict(), imcnn_path)
#                     stale_counter = 0
#                 else:
#                     stale_counter += 1
#
#                 # Early stopping
#                 if stale_counter >= early_stop:
#                     sys.stdout.write("\nEarly stopping.")
#                     break
#
#         print("\n")  # pretty printing
#         if skip_training:
#             # load model
#             models_path = [f for f in os.listdir(f"{logging_dir}") if
#                            f.endswith('.pt') and f.startswith(f"imcnn_exp_{exp_number}")]
#             if len(models_path) > 0:
#                 # sort by epoch_{} and take the last one
#                 models_path.sort(key=lambda x: int(x.split('_')[-1].split('.')[0]))
#                 imcnn_path = os.path.join(logging_dir, models_path[-1])
#                 print('loading model: ', imcnn_path)
#                 imcnn.load_state_dict(torch.load(imcnn_path))
#             else:
#                 print(f"Could not find model:. Skipping evaluation.")
#
#         # Log training statistics
#         with open(f"{logging_dir}/training_history_{exp_number}.json", "w") as file:
#             json.dump(training_history, file, indent=4)
#         test_dataset = DSet(preprocess_zip, set_type=2, device=device, num_vertices=num_vertices)
#         with torch.no_grad():
#             # princeton_benchmark(
#             #     imcnn=imcnn,
#             #     test_dataset=test_dataset,
#             #     ref_mesh_path=reference_mesh_path,
#             #     file_name=f"{logging_dir}/model_benchmark_{exp_number}",
#             #     processes=processes,
#             #     geodesic_diameter=reference_mesh_diameter,
#             #     pytorch_model=True
#             # )
#             test_dataset.reset()
#             # embedding evaluation
#             embedding_evaluation(
#                 imcnn=imcnn,
#                 test_dataset=test_dataset,
#                 file_name=f"{logging_dir}/model_embedding_{exp_number}",
#                 processes=processes,
#                 pytorch_model=True,
#             )
