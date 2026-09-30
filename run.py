import matplotlib as mpl
mpl.use('Agg')
import os.path


import argparse


from bsa.config import Config, read_config

c = read_config()
C = Config()
C.set_config(c)


if __name__ == "__main__":

    args = argparse.ArgumentParser()
    args.add_argument("-c", "--config_filename", type=str, default="configs/config.ini")
    args.add_argument("-e","--experiment_class", type=str, default="shape_descriptor")
    args.add_argument("--skip_training", action="store_true")
    args.add_argument("--model-path", type=str, default=None)


    values = args.parse_args()
    print("#################################################")
    print('Configurations')
    print(values)
    print("#################################################")
    model_path = values.model_path
    if model_path is not None:
        print(' finding model path')
        if os.path.exists(model_path):
            print('model path exists')
        else:
            print('model path does not exist')
            model_path = None
    print('model path: ', model_path)
    experiment_class = values.experiment_class
    skip_training = values.skip_training
    config_filename = values.config_filename
    assert os.path.exists(config_filename), f"config file {config_filename} does not exist"
    c = read_config(config_filename)
    C.set_config(c)


    from bsa.training_pipelines import plot_shape_descriptor, train_descriptor

    print('-------------------')
    print('experiment_class:', experiment_class)
    print('-------------------')
    # correspondance
    if experiment_class == "shape_descriptor":
        train_descriptor(config_filename=config_filename, skip_training=skip_training, model_path=model_path)
    elif experiment_class == "shape_descriptor_plot":
        #TODO: this should also use the config file
        plot_shape_descriptor(
            logging_dir="/path/to/logs/faust_training_results",
            exp_number=0,
            images_dir = "/path/to/data/faust/MPI-FAUST/training/scans",
            dataset_name="mnist",
            num_vertices=6890,
            preprocessed_data="/path/to/data/faust/MPI-FAUST/training/pre16shot",
            projection='embeddings',
            model_name="dirac",
            model_path = model_path,
        )
