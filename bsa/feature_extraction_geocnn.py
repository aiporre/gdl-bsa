import os.path

import pandas as pd
from trimesh import load_mesh
import torch
import numpy as np

from bsa.datasets.cylinder_data_set import CylinderDataset
from bsa.hippospharm.surface import Surface
from bsa.models.geodesic.geocnn import GeodesicCNN
from bsa.datasets.faust_data_set import FaustDataset
from bsa.flash import flash_map


# Function to extract features from the model
def extract_feature(model: GeodesicCNN, dset, path_to_zip: str, save_path, meshes_path, device=None, num_vertices=6890):
    # Get all mesh files in the directory
    print('path fo mesheh:L', meshes_path)
    print('all files are; ', os.listdir(meshes_path))
    mesh_files = [f for f in os.listdir(meshes_path) if f.endswith('.ply') or f.endswith('.obj')]
    print('filteredfielsl;', mesh_files)
    features, labels = [], []
    # Initialize the dataset
    dataset = dset(path_to_zip, set_type=3, device=device, num_vertices=num_vertices)
    mesh_files = dataset.get_mesh_files()
    # Loop through each mesh file
    for mesh_file in mesh_files:
        # Load the mesh file
        mesh = load_mesh(os.path.join(meshes_path, mesh_file))
        # Get the input data and ground truth by file name
        # Predict features without gradient computation
        with torch.no_grad():
            input_data, gt = dataset.get_by_file_name(mesh_file)
            output = model(input_data, get_signal=True).cpu().numpy()
            gt = gt.cpu().numpy()[0]

        # Function to generate output filename based on the mesh file
        def generate_output_filename(mesh_file) -> str:
            if mesh_file.endswith('.ply'):
                return mesh_file.replace('.ply', '_features.npy')
            elif mesh_file.endswith('.obj'):
                return mesh_file.replace('.obj', '_features.npy')
            else:
                raise ValueError(f'Unsupported file format {mesh_file.split(".")[-1]}')

        # Save the output to a npy file
        np.save(os.path.join(save_path, generate_output_filename(os.path.basename(mesh_file))), output)

        # Find spherical parametrization with flash
        map = flash_map(mesh)
        # Compute the center of mass and shift the map (Nx3) to the center of mass
        center = np.mean(map, axis=0)
        map -= center
        # Make hippospharm surface
        print('shape of outoput of neurla network: ', output.shape)
        num_features_geocnn = output.shape[1]
        # compute norm of vector across first dimension
        # v = np.linalg.norm(output, axis=1)
        v = np.max(output, axis=1)
        print('creating surface')
        surface = Surface(data=map, N=map.shape[0])
        print('updating r')
        surface.update_r(v)
        # Get features
        print('computing harmonics')
        harmonics = surface.get_harmonics()
        print('extracting faetuers from the harmondis')
        features_sample = harmonics.compute_features()
        print('appending features for file: ', mesh_file)
        features.append(features_sample)
        labels.append(gt)
        print('done n... nect file')

        # for i in tqdm.tqdm(range(num_features_geocnn), desc=f"Computing harmonics{mesh_file}", total=num_features_geocnn):
        #     surface = Surface(data=map, N=map.shape[0])
        #     values = output[:, i]
        #     surface.update_r(values)
        #     # Get features
        #     features_sample = harmonics.compute_features()
        #     features.append(features_sample)
        #     labels.append(gt)

    # Create a dataframe from the features and labels
    N = len(features[0])
    column_names = ['feat_' + str(i) for i in range(N)]
    df = pd.DataFrame(features, columns=column_names)
    df['label'] = labels
    feature_path = os.path.join(save_path, 'features.csv')
    # Save the dataframe to a csv file
    df.to_csv(feature_path, index=False)
    # Print statistics of the dataframe and the size of csv file
    print(df.describe())
    print('size of csv file', os.path.getsize(feature_path) / 1024 / 1024, 'MB')


def make_model(DSet, preprocess_zip, num_vertices, device,
               signal_dim=3, n_radial=6, n_angular=8, template_radius=0.516993286759038686, layer_conf=None,
               downsize_dim=64, model="dirac",
               ):
    # Define model
    imcnn = GeodesicCNN(
        signal_dim=signal_dim,
        kernel_size=(n_radial, n_angular),
        template_radius=template_radius,
        adapt_data=DSet(preprocess_zip, set_type=0, only_signal=True, num_vertices=num_vertices,
                        device=device),
        layer_conf=layer_conf,
        downsize_dim=downsize_dim,
        variant=model,
        num_vertices=num_vertices,
        compute_cov=True
    )
    imcnn.to(device)
    return imcnn


def main():
    FAUST = False
    if FAUST:
        path_to_zip = '/path/to/data/faust/MPI-FAUST/training/preprocessed.zip'
        path_to_save = '/path/to/data/faust/MPI-FAUST/training/harmonics'
        meshes_path = '/path/to/data/faust/MPI-FAUST/training/registrations'
        path_to_model_saved = '/path/to/data/faust/MPI-FAUST/training/imcnn_exp_0_best.pt'
        dataset_name = 'faust'
        num_vertices = 6890
    else:
        path_to_zip = '/path/to/data/cylinders/preprocessed_dataset.zip'
        path_to_save = '/path/to/data/cylinders/harmonics'
        meshes_path = '/path/to/data/cylinders/training3class'
        path_to_model_saved = '/path/to/data/faust/MPI-FAUST/training/imcnn_exp_0_best.pt'
        dataset_name = 'cylinders'
        num_vertices = 200

    signal_dim = 544  # Set it to 3 if `compute_shot=False`
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dataset_name == 'cylinders':
        DSet = CylinderDataset
        print('loaded cylinder dataset')
    elif dataset_name == 'faust':
        DSet = FaustDataset
        print('loaded faust dataset')
    else:
        raise ValueError(f"Unknown dataset name: {dataset_name}")

    model = make_model(DSet, path_to_zip, num_vertices=num_vertices, device=device, signal_dim=signal_dim,
                       layer_conf=[(16, 1)], downsize_dim=16, model="dirac", n_radial=5, n_angular=8)
    # load weights of the model:
    model.load_state_dict(torch.load(path_to_model_saved))
    model.eval()
    extract_feature(model, DSet, path_to_zip, path_to_save, meshes_path, device=device, num_vertices=num_vertices)


if __name__ == '__main__':
    main()
