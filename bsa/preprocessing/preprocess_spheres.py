import json
import os.path
import shutil
from pathlib import Path

import numpy as np
import pyshot
import tqdm
import trimesh
from bsa.config import Config
from bsa.flash import flash_map
from bsa.preprocessing.preprocess_utils import find_largest_one_hop_dist, normalize_for_shot, \
    normalize_for_render_taco
from bsa.datasets.labels_data import get_file_number
from bsa.hippospharm.surface import SphereSignal
from bsa.s2cnn.mesh_convert import ProjectOnSphere

# from bsa.preprocess_utils import get_file_number

C = Config()
if C.torch_geometric:
    import torch_geometric as tg

    print('imported torch_geometric')
    print('torch_geometric version:', tg.__version__)
else:
    print('torch geometric is not set in config.ini. Make True')


# def get_file_number(file_name):
#     """ Extract the number from a file name"""
#
#     if C.dataset_config["dataset_name"] == "faust":
#         raise NotImplementedError
#     elif C.dataset_config["dataset_name"] == "cylinder":
#         raise NotImplementedError
#     elif C.dataset_config["dataset_name"].upper() == "ADNI":
#         for elem in file_name.split("sub-")[-1].split(".")[0].split("_"):
#             if elem.isdigit():
#                 return int(elem)
#     else:
#         raise ValueError(f"Unknown dataset, given {C.dataset_config['dataset_name']}, available are faust, cylinder, ADNI")
#     raise RuntimeError(f'File name {file_name} does not contain a number')


def preprocess_spheres(meshes_dir,
                       target_dir,
                       feature_function='shot',
                       geodesic_diameters_path='geodesic_diameters.npy',
                       precomputed_gpc_radius=-1.,
                       spherical_coordinate_method='flash', ):
    """ preprocess meshes and compute spherical parametrizations"""
    if not os.path.exists(target_dir):
        os.makedirs(target_dir)

    # Load mesh-paths
    mesh_paths = [f for f in os.listdir(meshes_dir) if f.endswith('.obj')]
    mesh_paths.sort(key=get_file_number)

    # if adni the search for the particiapnt.csv file
    # search for participants.cvs file in the parent file
    # if C.dataset_config["dataset_name"].upper() == "ADNI":
    #     parent_reg_path = os.path.dirname(mesh_paths)
    #     print('searching for labels in parent path:', parent_reg_path)
    #     found = False
    #     for file in os.listdir(parent_reg_path):
    #         if 'participants.csv' == file:
    #             print('found participants.csv file:', file)
    #             found = True
    #             labels = file
    #             break
    #     assert found, f'participants.csv file not found in parent directory  {parent_reg_path}'
    #     labels_path = os.path.join(parent_reg_path, labels)
    #     labels = pd.read_csv(labels_path, sep=',')
    #     ids = labels['participant_id'].apply(lambda x: get_file_number(x))
    #     labels.index = ids
    # else:
    #     labels = None
    #
    # Create temp dir for normalized meshes
    temp_dir = "./temp_meshes"
    if not os.path.exists(temp_dir):
        os.makedirs(temp_dir)

    # Check whether geodesic diameters have already been computed
    if Path(geodesic_diameters_path).is_file():
        geodesic_diameters = np.load(geodesic_diameters_path)
        print(f"\n\nLoaded geodesic diameters from: '{geodesic_diameters_path}'\n\n")
    else:
        geodesic_diameters = np.full(len(mesh_paths), -1.)

    # Determine GPC-system-radius
    gpc_radius = .0
    if feature_function == 'shot':
        # TODO: symplify this normalization it always need to check the files exist load reg_mess unnecessarily
        gpc_radius = normalize_for_shot(geodesic_diameters, gpc_radius, mesh_paths, meshes_dir, precomputed_gpc_radius,
                                        temp_dir)
    elif feature_function == 'render_cohen':
        # normalization of Taco et 2018
        gpc_radius = 1
        normalize_for_render_taco(mesh_paths, meshes_dir, temp_dir)
    else:
        gpc_radius = 1

    # Compute GPC-system radius
    if precomputed_gpc_radius > 0:
        gpc_radius = precomputed_gpc_radius
    else:
        gpc_radius = gpc_radius + gpc_radius * .1
    kernel_radius = gpc_radius * 0.75
    print(f"GPC-system radius: {gpc_radius:.3f} | Kernel radius: {kernel_radius:.3f}")

    # Log GPC-system radius and kernel radius
    with open(f"{target_dir}/gpc_kernel_properties.json", "w") as properties_file:
        json.dump({"gpc_system_radius": gpc_radius, "kernel_radius": kernel_radius}, properties_file, indent=4)

    # Preprocess meshes object fro render_cohen
    if feature_function == 'render_cohen':
        bandwidth = C.preprocess_config['bandwidth']  # see class model line 12 at https://github.com/jonkhler/s2cnn/blob/master/examples/shrec17/model.py
        bandwidth = int(bandwidth)
        # I m using the first value maybe it is differnt for hippocampus
        project_on_sphere = ProjectOnSphere(bandwidth=bandwidth)
    else:
        project_on_sphere = None
    #shuffle mesh paths to avoid that multiple processes work on the same meshes
    import random
    iteration_indices = list(range(len(mesh_paths)))
    random.shuffle(iteration_indices)
    for file_idx in tqdm.tqdm(iteration_indices):
        # Define file names
        gt_name = f"{target_dir}/GT_{mesh_paths[file_idx][:-4]}.npy"
        coords_name = f"{target_dir}/BC_{mesh_paths[file_idx][:-4]}.npy"
        signal_name = f"{target_dir}/SIGNAL_{mesh_paths[file_idx][:-4]}.npy"
        lock_file = f"{target_dir}/LOCK_{mesh_paths[file_idx][:-4]}.lock"

        # Skip if already processed
        if Path(signal_name).is_file() and Path(coords_name).is_file() and Path(gt_name).is_file():
            print(f"Found temp-files:\n{coords_name}\n{signal_name}\n{gt_name}\nSkipping to next temp.-mesh..")
            continue

        # If another process created a lock, skip
        if Path(lock_file).is_file():
            print(f"Lock exists for: {lock_file}\nSkipping this mesh (another process might be working on it).")
            continue

        # Create a simple lock file (best-effort, without exception handling)
        lock_created = False
        with open(lock_file, "w") as fd:
            fd.write(f"PID:{os.getpid()}\n")
        lock_created = True

        # Load normalized mesh
        vertices = np.load(f"{temp_dir}/vertices_{file_idx}.npy")
        faces = np.load(f"{temp_dir}/faces_{file_idx}.npy")
        reg_mesh = trimesh.Trimesh(vertices=vertices, faces=faces)

        # Save placeholder ground truth
        np.save(gt_name, np.zeros(1))

        ####################
        # Store mesh signal
        ####################
        descriptor = None
        if feature_function == 'shot':
            print('compute shot')
            radius = find_largest_one_hop_dist(reg_mesh) * 2.5
            shot_descrs = pyshot.get_descriptors(
                reg_mesh.vertices,
                reg_mesh.faces,
                radius=radius,
                local_rf_radius=radius,
                min_neighbors=10,
                n_bins=16,
                double_volumes_sectors=True,
                use_interpolation=True,
                use_normalization=True
            )
            np.save(signal_name, shot_descrs)
            descriptor = shot_descrs
        elif feature_function == 'render_cohen':
            print('compute render cohen')
            descriptor = project_on_sphere(reg_mesh)
            np.save(signal_name, descriptor)
        elif feature_function == 'radial_normal':
            print('compute radial normal')
            coords = reg_mesh.vertices - reg_mesh.vertices.mean(axis=0)
            radial_distance = np.linalg.norm(coords, axis=1)
            normals = reg_mesh.vertex_normals
            # compute per-vertex angle safely
            norms_coords = np.linalg.norm(coords, axis=1)
            norms_normals = np.linalg.norm(normals, axis=1)
            denom = norms_coords * norms_normals
            valid = denom > 0
            angles = np.zeros(len(coords))
            dots = np.einsum('ij,ij->i', coords, normals)
            angles[valid] = np.arccos(np.clip(dots[valid] / denom[valid], -1.0, 1.0))
            descriptor = np.stack([radial_distance, angles], axis=1)
            np.save(signal_name, descriptor)
        elif feature_function == 'constant':
            print('compute constant')
            descriptor = np.ones(len(reg_mesh.vertices))
            np.save(signal_name, descriptor)
        else:
            print('saving without shot')
            descriptor = np.asarray(reg_mesh.vertices)
            np.save(signal_name, descriptor)

        ############################
        # Compute local spherical parametrizations
        ############################
        if spherical_coordinate_method == 'flash':
            print('compute spherical parametrizations')
            sphere_coords = flash_map(reg_mesh)
            sphere_coords = sphere_coords - sphere_coords.mean(axis=0)
        elif spherical_coordinate_method == 'esteves':
            raise NotImplementedError
        elif spherical_coordinate_method == 'shot_sphere':
            sphere_coords = flash_map(reg_mesh)
            sphere_coords = sphere_coords - sphere_coords.mean(axis=0)
            sphere_surface = SphereSignal(descriptor, sphere_coords, N=1000)
            descriptor = sphere_surface.signal
            sphere_coords = sphere_surface.signal_coords
            np.save(signal_name, descriptor)
        elif spherical_coordinate_method == 'render_cohen':
            sphere_coords = project_on_sphere.sgrid
        else:
            raise ValueError(f"Unknown spherical coordinate method: {spherical_coordinate_method}")

        np.save(coords_name, sphere_coords)

        # Remove lock so other processes can work on this mesh
        if lock_created and Path(lock_file).is_file():
            Path(lock_file).unlink(missing_ok=True)

    shutil.rmtree(temp_dir)
    shutil.make_archive(target_dir, "zip", target_dir)
    shutil.rmtree(target_dir)
    print("Preprocessing finished.")
