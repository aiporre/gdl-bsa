import tqdm

from bsa.datasets.shapenet40_data_set import get_file_number

# from geoconv.preprocessing.barycentric_coordinates import compute_barycentric_coordinates
# from geoconv.preprocessing.gpc_system_group import GPCSystemGroup
# from geoconv.utils.misc import shuffle_mesh_vertices, normalize_mesh, find_largest_one_hop_dist
from bsa.geoconv.barycentric_coordinates import compute_barycentric_coordinates
from bsa.geoconv.gpc_system_group import GPCSystemGroup
from bsa.geoconv.utils import shuffle_mesh_vertices
from bsa.preprocessing.preprocess_utils import normalize_mesh, find_largest_one_hop_dist

from pathlib import Path

import pyshot
import os
import trimesh
import numpy as np
import shutil
import json


def get_mesh_files(registration_path, train_or_test="train"):
    # searches iterativelly for all .off files in the registration_path
    mesh_files = []
    for root, dirs, files in os.walk(registration_path):
        for file in files:
            # save only if
            # print('file', file)
            # print('root', root)
            # print('par dir root', os.path.basename(root))
            if file.endswith(".off") and os.path.basename(root) == train_or_test:
                # saves the full path to the file
                mesh_files.append(os.path.join(root, file))
    return mesh_files


def reduce_mesh(mesh, n_vertices):
    # Example of a simple Laplacian smoothing function
    def laplacian_smooth(mesh, iterations=1, alpha=0.5):
        for _ in range(iterations):
            # Calculate the average position of neighboring vertices
            new_vertices = mesh.vertices.copy()
            for i, vertex in enumerate(tqdm.tqdm(mesh.vertices)):
                neighbors = mesh.vertex_neighbors[i]
                if neighbors:
                    new_vertices[i] = vertex + alpha * (np.mean(mesh.vertices[neighbors], axis=0) - vertex)
            mesh.vertices = new_vertices

    # Apply smoothing
    laplacian_smooth(mesh)

    # Check if the mesh is genus zero (optional)
    is_genus_zero = mesh.is_watertight and mesh.is_convex
    print("Is the mesh genus zero?", is_genus_zero)
    # reduce the number of vertices
    mesh = mesh.simplify_quadric_decimation(face_count=n_vertices)
    return mesh


def preprocess_shapenet40(n_radial,
                          n_angular,
                          target_dir,
                          registration_path,
                          shot=True,
                          geodesic_diameters_path="",
                          precomputed_gpc_radius=-1.,
                          processes=1,
                          add_noise=False):
    """Preprocesses the shapenet40-data set

    The shapenet40-data set has to be downloaded from: https://shapenet40-leaderboard.is.tuebingen.mpg.de/

    It was published in:
    > [shapenet40: Dataset and evaluation for 3D mesh registration.]
    (https://www.cv-foundation.org/openaccess/content_cvpr_2014/html/Bogo_shapenet40_Dataset_and_2014_CVPR_paper.html)
    > Bogo, Federica, et al.

    Parameters
    ----------
    n_radial: int
        The amount of radial coordinates for the kernel in your geodesic convolution.
    n_angular: int
        The amount of angular coordinates for the kernel in your geodesic convolution.
    target_dir: str
        The path to the directory in which the preprocessing results will be stored. At the end of the preprocessing
        procedure this directory will be replaced with a zip-compressed archive.
    registration_path: str
        The path to the training-registration meshes of the shapenet40-data set.
    shot: bool
        Whether to compute SHOT-descriptors as mesh signal
    geodesic_diameters_path: str
        Path, which points to *.npy file, that contains the geodesic diameters for all the meshes in the dataset.
    precomputed_gpc_radius: float
        The GPC-system radius to use for GPC-system computation. If not provided, the script will calculate it.
    save_gpc_systems: bool
        Whether to save the GPC-systems.

    Returns
    -------
    float:
        The used kernel radius.
    """
    if not os.path.exists(target_dir):
        os.makedirs(target_dir)

    ##################
    # Load mesh-paths
    ##################
    print('registration path', registration_path)
    paths_reg_meshes = get_mesh_files(registration_path)
    paths_reg_meshes.sort(key=get_file_number)
    assert len(paths_reg_meshes) > 0, " no files found"

    # Create temp dir for normalized meshes
    temp_dir = "./temp_meshes"
    if not os.path.exists(temp_dir):
        os.makedirs(temp_dir)

    # Check whether geodesic diameters have already been computed
    if Path(geodesic_diameters_path).is_file():
        geodesic_diameters = np.load(geodesic_diameters_path)
        print(f"\n\nLoaded geodesic diameters from: '{geodesic_diameters_path}'\n\n")
    else:
        geodesic_diameters = np.full(len(paths_reg_meshes), -1.)

    # Determine GPC-system-radius
    gpc_radius = .0
    for file_idx in range(len(paths_reg_meshes)):
        # Define file names for normalized vertices and faces (=temp.-meshes)
        reg_file_name = f"{paths_reg_meshes[file_idx]}"
        normalized_v_name = f"{temp_dir}/vertices_{file_idx}.npy"
        normalized_f_name = f"{temp_dir}/faces_{file_idx}.npy"
        print('---> [loading in load mesh]', reg_file_name)

        # print stats of mehs
        def get_vertex_count_off(file_path):
            """
            Returns the number of vertices in an OFF file without fully loading the mesh.

            Parameters
            ----------
            file_path: str
                The path to the OFF file.

            Returns
            -------
            int:
                The number of vertices in the OFF file.
            """
            with open(file_path, 'r') as file:
                lines = file.readlines()
                for line in lines:
                    if line.strip() and not line.startswith('#'):
                        if line.strip() == 'OFF':
                            continue
                        parts = line.strip().split()
                        if len(parts) == 3:
                            return int(parts[0])
            return 0

        # Example usage
        # import faulthandler
        #
        # faulthandler.enable()
        vertex_count = get_vertex_count_off(reg_file_name)
        print(f"Number of vertices: {vertex_count}")
        # sleep 1 sec
        print('waiting 10 sec')
        import psutil

        def print_memory_stats():
            """
            Prints memory statistics of the system.
            """
            memory_info = psutil.virtual_memory()
            print(f"Total memory: {memory_info.total / (1024 ** 3):.2f} GB")
            print(f"Available memory: {memory_info.available / (1024 ** 3):.2f} GB")
            print(f"Used memory: {memory_info.used / (1024 ** 3):.2f} GB")
            print(f"Memory usage: {memory_info.percent}%")

        # Example usage
        print_memory_stats()
        trimesh.util.attach_to_log()
        reg_mesh = trimesh.load_mesh(reg_file_name, process=False, use_embree=False)
        reg_mesh = reduce_mesh(reg_mesh, 6890)

        # Check whether normalized meshes already exist
        if not (Path(normalized_v_name).is_file() and Path(normalized_f_name).is_file()):
            # Center and normalize mesh to unit geodesic diameter
            if geodesic_diameters[file_idx] == -1.:
                reg_mesh, geodesic_diameter = normalize_mesh(reg_mesh)
                geodesic_diameters[file_idx] = geodesic_diameter
            else:
                reg_mesh, geodesic_diameter = normalize_mesh(reg_mesh, geodesic_diameters[file_idx])

            # Add noise
            if add_noise:
                reg_mesh.vertices = reg_mesh.vertices + np.random.normal(size=(6890, 3), loc=0, scale=0.0005)

            # Save normalized mesh
            np.save(normalized_v_name, np.asarray(reg_mesh.vertices))
            np.save(normalized_f_name, np.asarray(reg_mesh.faces))
        else:
            vertices = np.load(normalized_v_name)
            faces = np.load(normalized_f_name)
            reg_mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
            print(f"Found temp-files:\n{normalized_v_name}\n{normalized_f_name}\nSkipping to next normalization..")

        if precomputed_gpc_radius == -1.:
            new_candidate = find_largest_one_hop_dist(reg_mesh)
            gpc_radius = new_candidate if new_candidate > gpc_radius else gpc_radius
    if precomputed_gpc_radius > 0:
        gpc_radius = precomputed_gpc_radius
    else:
        gpc_radius = gpc_radius + gpc_radius * .1
    kernel_radius = gpc_radius * 0.75
    print(f"GPC-system radius: {gpc_radius:.3f} | Kernel radius: {kernel_radius:.3f}")

    # Save computed geodesic diameters
    if not Path(geodesic_diameters_path).is_file():
        geodesic_diameters_name = f"{target_dir}/geodesic_diameters.npy"
        np.save(geodesic_diameters_name, geodesic_diameters)

    # Log GPC-system radius and kernel radius
    properties_file = open(f"{target_dir}/gpc_kernel_properties.json", "w")
    json.dump({"gpc_system_radius": gpc_radius, "kernel_radius": kernel_radius}, properties_file, indent=4)
    properties_file.close()

    for file_idx in range(len(paths_reg_meshes)):
        # Define file names

        bc_name = f"{target_dir}/BC_{paths_reg_meshes[file_idx][:-4]}.npy"
        gt_name = f"{target_dir}/GT_{paths_reg_meshes[file_idx][:-4]}.npy"
        signal_name = f"{target_dir}/SIGNAL_{paths_reg_meshes[file_idx][:-4]}.npy"
        print('files are: ', bc_name, gt_name, signal_name)

        # Load normalized mesh
        vertices = np.load(f"{temp_dir}/vertices_{file_idx}.npy")
        faces = np.load(f"{temp_dir}/faces_{file_idx}.npy")
        reg_mesh = trimesh.Trimesh(vertices=vertices, faces=faces)

        # Check whether preprocessed files already exist
        if not (Path(bc_name).is_file() and Path(gt_name).is_file() and Path(signal_name).is_file()):
            #######################################################
            # Shuffle vertices of query mesh and save ground truth
            #######################################################
            reg_mesh, _, ground_truth = shuffle_mesh_vertices(reg_mesh)
            np.save(gt_name, ground_truth)

            ####################
            # Store mesh signal
            ####################
            if shot:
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
            else:
                print('saving without shot')
                np.save(signal_name, np.asarray(reg_mesh.vertices))

            ############################
            # Compute local GPC-systems
            ############################
            print('compute gpc system')
            gpc_systems = GPCSystemGroup(reg_mesh, processes=processes)
            gpc_systems.compute(u_max=gpc_radius)

            ##################################
            # Compute Barycentric coordinates
            ##################################
            print('compute barycentric: ', n_radial, n_angular, kernel_radius)
            bary_coords = compute_barycentric_coordinates(
                gpc_systems, n_radial=n_radial, n_angular=n_angular, radius=kernel_radius
            )
            np.save(bc_name, bary_coords)
        else:
            print(f"Found temp-files:\n{bc_name}\n{gt_name}\n{signal_name}\nSkipping to next temp.-mesh..")

    shutil.rmtree(temp_dir)
    shutil.make_archive(target_dir, "zip", target_dir)
    shutil.rmtree(target_dir)
    print("Preprocessing finished.")

    return kernel_radius
