import shutil
# import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

import pyshot
from pathlib import Path
import torch
from random import shuffle

import os

from bsa.preprocessing.preprocess_utils import create_empty_file, shuffle_mesh_vertices, \
    find_largest_one_hop_dist
from bsa.datasets.labels_data import get_file_number
from bsa.config import Config
import trimesh
import numpy as np

C = Config()
if C.torch_geometric:
    import torch_geometric as tg

    print('imported torch_geometric')
    print('torch_geometric version:', tg.__version__)
else:
    print('torch geometric is not set in config.ini. Make True')


def process_single_mesh(file_idx, mesh_paths, meshes_dir, target_dir, feature_function):
    m = mesh_paths[file_idx]
    mesh_path = os.path.join(meshes_dir, m)
    # define file names
    bc_name = f"{target_dir}/BC_{m[:-4]}.pt"
    gt_name = f"{target_dir}/GT_{m[:-4]}.pt"
    signal_name = f"{target_dir}/SIGNAL_{m[:-4]}.pt"
    lock_name = f"{target_dir}/LOCK_{m[:-4]}.lock"


    if Path(lock_name).is_file():
        return f"Lock file exists: {lock_name}"

    create_empty_file(lock_name)

    if Path(bc_name).is_file() and Path(gt_name).is_file() and Path(signal_name).is_file():
        os.remove(lock_name)
        return f"Skipping: {m}"
    # Check whether preprocessed files already exist
    m = mesh_paths[file_idx]
    mesh_path = os.path.join(meshes_dir, m)
    reg_mesh = trimesh.load(mesh_path)
    # center the positions
    center = reg_mesh.center_mass
    # scale = (1.0 / np.abs(np.array(reg_mesh.vertices)).max()) * 0.999999
    scale = np.abs(np.array(reg_mesh.vertices)- center).max()
    pos = (reg_mesh.vertices - center) * scale
    pos = torch.tensor(pos, dtype=torch.float32)

    # construct the Data from torch_geometric
    data = tg.data.Data(pos=pos)
    data.face = torch.tensor(reg_mesh.faces).T
    face_to_edge_transformer = tg.transforms.FaceToEdge(remove_faces=False)
    data = face_to_edge_transformer(data)  # creates the field data.edge_index with the faces

    # precompute sparse tensor if configured.
    if C.preprocess_config["compute_adj_t"]:
        to_sparse_transformer = tg.transforms.ToSparseTensor()
        data = to_sparse_transformer(data)
    if C.preprocess_config["compute_polar_coords"]:
        from bsa.models.graph.graph_transforms import PolarCoordinatesTransformer
        polar_transformer = PolarCoordinatesTransformer()
        data = polar_transformer(data)


    # Shuffle vertices of query reg_mesh and save ground truth
    reg_mesh, _, ground_truth_labels = shuffle_mesh_vertices(reg_mesh)
    data.y = torch.from_numpy(ground_truth_labels).long()
    # save data object with y field
    torch.save(data.y, gt_name)

    # compute and save signal
    if feature_function == "shot":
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
        data.x = torch.from_numpy(shot_descrs).float()
        # save signal
        torch.save(data, signal_name)
    elif feature_function == "pseudo_anatomy":
        print('compute pseudo_anatomy')
        ref_mesh = C.descriptors["reference_mesh_path"]

    else:
        data.x = data.pos
        # save signal
        torch.save(data, signal_name)
    # save barycentric coordinates as zero tensor
    torch.save(0, bc_name)
    # processed finished, remove lock file
    os.remove(lock_name)
    return f"Processed: {m}"



def preprocess_tg(meshes_dir,
                  target_dir,
                  feature_function=None):
    """
    :param meshes_dir: dataset with the meshes files
    :param target_dir: directory name "example" will create example.zip
    :param feature_function: function to extract features
    :return:

    """

    if not os.path.exists(target_dir):
        os.makedirs(target_dir)

    # get all the reg_mesh-paths
    mesh_paths = [f for f in os.listdir(meshes_dir) if f.endswith('.obj')]
    mesh_paths.sort(key=get_file_number)

    file_idxs = list(range(len(mesh_paths)))
    shuffle(file_idxs)
    print(f"Found {len(file_idxs)} meshes in {meshes_dir}.")
    n_processes = C.preprocess_config["n_processes"]

    # Parallel processing
    # n_processes = n_processes or (mp.cpu_count() - 1)
    # with mp.Pool(n_processes) as pool:
    #     results = list(tqdm(pool.imap(process_single_mesh, file_idxs), total=len(file_idxs), desc="Processing Meshes"))

    with ProcessPoolExecutor(max_workers=n_processes) as executor:
        futures = {
            executor.submit(process_single_mesh, idx, mesh_paths, meshes_dir, target_dir, feature_function): idx
            for idx in file_idxs
        }
        results = []
        for future in tqdm(as_completed(futures), total=len(futures), desc="Processing Meshes"):
            results.append(future.result())
    # 
    # report results counts
    skipped = sum(1 for r in results if r.startswith("Skipping"))
    locked = sum(1 for r in results if r.startswith("Lock file exists"))
    processed = len(results) - skipped - locked
    print(f"Processed: {processed}, Skipped: {skipped}, Locked: {locked}")

    # shutil.rmtree(temp_dir)
    if not os.path.exists(target_dir + ".zip"):
        shutil.make_archive(target_dir, "zip", target_dir)
        # check if zip file is created
        if os.path.exists(target_dir + ".zip"):
            print("Created zip file:", target_dir + ".zip")
        else:
            print("Failed to create zip file.")
    else:
        print('zip already exists:', target_dir + ".zip")
    print("Preprocessing finished.")
    return -1
