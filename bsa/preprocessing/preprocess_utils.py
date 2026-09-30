from pathlib import Path

import numpy as np
import pygeodesic.geodesic as geodesic
import trimesh
from tqdm import tqdm
from bsa.config import Config

import concurrent.futures
C = Config()


def find_largest_one_hop_dist(object_mesh):
    """Finds the largest Euclidean distance from center vertex to a one-hop neighbor in a triangle mesh

    Returns
    -------
    float:
        The largest initialization distance from a center-vertex to a one-hop neighbor in the triangle mesh
    """
    all_edges = object_mesh.vertices[object_mesh.edges]
    return np.linalg.norm(all_edges[:, 0, :] - all_edges[:, 1, :], axis=-1).max()


def normalize_mesh(mesh, geodesic_diameter=None):
    """Center mesh and scale x, y and z dimension with '1/geodesic diameter'.

    Parameters
    ----------
    mesh: trimesh.Trimesh
        The triangle mesh, that shall be normalized
    geodesic_diameter: float
        The geodesic diameter. If not provided, this function will compute the geodesic diameter.

    Returns
    -------
    (trimesh.Trimesh, float):
        The normalized mesh and the geodesic diameter, with which the mesh was normalized
    """
    # Center mesh
    print(mesh.vertices)
    for dim in range(3):
        mesh.vertices[:, dim] = mesh.vertices[:, dim] - mesh.vertices[:, dim].mean()

    # Determine geodesic diameter
    if geodesic_diameter is None:
        distance_matrix, geodesic_diameter = compute_geodesic_diameter(mesh)

    # Scale mesh
    for dim in range(3):
        mesh.vertices[:, dim] = mesh.vertices[:, dim] * (1 / geodesic_diameter)

    return mesh, geodesic_diameter


def compute_geodesic_diameter(mesh):
    """Computes the geodesic diameter of a mesh.

    In case the mesh contains a pair of vertices which are not connected by a path, this
    function returns the largest geodesic distance that has been seen as the geodesic diameter.

    Parameters
    ----------
    mesh: trimesh.Trimesh
        The triangle mesh, for which the geodesic diameter shall be calculated.

    Returns
    -------
    (np.array, float):
        The distance matrix between all vertices of the mesh and the geodesic diameter of the mesh.
    """
    n_vertices = mesh.vertices.shape[0]
    distance_matrix = np.zeros((n_vertices, n_vertices))
    print(' computing py goedesic')
    geoalg = geodesic.PyGeodesicAlgorithmExact(mesh.vertices, mesh.faces)
    print(' ok pyGeodei algorith exact')
    for sp in tqdm(range(n_vertices), postfix=f"Calculating geodesic diameter.."):
        distances, _ = geoalg.geodesicDistances([sp], None)
        distance_matrix[sp] = distances
    return distance_matrix, distance_matrix[distance_matrix != np.inf].max()


def normalize_for_shot(geodesic_diameters, gpc_radius, mesh_paths, meshes_dir, precomputed_gpc_radius, temp_dir):
    for file_idx in range(len(mesh_paths)):
        # define file names for normalized vertices and faces (=temp.-meshes)
        mesh_file_name = f"{meshes_dir}/{mesh_paths[file_idx]}"
        normalized_v_name = f"{temp_dir}/vertices_{file_idx}.npy"
        normalized_f_name = f"{temp_dir}/faces_{file_idx}.npy"
        reg_mesh = trimesh.load_mesh(mesh_file_name)

        # NOTE: NORMALIZATION is necessary for the SHOT descriptor
        if not (Path(normalized_v_name).is_file() and Path(normalized_f_name).is_file()):
            # Center and normalize mesh to unit geodesic diameter
            if geodesic_diameters[file_idx] == -1.:
                reg_mesh, geodesic_diameter = normalize_mesh(reg_mesh)
                geodesic_diameters[file_idx] = geodesic_diameter
            else:
                reg_mesh, geodesic_diameter = normalize_mesh(reg_mesh, geodesic_diameters[file_idx])

            # # Add noise
            # if add_noise:
            #     reg_mesh.vertices = reg_mesh.vertices + np.random.normal(size=(6890, 3), loc=0, scale=0.0005)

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
    return gpc_radius



def process_mesh_for_render_taco(file_idx, mesh_paths, meshes_dir, temp_dir):
    mesh_file_name = f"{meshes_dir}/{mesh_paths[file_idx]}"
    normalized_v_name = f"{temp_dir}/vertices_{file_idx}.npy"
    normalized_f_name = f"{temp_dir}/faces_{file_idx}.npy"
    normalized_n_name = f"{temp_dir}/normals_{file_idx}.npy"
    reg_mesh = trimesh.load_mesh(mesh_file_name)

    if not (Path(normalized_v_name).is_file() and Path(normalized_f_name).is_file()):
        reg_mesh.remove_degenerate_faces()
        reg_mesh.fix_normals()
        reg_mesh.fill_holes()
        reg_mesh.remove_duplicate_faces()
        reg_mesh.remove_infinite_values()
        reg_mesh.remove_unreferenced_vertices()

        reg_mesh.apply_translation(-reg_mesh.centroid)

        r = np.max(np.linalg.norm(reg_mesh.vertices, axis=-1))
        reg_mesh.apply_scale(1 / r)

        r = np.max(np.linalg.norm(reg_mesh.vertices, axis=-1))
        reg_mesh.apply_scale(0.99 / r)
        np.save(normalized_v_name, np.asarray(reg_mesh.vertices))
        np.save(normalized_f_name, np.asarray(reg_mesh.faces))
        np.save(normalized_n_name, np.asarray(reg_mesh.vertex_normals))
        print(' saved temp files for mesh:', mesh_file_name)
    else:
        print(f"Found temp-files:\n{normalized_v_name}\n{normalized_f_name}\nSkipping to next normalization..")

def normalize_for_render_taco(mesh_paths, meshes_dir, temp_dir):
    # check if if all file indices are already processed
    all_processed = True
    v_files = [f for f in Path(temp_dir).glob('vertices_*.npy')]
    if len(v_files) != len(mesh_paths):
        all_processed = False
    # not for noremals
    n_files = [f for f in Path(temp_dir).glob('normals_*.npy')]
    if len(n_files) != len(mesh_paths):
        all_processed = False
    # now faces
    f_files = [f for f in Path(temp_dir).glob('faces_*.npy')]
    if len(f_files) != len(mesh_paths):
        all_processed = False
    if not all_processed:
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
            futures = [
                executor.submit(process_mesh_for_render_taco, file_idx, mesh_paths, meshes_dir, temp_dir)
                for file_idx in range(len(mesh_paths))
            ]
            concurrent.futures.wait(futures)
    else:
        print('All meshes already processed for render taco. Skipping..')


def create_empty_file(file_path):
    with open(file_path, 'w') as f:
        f.write('')


def get_unique_ids():
    # return 10 digits uid
    a = np.random.randint(1e9, 1e10, 1)[0]
    return str(a)


def shuffle_mesh_vertices(mesh, given_shuffle=None):
    """Shuffles the vertices of the mesh

    Parameters
    ----------
    mesh: trimesh.Trimesh
        The mesh from which you want to shuffle the vertices
    given_shuffle: np.ndarray
        A given shuffle of the vertices

    Returns
    -------
    (trimesh.Trimesh, np.ndarray, np.ndarray)
        The same mesh but with a different vertices order. Additionally, two arrays are returned. Both contain vertex
        indices. Given a vertex index 'idx', it holds that:

        mesh.vertices[idx] == shuffled_mesh.vertices[shuffle_map[idx]] == mesh.vertices[ground_truth[shuffle_map[idx]]]
    """
    ground_truth = np.arange(mesh.vertices.shape[0])
    if given_shuffle is None:
        np.random.shuffle(ground_truth)
    else:
        ground_truth = np.copy(given_shuffle)
    mesh_vertices = np.copy(mesh.vertices)[ground_truth]

    shuffle_map = []
    for vertex_idx in range(mesh.vertices.shape[0]):
        shuffle_map.append(np.where(ground_truth == vertex_idx)[0])
    shuffle_map = np.array(shuffle_map).flatten()

    mesh_faces = np.copy(mesh.faces)
    for face_idx in range(mesh.faces.shape[0]):
        mesh_faces[face_idx, 0] = shuffle_map[mesh.faces[face_idx, 0]]
        mesh_faces[face_idx, 1] = shuffle_map[mesh.faces[face_idx, 1]]
        mesh_faces[face_idx, 2] = shuffle_map[mesh.faces[face_idx, 2]]

    shuffled_mesh = trimesh.Trimesh(vertices=mesh_vertices, faces=mesh_faces)

    return shuffled_mesh, shuffle_map, ground_truth


def align_meshes(source_fn, target_fn, get_coords_only=False):
    """
    Align source mesh and target mesh using ICP or other methods.
    The output is centered in origin just rotation applied.
    :param source_fn:
    :param target_fn:
    :return:
    """
    source_mesh = trimesh.load(source_fn)
    target_mesh = trimesh.load(target_fn)
    # compute the SVD-based alignment
    center_s = source_mesh.center_mass
    center_t = target_mesh.center_mass
    pos_s = np.array(source_mesh.vertices) - center_s
    pos_t = np.array(target_mesh.vertices) - center_t
    # compute covariance matrix
    H = pos_s.T @ pos_t
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    # check R determinant must be 1
    if np.linalg.det(R) < 0:
        Vt[2, :] *= -1
        R = Vt.T @ U.T
    # apply rotation
    pos_aligned = (R @ pos_s.T).T
    if get_coords_only:
        return pos_aligned
    else:
        # rebuild mesh with coords
        mesh = trimesh.Trimesh(vertices=pos_aligned, faces=source_mesh.faces)
        return mesh

def compute_pseudo_anatomy_features(coords, atlas_main_axis = np.array([1.0, 0.0, 0.0]), normalization = False):
    """
    compute pseudo-anatomy features for the given mesh.
    This algorithm computes the PCA axis and uses it to define a coordinate system.
    :param coords:
    :return:
    """
    # center the coords
    center = coords.mean(axis=0)
    centered_coords = coords - center
    # compute covariance matrix
    cov = np.cov(centered_coords, rowvar=False)
    # compute eigenvalues and eigenvectors
    eigvals, eigvecs = np.linalg.eigh(cov)

    # sort eigenvalues and eigenvectors
    idx = np.argsort(eigvals)[::-1]
    eigvecs = eigvecs[:, idx]
    # check the consistency of the eigen vectors
    if np.dot(eigvecs[:,0], atlas_main_axis) < 0:
        eigvecs[:,0] = -eigvecs[:,0]

    # project coords onto eigenvectors
    projected_coords = centered_coords @ eigvecs

    # normalize to [0, 1] maybe
    if normalization:
        projected_coords = projected_coords / np.sqrt(eigvals + 1e-8)
    return projected_coords
