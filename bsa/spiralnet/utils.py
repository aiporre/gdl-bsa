# the code in this file is adapted from spiralnet_plus
#  github.com/sw-gon
import os.path
import trimesh as om
import torch
from sklearn.neighbors import KDTree
import numpy as np

# Original functions  using trimesh instead of openmesh
def _next_ring(mesh, last_ring, other):
    """
    aux finds the next ring.
    :param mesh:
    :param last_ring:
    :param other:
    :return:
    """
    res = []
    for v in last_ring:
        after_last_ring = False
        for nv in mesh.vertex_neighbors[v]:
            if after_last_ring:
                if nv not in last_ring and nv not in other and nv not in res:  # checks if this really a new vertye
                    res.append(nv)
            if nv in last_ring:
                after_last_ring = True
        for nv in mesh.vertex_neighbors[v]:
            if nv in last_ring:
                break
            if nv not in last_ring and nv not in other and nv not in res:  # same here
                res.append(nv)
    return res


def extract_spirals(mesh, seq_length, dilation=1):
    """
    Extracts spirals from the mesh vertices.
    :param mesh:
    :param seq_length:
    :param dilation:
    :return:
    """
    spirals = []
    for v in range(len(mesh.vertices)):
        reference_one_ring = mesh.vertex_neighbors[v]
        spiral = [v]  # start with the vertex itself 0-ring(v)
        one_ring = list(reference_one_ring)
        last_ring = one_ring
        next_ring = _next_ring(mesh, last_ring, spiral)
        spiral.extend(last_ring)
        while len(spiral) + len(next_ring) < seq_length * dilation:
            if not next_ring:  # stops wen the leght of the spiral is enough
                break
            last_ring = next_ring
            next_ring = _next_ring(mesh, last_ring, spiral)
            spiral.extend(last_ring)
        if len(next_ring) > 0:  # if there is still a next ring, add it
            spiral.extend(next_ring)
        else:
            kdt = KDTree(mesh.vertices, metric='euclidean')
            spiral = kdt.query(np.expand_dims(mesh.vertices[spiral[0]], axis=0),
                               k=seq_length * dilation,
                               return_distance=False).tolist()
            spiral = [item for subspiral in spiral for item in subspiral]
        spirals.append(spiral[:seq_length * dilation][::dilation])
    return spirals


def compute_spiral_indices(data, spiral_length, dilation):
    """
    Computes spiral indices for a given mesh data.
    :param dilation:
    :param spiral_length:
    :param data:
    :return:
    """
    assert hasattr(data, 'pos') and hasattr(data, 'face'), "Data must contain pos and face attributes"
    pos, faces = data.pos, data.face.T
    # make mesh
    spiral_indices = compute_spiral_from_mesh_data(pos, faces, spiral_length, dilation)
    return spiral_indices


def compute_spiral_from_mesh_data(pos, faces, spiral_length, dilation):
    mesh = om.Trimesh(vertices=pos, faces=faces)
    # compute spirals
    spirals = extract_spirals(mesh, seq_length=spiral_length, dilation=dilation)
    spirals_indices = torch.tensor(spirals, dtype=torch.long)
    return spirals_indices

def to_sparse(spmat):
    return torch.sparse.FloatTensor(
        torch.LongTensor([spmat.tocoo().row,
                          spmat.tocoo().col]),
        torch.FloatTensor(spmat.tocoo().data), torch.Size(spmat.tocoo().shape))

def compute_spiral_indices_with_pools(template_path,  dilation, spiral_lengths=None,pools=None, root_dir='./spiral_data'):
    """
    Computes spiral indices for a given mesh data.
    :param dilation:
    :param spiral_length:
    :param data:
    :return:
    """
    if pools is None:
        pools = [0.25, 0.25, 0.25]
    if spiral_lengths is None:
        spiral_lengths = [9 for _ in pools]
    elif isinstance(spiral_lengths, int):
        spiral_lengths = int(spiral_lengths)
        spiral_lengths = [spiral_lengths for _ in pools]
    else:
        assert len(spiral_lengths) == len(pools), "Length of spiral_lengths must be equal to length of pools"
        assert all([isinstance(x, int) for x in spiral_lengths]), "All elements in spiral_lengths must be integers"
    assert os.path.exists(template_path), f"Template mesh file {template_path} does not exist"
    assert os.path.exists(root_dir), f'Root dir {root_dir}, doesn\'t exists'
    from bsa.spiralnet.mesh_sampling import generate_transform_matrices
    import pickle


    ds_factors = [1/x for x in pools]
    # generate/load transform matrices
    transform_fp = os.path.join(root_dir, 'spiral_indices.pkl')
    if not os.path.exists(transform_fp):
        print('Generating transform matrices...')
        from psbody.mesh import Mesh
        mesh = Mesh(filename=template_path)
        _, A, D, U, F, V = generate_transform_matrices(
            mesh, ds_factors)
        tmp = {
            'vertices': V,
            'face': F,
            'adj': A,
            'down_transform': D,
            'up_transform': U
        }

        with open(transform_fp, 'wb') as fp:
            pickle.dump(tmp, fp)
        print('Done!')
        print('Transform matrices are saved in \'{}\''.format(transform_fp))
    else:
        with open(transform_fp, 'rb') as f:
            tmp = pickle.load(f, encoding='latin1')

    # check lengths pools are coherent with the loaded data
    assert len(tmp['face']) == len(pools) + 1, f"Length of pools must be {len(tmp['face']) - 1}"

    spiral_indices_list = []

    for idx in range(len(tmp['face']) - 1):
        _a = compute_spiral_from_mesh_data(pos=tmp['vertices'][idx], faces=tmp['face'][idx],
                                spiral_length=spiral_lengths[idx],
                                dilation=dilation)
        spiral_indices_list.append(_a)

    down_transform_list = [
       to_sparse(down_transform)
        for down_transform in tmp['down_transform']
    ]
    up_transform_list = [
        to_sparse(up_transform)
        for up_transform in tmp['up_transform']
    ]
    return spiral_indices_list, down_transform_list, up_transform_list
