# code to compute the edge attributes
import numpy as np
import torch
from torch_geometric.utils import to_undirected
from torch_geometric.transforms import FaceToEdge
from bsa.clib.mesh_utils_wrapper import EdgeToFace
import networkx as nx

class PolarCoordinatesTransformer:
    """
    Transformer to compute edge attributes based on the edge index and node features.
    This is a placeholder for the actual implementation.
    Let:

    - **pᵤ**, **pᵥ** = positions of vertices u and v
    - **nᵤ** = unit normal vector at vertex u
    - **rᵤ** = unit referential (reference) direction at vertex u (in tangent plane)
    - **eᵤᵥ** = pᵥ − pᵤ = edge vector from u to v

    ---

    1. Project **eᵤᵥ** onto the tangent plane at u:

        eᵤᵥ^t = eᵤᵥ − ( eᵤᵥ · nᵤ ) nᵤ

    2. Normalize the projected vector:

        tᵤᵥ = eᵤᵥ^t / ‖ eᵤᵥ^t ‖

    3. Compute the signed angle between **rᵤ** and tᵤᵥ in the tangent plane:

        θᵤᵥ = atan2( nᵤ · ( rᵤ × tᵤᵥ ), rᵤ · tᵤᵥ )
    """
    ONE = torch.tensor(1.0, dtype=torch.float32)
    def __init__(self):
        self.face_to_edge = FaceToEdge(remove_faces=False)
        self.edge_to_face = EdgeToFace()

    def __call__(self, data):
        # assert face and vertices
        assert data.face is not None or data.edge_index is not None, "Data must contain either 'face' or 'edge_index'."
        # compute edge indices if not present
        if data.edge_index is None:
            data = self.face_to_edge(data)
        if data.face is None:
            # if face is not present, we can compute it from edge index
            data = self.edge_to_face(data)
            if data.face is None:
                raise ValueError("No faces found in the mesh. Edge indices may not form a valid mesh.")

        # make edge undirected
        data.edge_index = to_undirected(data.edge_index)

        # make a graph
        G = self._mesh_to_graph(data.pos, data.edge_index)
        # compute edge attributes based on polar coordinates
        pseudo = self._compute_mesh_edge_attr(data.pos, data.face, data.edge_index, G)
        # save pseudo in att
        data.edge_attr = pseudo
        return data

    def _mesh_to_graph(self, pos, edge_index):
        G = nx.Graph()
        edges = edge_index.t().tolist()
        for u, v in edges:
            lenght = torch.norm(pos[u] - pos[v]).item()
            G.add_edge(u, v, weight=lenght)
        return G

    def _compute_mesh_edge_attr(self, pos, face, edge_index, G):
        """
        Compute edge attributes based on polar coordinates.
        """
        normals = self._compute_normals(pos, face)
        referential_directions = self._compute_referential_directions(normals)
        rho_list, theta_list = [], []
        for i, (u, v) in enumerate(edge_index.t().tolist()):
            # compute  the geodesic distance
            rho = nx.shortest_path_length(G,
                                          source=u,
                                          target=v,
                                          weight='weight')
            rho_list.append(rho)
            # compute the angle
            e_uv = pos[v] - pos[u]  # edge vector from u to v
            normal_u = normals[u]
            ref_u = referential_directions[u]
            e_uv_tangent = e_uv - torch.dot(e_uv, normal_u) * normal_u
            # note the ange
            norm_tangente = torch.norm(e_uv_tangent)
            if norm_tangente < 1e-7:
                # i tehe ange is close to zero means that the face is degenerate
                # make zeors
                e_uv_tangent = torch.zeros_like(e_uv)
            else:
                e_uv_tangent = e_uv_tangent / norm_tangente
            theta = self._compute_angles(ref_u, e_uv_tangent, normal_u)
            theta_list.append(theta)
            # # Get the positions of the nodes
            # pos_u = pos[u]
            # pos_v = pos[v]
            # # Compute the polar coordinates
            # normal_u = normals[u]
            # reg_u = referential_directions[u]
            # e_uv = pos_v - pos_u # same as monti et.al 2017
            # # i need sthe projection of tthis onthe TpM
            # e_uv_tangent = e_uv - torch.dot(e_uv, normal_u) * normal_u
            # # note the ange
            # norm_tangente = torch.norm(e_uv_tangent)
            # if norm_tangente < 1e-7:
            #     # i tehe ange is close to zero means that the face is degenerate
            #     # make zeors
            #     e_uv_tangent = torch.zeros_like(e_uv)
            # else:
            #     e_uv_tangent = e_uv_tangent / norm_tangente
            # # compute the angle between the tangent and the referential direction
            # angle_uv = self._compute_angles(reg_u, e_uv_tangent, normal_u)
            # # finally the distance
            # dist_uv = torch.norm(e_uv)
            # pseudo_coords.append([angle_uv, dist_uv])

        return torch.stack([
            torch.tensor(rho_list, dtype=pos.dtype, device=pos.device),
            torch.tensor(theta_list, dtype=pos.dtype, device=pos.device)
        ], dim=1)

    def _compute_angles(self, ref, vect, normal):
        ref = ref / (ref.norm() + 1e-7)  # normalize
        vec = vect / (vect.norm() + 1e-7)  # normalize
        dot_p = torch.dot(ref, vec)
        determinant = torch.dot(normal, torch.linalg.cross(ref, vec))
        angle = torch.atan2(determinant, dot_p)
        return angle


    def _compute_normals(self, pos, face):
        """
        Compute normals for the mesh faces.
        """
        N = pos.shape[0]
        normals = torch.zeros((N, 3), dtype=pos.dtype, device=pos.device)
        tris = pos[face]
        face_normals = torch.linalg.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        # computeh norm
        face_normals = face_normals / (face_normals.norm(dim=1, keepdim=True) + 1e-7) # add numerical   stability
        # for each face sort the normals
        for i, f in enumerate(face):
            for v in f:
                normals[v] += face_normals[i]
        # again normaliztion
        normals = normals / (normals.norm(dim=1, keepdim=True) + 1e-7)
        return normals

    def _compute_referential_directions(self, normals):
        """
        Compute referential directions based on the normals.
        """
        refs = torch.zeros_like(normals)
        for i, n in enumerate(normals):
            # create the 1, 0, 0 direction
            v = torch.tensor([1.0, 0.0, 0.0], dtype=n.dtype, device=n.device)
            #check the allighment is almost the same
            if np.isclose(torch.dot(n,v).item(), 1.0, atol=0.05):
                v = torch.tensor([0.0, 1.0, 0.0], dtype=n.dtype, device=n.device)
            # compute the cross product to get the referential direction
            r = torch.linalg.cross(n, v)
            r = r / (r.norm() + 1e-7)  # normalize
            refs[i] = r
        return refs


# # this is a nasty test on main
# if __name__ == "__main__":
#     # crate dummy mesh with 10 vertices wiht corresponding faces
#     pos = torch.tensor([
#         [0, 0, 0],
#         [1, 0, 0],
#         [1, 1, 0],
#         [0, 1, 0]
#     ], dtype=torch.float32).t()
#     face = torch.tensor([
#         [0, 1, 2],
#         [0, 2, 3]
#     ], dtype=torch.int64).t()
#     # create data TG
#     from torch_geometric.data import Data
#     data = Data(pos=pos, face=face)
#     # test now ;)
#     transformer = PolarCoordinatesTransformer()
#     data = transformer(data)
#     print(data.edge_attr)




