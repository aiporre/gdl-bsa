import torch
from torch_geometric.data import Data

from bsa.clib import edge_to_face_tensors, edge_to_face_arrays
# wrapper for edge_to_face function
class EdgeToFace:

    def __init__(self, use_tensors=True):
        self.use_tensors = True
        if use_tensors:
            self._T = edge_to_face_tensors.edge_to_face_tensors
        else:
            self._T = edge_to_face_arrays.edge_to_face_arrays

    def __call__(self, data: Data) -> Data:
        """
        Convert edge indices to face indices in a PyTorch Geometric Data object.
        """
        if not hasattr(data, 'edge_index'):
            raise ValueError("Data object must contain 'edge_index'.")
        edge_index = data.edge_index
        num_nodes = data.num_nodes if hasattr(data, 'num_nodes') else edge_index.max().item() + 1
        face = self._T(edge_index, num_nodes)
        if not self.use_tensors:
            data.face = torch.tensor(face, dtype=torch.long).t()
        else:
            data.face = face
        return data
