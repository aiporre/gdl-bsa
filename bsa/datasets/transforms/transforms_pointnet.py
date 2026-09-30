import torch
from torch_geometric.data import Data
from torch_geometric.transforms import NormalizeScale, RandomScale, RandomTranslate, RandomRotate, RandomFlip, \
    BaseTransform


def subset_coo_adj_t(adj_t, idx):
    """Subset a COO adjacency matrix based on the given indices."""
    row, col, _ = adj_t.coo()
    mask = torch.isin(row, idx) & torch.isin(col, idx)
    return adj_t[mask]


class PointNetTransform:
    def __init__(self, num_points, normalize=True, random_scale=False,
                 random_translate=False, random_rotate=False, random_flip=False):
        self.num_points = num_points
        self.transforms = []
        if normalize:
            self.transforms.append(NormalizeScale())
        if random_scale:
            self.transforms.append(RandomScale())
        if random_translate:
            self.transforms.append(RandomTranslate())
        if random_rotate:
            self.transforms.append(RandomRotate())
        if random_flip:
            self.transforms.append(RandomFlip())

    def __call__(self, data):
        # resample the point cloud to the
        if data.num_nodes < self.num_points:
            print('Warning: Data has fewer points than num_points. Resampling will not be performed.')
        elif data.num_nodes == self.num_points:
            pass
        else:
            # Sample points uniformly from the mesh faces
            sample_points_transform = SamplePoints(num=self.num_points)
            data = sample_points_transform(data)
        # Apply each transform in sequence
        for t in self.transforms:
            data = t(data)
        return data


class SamplePoints(BaseTransform):
    r"""Uniformly samples a fixed number of points on the mesh faces according
    to their face area (functional name: :obj:`sample_points`).

    Args:
        num (int): The number of points to sample.
        remove_faces (bool, optional): If set to :obj:`False`, the face tensor
            will not be removed. (default: :obj:`True`)
        include_normals (bool, optional): If set to :obj:`True`, then compute
            normals for each sampled point. (default: :obj:`False`)
    """

    def __init__(
            self,
            num: int,
    ):
        self.num = num

    def forward(self, data: Data) -> Data:
        assert data.pos is not None, "Data must contain 'pos' attribute for point positions."
        assert data.batch is None, "Batching is not supported for this transform."
        # implement te furthest point sampling
        pos = data.pos
        assert pos.size(1) == 3
        if pos.size(0) < self.num:
            raise ValueError(f"Number of points {pos.size(0)} is less than the required {self.num}.")
        N, D = pos.shape
        centroids = torch.zeros(self.num, D, dtype=pos.dtype, device=pos.device)
        sampled_indices = []
        distances = torch.ones(N, dtype=pos.dtype, device=pos.device) * 1e10
        farthest = torch.randint(0, N, (1,))
        for i in range(self.num):
            sampled_indices.append(int(farthest.item()))
            centroids[i] = pos[farthest]
            dist = torch.norm(pos - centroids[i], dim=1)
            distances = torch.minimum(distances, dist)
            farthest = torch.argmax(distances)
        data.pos = centroids
        data.num_points = self.num
        # apply this to the x
        if hasattr(data, 'x') and data.x is not None:
            data.x = data.x[sampled_indices]
        # apply this to the edge_index
        if hasattr(data, 'edge_index') and data.edge_index is not None:
            if hasattr(data, 'adj_t') and data.adj_t is not None:
                data.adj_t = subset_coo_adj_t(data.adj_t, sampled_indices)
            else:
                data.edge_index = data.edge_index[:, sampled_indices]
        if hasattr(data, 'y') and data.y is not None:
            data.y = data.y[sampled_indices]

        return data

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}({self.num})'


if __name__ == '__main__':
    # test the SamplePoints transform
    from torch_geometric.data import Data

    pos = torch.rand((100, 3))
    data = Data(pos=pos)
    transform = SamplePoints(num=50)
    transformed_data = transform(data)
    print(transformed_data.pos.shape)  # should be (50, 3)
