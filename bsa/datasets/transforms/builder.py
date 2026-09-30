from bsa.config import Config

C = Config()


# pointnet transforms

def pointnet_transform():
    """Returns a PointNet transform that normalizes the input data."""
    from bsa.datasets.transforms.transforms_pointnet import PointNetTransform
    return PointNetTransform(
        num_points=C.descriptors['num_vertices'],
        normalize='normalize' in C.dataset_config['transforms'],
        random_scale='random_scale' in C.dataset_config['transforms'],
        random_translate='random_translate' in C.dataset_config['transforms'],
        random_rotate='random_rotate' in C.dataset_config['transforms'],
        random_flip='random_flip' in C.dataset_config['transforms']
    )
