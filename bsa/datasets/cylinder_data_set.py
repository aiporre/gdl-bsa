from bsa.datasets.faust_data_set import get_file_number
from bsa.config import Config

C = Config()

from torch.utils.data import IterableDataset, Dataset
import torch
import random
import numpy as np
import os

cylinder_labels = {
    "small": 0,
    "medium": 1,
    "large": 2
}


def get_indices_partition(set_type):
    size_0 = C.dataset_config['dataset_type_0_size']
    size_1 = C.dataset_config['dataset_type_1_size']
    size_2 = C.dataset_config['dataset_type_2_size']
    size_3 = C.dataset_config['dataset_type_3_size']
    if set_type == 0:
        # indices = list(range(500)) # used for hyperparameter optimization
        indices = list(range(size_0))
        # indices = list(range(20))
        random.shuffle(indices)
    elif set_type == 1:
        # indices = range(500, 737)
        # indices = range(500, 500+20) # used for hyperparameter optimization
        indices = list(range(size_0, size_0 + size_1))
    elif set_type == 2:
        # indices = range(500, 737)
        # indices = range(500, 500+20) # used for hyperparameter optimization
        indices = list(range(size_0 + size_1, size_0 + size_1 + size_2))
    elif set_type == 3:
        # indices = range(500) # used for hyperparameter optimization
        indices = list(range(size_3))
    else:
        raise RuntimeError(
            f"There is no 'set_type'={set_type}. Choose from: [0: 'train', 1: 'val', 2: 'test', 3: 'all data'].")
    return indices


def cylinders_generator(path_to_zip, set_type=1, only_signal=False, num_vertices=6890, device=None):
    """Generator that yields one preprocessed cylinder example per iteration.

     Parameters
     ----------
     path_to_zip : str
         Path to the .zip file containing the preprocessed cylinder dataset.
     set_type : int, optional
         Dataset split to use:
             0 - "train"
             1 - "validation"
             2 - "test"
             3 - "all data"
         The split follows the one described in:
         [Geodesic Convolutional Neural Networks on Riemannian Manifolds](https://arxiv.org/abs/1501.06297)
     only_signal : bool, optional
         If True, yields only the signal matrices (useful for normalization).
     num_vertices : int, optional
         Number of vertices in the mesh (default: 6890).
     device : optional
         Device to load tensors onto (not used in this function).

     Yields
     ------
     (signal, bc), gt : tuple of torch.Tensor, torch.Tensor
         Tuple containing the signal matrix, barycentric coordinates, and ground truth label.
     signal : torch.Tensor
         If only_signal is True, yields only the signal matrix.
     """
    kernel_size = None
    dataset = np.load(path_to_zip, allow_pickle=True)
    file_names = [os.path.basename(fn) for fn in dataset.files]
    SIGNAL = [file_name for file_name in file_names if file_name.startswith("SIGNAL")]
    BC = [file_name for file_name in file_names if file_name.startswith("BC")]
    GT = [file_name for file_name in file_names if file_name.startswith("GT")]
    SIGNAL.sort(key=get_file_number), BC.sort(key=get_file_number), GT.sort(key=get_file_number)

    indices = get_indices_partition(set_type)

    for idx in indices:
        # Read signal
        signal = torch.tensor(dataset[SIGNAL[idx]], dtype=torch.float32)

        # Read bc + add noise
        bc = torch.tensor(dataset[BC[idx]], dtype=torch.float32)
        if kernel_size is None:
            kernel_size = bc.shape[1:3]

        # if set_type == 0:
        #     noise = np.abs(np.random.normal(size=(num_vertices,) + kernel_size + (3, 2), scale=1e-5))
        #     noise[:, :, :, :, 0] = 0
        #     bc = bc + noise

        # Ground truth: Return the indices of the ones for each row
        gt = torch.tensor(cylinder_labels[GT[idx].split('_')[4]])  # torch.tensor(dataset[GT[idx]], dtype=torch.int64)
        if only_signal:
            yield signal
        else:
            yield (signal, bc), gt


class _CylinderSet(Dataset):
    def __init__(self, path_to_zip, set_type=0, only_signal=False, num_vertices=6890, device=None):
        kernel_size = None
        dataset = np.load(path_to_zip, allow_pickle=True)
        file_names = [os.path.basename(fn) for fn in dataset.files]
        SIGNAL = [file_name for file_name in file_names if file_name.startswith("SIGNAL")]
        BC = [file_name for file_name in file_names if file_name.startswith("BC")]
        GT = [file_name for file_name in file_names if file_name.startswith("GT")]
        SIGNAL.sort(key=get_file_number), BC.sort(key=get_file_number), GT.sort(key=get_file_number)
        indices = get_indices_partition(set_type)

        self.indices = list(indices)
        self.BC = BC
        self.SIGNAL = SIGNAL
        self.GT = GT
        self.dataset = dataset
        self.only_signal = only_signal
        self.device = device
        self.num_vertices = num_vertices
        self.kernel_size = kernel_size
        self.set_type = set_type

    def __len__(self):
        return len(self.indices)

    def get_mesh_files(self):
        return [self.SIGNAL[i].replace("SIGNAL_", "") + ".obj" for i in self.indices]

    def shuffle(self):
        random.shuffle(self.indices)

    def __getitem__(self, idx):
        # Read signal
        idx = self.indices[idx]
        signal = torch.tensor(self.dataset[self.SIGNAL[idx]], dtype=torch.float32)

        # Read bc + add noise
        bc = torch.tensor(self.dataset[self.BC[idx]], dtype=torch.float32)

        if self.kernel_size is None:
            self.kernel_size = bc.shape[1:3]

        if self.set_type == 0:
            noise = np.abs(np.random.normal(size=(self.num_vertices,) + self.kernel_size + (3, 2), scale=1e-5))
            noise[:, :, :, :, 0] = 0
            bc = bc + noise

        # Ground truth: Return the indices of the ones for each row
        gt = torch.tensor(
            cylinder_labels[self.GT[idx].split('_')[4]])  # torch.tensor(dataset[GT[idx]], dtype=torch.int64)

        if self.only_signal:
            return signal
        else:
            return (signal, bc), gt


class CylinderDataset(IterableDataset):
    def __init__(self, path_to_zip, set_type=0, only_signal=False, device=None,
                 num_vertices=6890, **kwargs):
        self.only_signal = only_signal
        self.path_to_zip = path_to_zip
        self.set_type = set_type
        self.only_signal = only_signal
        self.device = device
        self.num_vertices = num_vertices
        self.dataset = cylinders_generator(
            self.path_to_zip, set_type=self.set_type, only_signal=self.only_signal, num_vertices=num_vertices,
            device=self.device
        )
        self.get_item_dataset = _CylinderSet(path_to_zip, set_type, only_signal, num_vertices, device)
        self._map_files_idx()

    def _map_files_idx(self):
        mesh_files = self.get_item_dataset.get_mesh_files()
        self.dict_file_idx = {m: i for m, i in enumerate(mesh_files)}

    def __iter__(self):
        return self.dataset

    def __getitem__(self, item):
        return self.get_item_dataset[item]

    def __len__(self):
        return len(self.get_item_dataset)

    def reset(self):
        self.dataset = cylinders_generator(
            self.path_to_zip, set_type=self.set_type, only_signal=self.only_signal, num_vertices=self.num_vertices,
            device=self.device
        )

    def get_by_file_name(self, mesh_file):
        index_file = self.dict_file_idx(mesh_file)
        print('index_files:', index_file, 'mesh_file:', mesh_file)
        return self.get_item_dataset[index_file]

    def get_mesh_files(self):
        return self.get_item_dataset.get_mesh_files()

    def shuffle(self):
        return self.get_item_dataset.shuffle()
