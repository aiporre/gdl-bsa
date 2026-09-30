import io

from bsa.datasets.faust_data_set import get_file_number
from bsa.config import Config

C = Config()

from torch.utils.data import Dataset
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


class _CylinderSet(Dataset):
    def __init__(self, path_to_zip, set_type=0, only_signal=False, num_vertices=6890, device=None, transform=None):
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
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def get_mesh_files(self):
        return [self.SIGNAL[i].replace("SIGNAL_", "") + ".obj" for i in self.indices]

    def shuffle(self):
        random.shuffle(self.indices)

    def __getitem__(self, idx):
        # Read signal
        idx = self.indices[idx]  # replace with the index in the indices list
        if idx >= len(self.dataset):
            raise IndexError(f"Index {idx} is out of bounds for dataset with length {len(self.dataset)}")
        with io.BytesIO(self.dataset[self.SIGNAL[idx]]) as buffer:
            signal = torch.load(buffer)
            # fix x it is an array not a tensor
            if C.dataset_config['features'].lower() == 'coords':
                signal.x = torch.tensor(signal.pos, dtype=torch.float32)
            elif C.dataset_config['features'].lower() == 'none':
                # make ones dummy
                signal.x = torch.ones((signal.pos.shape[0], 1), dtype=torch.float32)
            else:
                signal.x = torch.tensor(signal.x, dtype=torch.float32)
            signal.pos = torch.tensor(signal.pos, dtype=torch.float32)
        # apply transform if provided
        if self.transform is not None:
            signal = self.transform(signal)

        with io.BytesIO(self.dataset[self.BC[idx]]) as buffer:
            bc = torch.load(buffer)

        # TODO: introduce noise if flag is set
        # Ground truth: Return the indices of the ones for each row
        gt = torch.tensor(
            cylinder_labels[self.GT[idx].split('_')[4]])  # torch.tensor(dataset[GT[idx]], dtype=torch.int64)

        if self.only_signal:
            return signal
        else:
            return (signal, bc), gt


class CylinderDataset(Dataset):
    def __init__(self, path_to_zip, set_type=0, only_signal=False, device=None,
                 num_vertices=6890, **kwargs):
        self.only_signal = only_signal
        self.path_to_zip = path_to_zip
        self.set_type = set_type
        self.only_signal = only_signal
        self.device = device
        self.num_vertices = num_vertices
        transform = kwargs.get('transform', None)
        self.get_item_dataset = _CylinderSet(path_to_zip, set_type, only_signal, num_vertices, device,
                                             transform=transform)
        self._map_files_idx()

    def _map_files_idx(self):
        mesh_files = self.get_item_dataset.get_mesh_files()
        self.dict_file_idx = {m: i for m, i in enumerate(mesh_files)}

    def __getitem__(self, item):
        return self.get_item_dataset[item]

    def __len__(self):
        return len(self.get_item_dataset)

    def reset(self):
        pass

    def get_by_file_name(self, mesh_file):
        index_file = self.dict_file_idx(mesh_file)
        print('index_files:', index_file, 'mesh_file:', mesh_file)
        return self.get_item_dataset[index_file]

    def get_mesh_files(self):
        return self.get_item_dataset.get_mesh_files()

    def shuffle(self):
        return self.get_item_dataset.shuffle()
