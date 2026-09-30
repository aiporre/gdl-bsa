import os
import pickle
from random import random, shuffle

import numpy as np
import torch
from torch.utils.data import Dataset, IterableDataset


def get_indices(set_type):
    if set_type == 0:
        indices = list(range(5000))
        # indices = list(range(50))
        shuffle(indices)
    elif set_type == 1:
        indices = range(5000, 8000)
        # indices = range(50, 80)
    elif set_type == 2:
        indices = range(8000, 10000)
        # indices = range(80, 100)
    elif set_type == 3:
        indices = range(0, 10000)
        # indices = range(0, 100)
    else:
        raise RuntimeError(f"There is no 'set_type'={set_type}. Choose from: [0: 'train', 1: 'val', 2: 'test'].")
    return indices


def cifar10_generator_batched(path_images, set_type=1, only_signal=False, device=None, **kwargs):
    # search in path all data batch files
    if set_type == 0:
        files = [f for f in os.listdir(path_images) if f.startswith('data_batch')]
    elif set_type == 1:
        files = [f for f in os.listdir(path_images) if f.startswith('test_batch')]
    elif set_type == 2:
        files = [f for f in os.listdir(path_images) if f.startswith('test_batch')]

    for f in files:
        # read data batch file

        with open(os.path.join(path_images, f), 'rb') as fo:
            dict = pickle.load(fo, encoding='bytes')
        data = dict[b'data']
        labels = dict[b'labels']

        for i in range(len(labels)):
            signal = torch.tensor(data[i], dtype=torch.float32)
            gt = torch.tensor(labels[i], dtype=torch.int64)
            if device:
                if only_signal:
                    yield signal.to(device)
                else:
                    yield (signal.to(device)), gt.to(device)
            else:
                if only_signal:
                    yield signal
                else:
                    yield (signal), gt


def prepocess_cifar10(path_images, set_type=1, only_signal=False, device=None, **kwargs):
    # read and save data in nympy zip file
    # search in path all data batch files
    xx, yy = [], []
    for i, (x, y) in enumerate(cifar10_generator_batched(path_images, set_type, only_signal, device, **kwargs)):
        x = x.numpy()
        y = y.numpy()
        # save as numpy binary file
        xx.append(x)
        yy.append(y)

    # save as numpy binary file
    if set_type == 0:
        np.savez_compressed(os.path.join(path_images, 'cifar10_train.npz'), x=xx, y=yy)
    elif set_type == 1:
        np.savez_compressed(os.path.join(path_images, 'cifar10_test.npz'), x=xx, y=yy)
    elif set_type == 2:
        np.savez_compressed(os.path.join(path_images, 'cifar10_val.npz'), x=xx, y=yy)
    else:
        raise RuntimeError(f"There is no 'set_type'={set_type}. Choose from: [0: 'train', 1: 'val', 2: 'test'].")


# if __name__ == '__main__':
#     images_path = "/path/to/data/cifar10/images/cifar-10-python/cifar-10-batches-py"
#     prepocess_cifar10(images_path, set_type=0)
#     prepocess_cifar10(images_path, set_type=1)
#     prepocess_cifar10(images_path, set_type=2)

def cifar_generator(path_to_zip, set_type=1, only_signal=False, device=None, **kwargs):
    kernel_size = None
    path_to_zip = os.path.join(path_to_zip, "cifar10_train.npz")
    dataset = np.load(path_to_zip, allow_pickle=True)
    indices = get_indices(set_type)

    for idx in indices:
        signal = torch.tensor(dataset['x'][idx], dtype=torch.float32)
        # convert to a 32x32 image rgb image
        signal = signal.view(3, 32, 32)
        gt = torch.tensor(dataset['y'][idx], dtype=torch.int64)
        if only_signal:
            yield signal
        else:
            yield (signal), gt


class _Cifar10Set(Dataset):
    def __init__(self, path_to_zip, set_type=0, only_signal=False, **kwargs):
        kernel_size = None
        path_to_zip = os.path.join(path_to_zip, "cifar10_train.npz")
        self.dataset = np.load(path_to_zip, allow_pickle=True)
        indices = get_indices(set_type)
        self.indices = list(indices)
        self.only_signal = only_signal
        self.kernel_size = kernel_size
        self.set_type = set_type

    def __len__(self):
        return len(self.indices)

    def get_mesh_files(self):
        return ["" for i in self.indices]

    def __getitem__(self, idx):
        # Read signal
        idx = self.indices[idx]
        signal = torch.tensor(self.dataset['x'][idx], dtype=torch.float32)
        # convert to a 32x32 image rgb image
        signal = signal.view(3, 32, 32)
        gt = torch.tensor(self.dataset['y'][idx], dtype=torch.int64)

        if self.only_signal:
            return signal
        else:
            return signal, gt

    def shuffle(self):
        shuffle(self.indices)


class Cifar10Dataset(IterableDataset):
    def __init__(self, path_to_zip, set_type=0, only_signal=False, device=None, **kwargs):
        self.path_to_zip = path_to_zip
        self.set_type = set_type
        self.only_signal = only_signal
        self.device = device
        self.dataset = cifar_generator(path_to_zip, set_type, only_signal, device, **kwargs)
        self.kwargs = kwargs
        self.get_item_dataset = _Cifar10Set(path_to_zip, set_type, only_signal, **kwargs)
        self._map_files_idx()

    def _map_files_idx(self):
        mesh_files = self.get_item_dataset.get_mesh_files()
        self.dict_file_idx = {m: i for m, i in enumerate(mesh_files)}

    def __iter__(self):
        return cifar_generator(self.path_to_zip, self.set_type, self.only_signal, self.device, **self.kwargs)

    # def __iter__(self):
    #     return self.dataset

    def __getitem__(self, item):
        return self.get_item_dataset[item]

    def __len__(self):
        return len(self.get_item_dataset)

    def reset(self):
        self.dataset = cifar_generator(self.path_to_zip, self.set_type, self.only_signal, self.device, **self.kwargs)

    def get_by_file_name(self, file_name):
        index = self.dict_file_idx[file_name]
        print('index_files:', index, 'file_name:', file_name)
        return self.dataset[index]

    def get_mesh_files(self):
        raise NotImplementedError

    def shuffle(self):
        self.get_item_dataset.shuffle()
