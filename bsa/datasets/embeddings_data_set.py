from torch.utils.data import IterableDataset, Dataset
from torchvision.io import read_image
import torch
import random
import numpy as np
import os


def get_file_number(file_name):
    """Extracts the file number contained in the file name

    Parameters
    ----------
    file_name: str
        The file name

    Returns
    -------
    int:
        The file number contained in the file name
    """
    # file_name.split(".")[0] -> Without file ending
    for elem in file_name.split(".")[0].split("_"):
        if elem.isdigit():
            return int(elem)
    raise RuntimeError(f"Filename '{file_name}' has no digit.")


def get_indices_partition(set_type, length):
    # makes partitions of the data set based on length
    # 0: 50 percent of the data first half
    if set_type == 0:
        return range(int(length / 2))
    # 1: 50 percent of the data second half
    elif set_type == 1:
        return range(int(length / 2), length)
    # 2: 100 percent of the data
    elif set_type == 2:
        return range(length)
    else:
        raise ValueError(f"Expected 0, 1 or 2, but got {set_type}")


class _EmbeddingsDataset(Dataset):
    def __init__(self, embeddings, labels):
        self.embeddings = embeddings
        self.labels = labels

    def __len__(self):
        return len(self.embeddings)

    def __getitem__(self, idx):
        y = self.labels[idx]
        # if shape is not 1 squeeze it
        if len(y.shape) > 1:
            y = y.squeeze()
        return self.embeddings[idx].flatten(), y


def get_dataset(path_to_zip):
    # search for two file embeddings.npy and labels.npy
    files = os.listdir(path_to_zip)
    assert "embeddings.npy" in files, f"embeddings.npy not found in {path_to_zip}"
    assert "labels.npy" in files, f"labels.npy not found in {path_to_zip}"
    embeddings = np.load(os.path.join(path_to_zip, "embeddings.npy"))
    labels = np.load(os.path.join(path_to_zip, "labels.npy"))
    return _EmbeddingsDataset(embeddings, labels)


def embedding_generator(path_to_zip, set_type=1, only_signal=False, *args, **kwargs):
    """
    Generator for the dataset.
    :param path_to_zip: numpy archive with the dataset
    :param set_type: type of the set to generate
    :param only_signal: if only the signal should be returned
    :return:
        Generator
    """
    dataset = get_dataset(path_to_zip)
    indices = get_indices_partition(set_type, len(dataset))

    for idx in indices:
        # Read signal
        signal, gt = dataset[idx]
        signal = torch.tensor(signal, dtype=torch.float32)
        gt = torch.tensor(gt, dtype=torch.int64)
        if only_signal:
            yield signal
        else:
            yield signal, gt


class _EmbeddingSet(Dataset):
    def __init__(self, path_to_zip, set_type=0, only_signal=False, *args, **kwargs):
        self.dataset = get_dataset(path_to_zip)
        indices = get_indices_partition(set_type, len(self.dataset))
        self.indices = list(indices)
        self.only_signal = only_signal
        self.set_type = set_type

    def get_mesh_files(self):
        return [str(i) for i in self.indices]

    def shuffle(self):
        """"
        Shuffles the indices of the dataset.
        """
        random.shuffle(self.indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        # Read signal
        idx = self.indices[idx]
        signal, gt = self.dataset[idx]
        signal = torch.tensor(signal, dtype=torch.float32)
        gt = torch.tensor(gt, dtype=torch.int64)
        if self.only_signal:
            return signal
        else:
            return signal, gt


class EmbeddingDataset(IterableDataset):
    def __init__(self, path_to_zip, set_type=0, only_signal=False, *args, **kwargs):
        self.only_signal = only_signal
        self.path_to_zip = path_to_zip
        self.set_type = set_type
        self.only_signal = only_signal
        self.dataset = embedding_generator(
            self.path_to_zip, set_type=self.set_type, only_signal=self.only_signal)
        self.get_item_dataset = _EmbeddingSet(path_to_zip, set_type, only_signal, *args, **kwargs)
        self.args = args
        self.kwargs = kwargs

    def __iter__(self):
        return self.dataset

    def __getitem__(self, item):
        return self.get_item_dataset[item]

    def __len__(self):
        return len(self.get_item_dataset)

    def reset(self):
        self.dataset = embedding_generator(
            self.path_to_zip, set_type=self.set_type, only_signal=self.only_signal,
            *self.args, **self.kwargs
        )

    def shuffle(self):
        self.get_item_dataset.shuffle()

    def get_by_file_name(self, mesh_file):
        raise NotImplementedError("get by file name method is not implemented for this dataset.")

    def get_mesh_files(self):
        raise NotImplementedError("get mesh files method is not implemented for this dataset.")
