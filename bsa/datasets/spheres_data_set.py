# from geoconv_examples.mpi_faust.data.preprocess_faust import get_file_number

from torch.utils.data import IterableDataset, Dataset
from torchvision.io import read_image
import torch
import random
import numpy as np
import os

from bsa.datasets.labels_data import get_participants_data, get_file_number
from bsa.config import Config

C = Config()


def get_file_number_age_dataset(file_name):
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
    if '-' in file_name:
        import re
        text = file_name.split(".")[0]
        elements = re.split("_|-", text)
    else:
        elements = file_name.split(".")[0].split("_")

    for elem in elements:
        elem = elem.strip()
        if elem.isdigit():
            return int(elem)
    raise RuntimeError(f"Filename '{file_name}' has no digit.")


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
    if C.dataset_config['dataset_name'] == 'hippocampus_age':
        return get_file_number_age_dataset(file_name)
    else:
        return get_file_number(file_name)


# there are 10 poses for each of the 10 subjects
hipp_labels = {
    'CN': 0,
    'AD': 1,
    'MCI': 2,
    'F': 0,
    'M': 1
}


def get_indices_partition(set_type):
    if set_type == 0:
        indices = list(range(72))
        random.shuffle(indices)
    elif set_type == 1:
        indices = range(0, 72)
    elif set_type == 2:
        indices = range(0, 72)
    elif set_type == 3:
        indices = range(0, 72)
    else:
        raise RuntimeError(
            f"There is no 'set_type'={set_type}. Choose from: [0: 'train', 1: 'val', 2: 'test', 3: 'all data'].")
    return indices


def process_label(label):
    if isinstance(label, str) and label.isdigit():
        return int(label)
    elif isinstance(label, int):
        # TODO: maybe we should convert to one-hot encoding
        return label
    elif C.dataset_config['label_name'] == 'age':
        return 1 if label < 30 else 0
    elif label in hipp_labels:
        return hipp_labels[label]
    else:
        print('available labels', hipp_labels.keys())
        raise ValueError(f"Expected a digit or a label, but got {label}")


def sphere_generator(path_to_zip, set_type=1, only_signal=False, num_vertices=1000, device=None):
    """Reads one element of preprocessed hipp-geoconv_examples into memory per 'next'-call.

    Parameters
    ----------
    path_to_zip: str
        The path to the .zip-file that contains the preprocessed hipp data set
    set_type: int
        This integer has to be either:
            - 0 -> "train"
            - 1 -> "validation"
            - 2 -> "test"
        Depending on the choice, the training-, validation or testing data set will be returned. The split is equal to
        the one given in:
        > [Geodesic Convolutional Neural Networks on Riemannian Manifolds](https://arxiv.org/abs/1501.06297)
        > Jonathan Masci and Davide Boscaini et al.
    only_signal: bool
        Return only the signal matrices. Helpful for keras.Normalization(axis=-1).adapt(data)

    Returns
    -------
    generator:
        A generator yielding the preprocessed data. I.e. the signal defined on the vertices, the barycentric coordinates
        and the ground truth correspondences.
    """
    kernel_size = None
    dataset = np.load(path_to_zip, allow_pickle=True)
    file_names = [os.path.basename(fn) for fn in dataset.files]
    SIGNAL = [file_name for file_name in file_names if file_name.startswith("SIGNAL")]
    BC = [file_name for file_name in file_names if file_name.startswith("BC")]
    GT = [file_name for file_name in file_names if file_name.startswith("GT")]
    # LABEL = [file_name for file_name in file_names if file_name.startswith("LABEL")]
    SIGNAL.sort(key=get_file_number), BC.sort(key=get_file_number), GT.sort(key=get_file_number)
    print('len(SIGNAL)', len(SIGNAL), len(BC), len(GT))
    indices = get_indices_partition(set_type)
    participants_dict = get_participants_data()
    label_name = C.dataset_config['label_name']

    # filter the indices that end _hip_left
    # indices = [i for i in indices if SIGNAL[i].endswith('_hip_left')]
    # print('-------> SIGNAL', SIGNAL)
    print('-------> indices', indices, 'len', len(indices))

    for idx in indices:
        # Read signal
        signal = torch.tensor(dataset[SIGNAL[idx]], dtype=torch.float32)

        # Read bc + add noise
        bc = torch.tensor(dataset[BC[idx]], dtype=torch.float32)
        if kernel_size is None:
            kernel_size = bc.shape[1:3]

        if set_type == 0:
            noise = np.abs(np.random.normal(size=(num_vertices,) + kernel_size + (3, 2), scale=1e-5))
            noise[:, :, :, :, 0] = 0
            bc = bc + noise
        value = get_file_number(BC[idx])
        # label = participants_dict[value]['age']
        label = participants_dict.loc[value][label_name]
        label = process_label(label)

        # print('geting value', value, ' with label ', label)
        # Ground truth: Return the indices of the ones for each row
        gt = torch.tensor(
            label, dtype=torch.int32)  # torch.tensor(dataset[GT[idx]], dtype=torch.int64)
        # gt = torh.tensor(dataset[GT[idx]], dtype=torch.int64)

        if only_signal:
            yield signal
        else:
            yield (signal, bc), gt


def sphere_generator_images(path_to_images, set_type=1, only_signal=False, num_vertices=6890, device=None,
                            transform=None, batch_channel=True):
    kernel_size = None
    # search for png files in the path to images
    file_names = [f for f in os.listdir(path_to_images) if f.endswith('.png')]
    file_names.sort(key=get_file_number)
    print('called generator')

    indices = get_indices_partition(set_type)

    for idx in indices:
        # Read image
        signal = read_image(os.path.join(path_to_images, file_names[idx]))
        signal = signal.max() - signal
        label = get_file_number(file_names[idx]) % 10
        if batch_channel:
            # add batch dimension
            signal = signal.unsqueeze(0)
            label = torch.tensor([label], dtype=torch.int64)
        else:
            label = torch.tensor(label, dtype=torch.int64)

        if transform is not None:
            signal = transform(signal)
        yield signal, label


class _SphereSetImages(Dataset):
    def __init__(self, path_to_images, set_type=0, device=None, transform=None, batch_channel=True, num_vertices=6890,
                 **kwargs):
        kernel_size = None
        # search for png files in the path to images
        file_names = [f for f in os.listdir(path_to_images) if f.endswith('.png')]
        file_names.sort(key=get_file_number)
        indices = get_indices_partition(set_type)
        self.batch_channel = batch_channel

        self.indices = list(indices)
        self.file_names = file_names
        self.path_to_images = path_to_images
        self.set_type = set_type
        self.device = device
        self.transform = transform

    def shuffle(self):
        """"
        Shuffles the indices of the dataset.
        """
        random.shuffle(self.indices)

    def get_mesh_files(self):
        return [self.file_names[i] for i in self.indices]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        idx = self.indices[idx]
        signal = read_image(os.path.join(self.path_to_images, self.file_names[idx]))
        label = get_file_number(self.file_names[idx]) % 10
        if self.batch_channel:
            # add batch dimension
            signal = signal.unsqueeze(0)
            label = torch.tensor([label], dtype=torch.int64)
        else:
            label = torch.tensor(label, dtype=torch.int64)
        if self.transform is not None:
            signal = self.transform(signal)
        return signal, label


class _SphereSet(Dataset):
    def __init__(self, path_to_zip, set_type=0, only_signal=False, num_vertices=6890, device=None):
        kernel_size = None
        dataset = np.load(path_to_zip, allow_pickle=True)
        file_names = [os.path.basename(fn) for fn in dataset.files]
        SIGNAL = [file_name for file_name in file_names if file_name.startswith("SIGNAL")]
        BC = [file_name for file_name in file_names if file_name.startswith("BC")]
        GT = [file_name for file_name in file_names if file_name.startswith("GT")]
        SIGNAL.sort(key=get_file_number), BC.sort(key=get_file_number), GT.sort(key=get_file_number)
        participants_dict = get_participants_data()
        label_name = C.dataset_config['label_name']

        indices = get_indices_partition(set_type)

        # indices = [i for i in indices if SIGNAL[i].endswith('_hip_left')]
        print('DASET CLASS -------> SIGNAL', SIGNAL)
        print('DATST CLAS -------> indices', indices, 'len', len(indices))

        self.indices = list(indices)
        # DEV: there is possibility to reduce the number of items the list BC, Signal,...etc cuz the indexing is not correct
        # alternative is define a list of values and ouput only the correct values running over the indices allways
        self.BC = BC
        self.SIGNAL = SIGNAL
        self.GT = GT
        self.label_name = label_name
        self.participants_dict = participants_dict
        self.dataset = dataset
        self.only_signal = only_signal
        self.device = device
        self.num_vertices = num_vertices
        self.kernel_size = kernel_size
        self.set_type = set_type

    def get_mesh_files(self):
        return [self.SIGNAL[i].replace("SIGNAL_", "") + ".obj" for i in self.indices]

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
        value = get_file_number(self.BC[idx])
        # label = participants_dict[value]['age']
        label = self.participants_dict.loc[value][self.label_name]
        label = process_label(label)

        # print('geting value', value, ' with label ', label)
        # Ground truth: Return the indices of the ones for each row
        gt = torch.tensor(
            label, dtype=torch.int32)  # torch.tensor(dataset[GT[idx]], dtype=torch.int64)

        # value = self.GT[idx].split('_')[3]
        # if value.isdigit():
        #     value = int(value)
        #     value = value % 10
        # else:
        #     raise ValueError(f"Expected a digit, but got {value}")
        # gt = torch.tensor(
        #     value, dtype=torch.int64)  # torch.tensor(dataset[GT[idx]], dtype=torch.int64)

        if self.only_signal:
            return signal
        else:
            return (signal, bc), gt


class SphereDataset(IterableDataset):
    def __init__(self, path_to_zip, set_type=0, only_signal=False, device=None,
                 num_vertices=6890, **kwargs):
        self.only_signal = only_signal
        self.path_to_zip = path_to_zip
        self.set_type = set_type
        self.only_signal = only_signal
        self.device = device
        self.num_vertices = num_vertices
        self.dataset = sphere_generator(
            self.path_to_zip, set_type=self.set_type, only_signal=self.only_signal, num_vertices=num_vertices,
            device=self.device
        )
        self.get_item_dataset = _SphereSet(path_to_zip, set_type, only_signal, num_vertices, device)
        self.data_zip = np.load(path_to_zip, allow_pickle=True)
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
        self.dataset = sphere_generator(
            self.path_to_zip, set_type=self.set_type, only_signal=self.only_signal, num_vertices=self.num_vertices,
            device=self.device
        )

    def shuffle(self):
        self.get_item_dataset.shuffle()

    def get_by_file_name(self, mesh_file):
        index_file = self.dict_file_idx[mesh_file]
        return self.get_item_dataset[index_file]

    def get_mesh_files(self):
        return self.get_item_dataset.get_mesh_files()


class SphereImagesDataset(IterableDataset):
    def __init__(self, path_to_images, set_type=0, device=None, transform=None, batch_channel=True, num_vertices=6890,
                 **kwargs):
        self.path_to_images = path_to_images
        self.set_type = set_type
        self.device = device
        self.batch_channel = batch_channel
        self.transform = transform
        self.dataset = sphere_generator_images(
            self.path_to_images, set_type=self.set_type, device=self.device, transform=transform,
            batch_channel=batch_channel
        )
        self.get_item_dataset = _SphereSetImages(path_to_images, set_type, device, transform=transform,
                                                 batch_channel=batch_channel)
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
        self.dataset = sphere_generator_images(
            self.path_to_images, set_type=self.set_type, device=self.device, transform=self.transform,
            batch_channel=self.batch_channel
        )

    def shuffle(self):
        self.get_item_dataset.shuffle()

    def get_by_file_name(self, mesh_file):
        index_file = self.dict_file_idx[mesh_file]
        return self.get_item_dataset[index_file]

    def get_mesh_files(self):
        return self.get_item_dataset.get_mesh_files()
