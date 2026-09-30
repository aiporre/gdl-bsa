import os
import numpy as np
import torch
from torch.utils.data import Dataset, IterableDataset
from torchvision import datasets, transforms


def preprocess_mnist(path_images, set_type=0):
    transform = transforms.Compose([transforms.ToTensor()])
    if set_type == 0:
        dataset = datasets.MNIST(root=path_images, train=True, download=True, transform=transform)
        np.savez_compressed(os.path.join(path_images, 'mnist_train.npz'), x=dataset.data.numpy(),
                            y=dataset.targets.numpy())
    elif set_type == 1:
        dataset = datasets.MNIST(root=path_images, train=False, download=True, transform=transform)
        np.savez_compressed(os.path.join(path_images, 'mnist_test.npz'), x=dataset.data.numpy(),
                            y=dataset.targets.numpy())
    else:
        raise RuntimeError(f"There is no 'set_type'={set_type}. Choose from: [0: 'train', 1: 'test'].")


def load_data(path_to_zip, set_type):
    if set_type == 0:
        dataset = datasets.MNIST(
            'mnist',
            transform=transforms.Compose([transforms.ToTensor()]),
            train=True,
            download=True,
        )
        indices = np.arange(len(dataset.data))
    elif set_type == 1:
        dataset = datasets.MNIST(
            'mnist',
            transform=transforms.Compose([transforms.ToTensor()]),
            train=False,
            download=True,
        )
        indices = np.arange(len(dataset.data))
    elif set_type == 2:
        dataset = datasets.MNIST(
            'mnist',
            transform=transforms.Compose([transforms.ToTensor()]),
            train=False,
            download=True,
        )
        indices = np.arange(len(dataset.data))
    elif set_type == 3:
        dataset_1 = datasets.MNIST(
            'mnist',
            transform=transforms.Compose([transforms.ToTensor()]),
            train=True,
            download=True,
        )
        dataset_2 = datasets.MNIST(
            'mnist',
            transform=transforms.Compose([transforms.ToTensor()]),
            train=False,
            download=True,
        )
        dataset = torch.utils.data.ConcatDataset([dataset_1, dataset_2])
        indices = np.arange(len(dataset))
    else:
        raise RuntimeError(f"There is no 'set_type'={set_type}. Choose from: [0: 'train', 1: 'test'].")
    # indices = np.arange(len(dataset['x']))
    if set_type == 0:
        np.random.shuffle(indices)
    return dataset, indices


def mnist_generator(path_to_zip, set_type=0, only_signal=False, device=None, **kwargs):
    dataset, indices = load_data(path_to_zip, set_type)
    # TODO: make this a service from one class not a function
    in_shape = kwargs["in_shape"] if "in_shape" in kwargs.keys() else None
    for idx in indices:
        signal, gt = dataset[idx]
        gt = torch.tensor(gt, dtype=torch.int64)
        # signal = torch.tensor(dataset[idx][0], dtype=torch.float32).unsqueeze(0) / 255.0
        # TODO: mode to a transformer functions attach tot rhe defintion s of the models in mode,=py file.
        if in_shape is None:
            signal = signal.flatten()
        else:
            # check if the shape is correct
            if signal.shape != in_shape:
                if signal.shape[0] < in_shape[0] and signal.shape[0] == 1:
                    # duplicate the channes
                    signal = signal.repeat(in_shape[0], 1, 1)
                elif signal.shape[0] < in_shape[0] and signal.shape[0] != 1:
                    # duplicate the first channel until the number of channels is correct
                    signal_one_channel = signal[0, :, :]
                    repetitions = in_shape[0] - signal.shape[0]
                    signal = torch.cat([signal] + [signal_one_channel for i in range(repetitions)], dim=0)
                elif signal.shape[0] > in_shape[0]:
                    # reduce the number of channels
                    signal = signal[:in_shape[0], :, :]
                else:
                    raise RuntimeError(
                        f"Signal shape is not correct. Expected: {in_shape}, got: {signal.shape} cannot repair this case")
                # now check the image dimensionts
                if signal.shape[1:] != in_shape[1:]:
                    # resize the image
                    signal = torch.nn.functional.interpolate(signal.unsqueeze(0), size=in_shape[1:], mode='bilinear',
                                                             align_corners=True).squeeze(0)
                assert signal.shape == in_shape, f"Signal reshaping failed. Expected: {in_shape}, got: {signal.shape}"
        # gt = torch.tensor(dataset[idx][1], dtype=torch.int64)
        if only_signal:
            yield signal
        else:
            yield (signal), gt


class _MNISTSet(Dataset):
    def __init__(self, path_to_zip, set_type=0, only_signal=False, *args, **kwargs):
        dataset, indices, = load_data(path_to_zip, set_type)
        self.dataset = dataset
        self.indices = indices
        self.only_signal = only_signal
        self.in_shape = kwargs["in_shape"] if "in_shape" in kwargs.keys() else None

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        idx = self.indices[idx]
        signal, gt = self.dataset[idx]
        gt = torch.tensor(gt, dtype=torch.int64)
        if self.in_shape is None:
            signal = signal.flatten()
        if self.only_signal:
            return signal
        else:
            return signal, gt

    def shuffle(self):
        np.random.shuffle(self.indices)

    def get_filenames(self):
        # todo: this is a dummy function
        return ["" for i in self.indices]


class MNISTDataset(IterableDataset):
    def __init__(self, path_to_zip, set_type=0, only_signal=False, device=None, *args, **kwargs):
        self.path_to_zip = path_to_zip
        self.set_type = set_type
        self.only_signal = only_signal
        self.device = device
        self.dataset = mnist_generator(path_to_zip, set_type, only_signal, device, **kwargs)
        self.get_item_dataset = _MNISTSet(path_to_zip, set_type, only_signal, **kwargs)
        self._map_files_idx()
        self.kwargs = kwargs

    def _map_files_idx(self):
        mesh_files = self.get_item_dataset.get_filenames()
        self.dict_file_idx = {m: i for m, i in enumerate(mesh_files)}

    def __iter__(self):
        return mnist_generator(self.path_to_zip, self.set_type, self.only_signal, self.device, **self.kwargs)

    def __getitem__(self, item):
        return self.get_item_dataset[item]

    def __len__(self):
        return len(self.get_item_dataset)

    def reset(self):
        self.dataset = mnist_generator(self.path_to_zip, self.set_type, self.only_signal, self.device, **self.kwargs)

    def get_by_file_name(self, file_name):
        index = self.dict_file_idx[file_name]
        print('index_files:', index, 'file_name:', file_name)
        return self.dataset[index]

    def get_mesh_files(self):
        raise NotImplementedError

    def shuffle(self):
        self.get_item_dataset.shuffle()


if __name__ == "__main__":
    # preprocess mnist data
    path_images = "./path/to/data_mnist"
    preprocess_mnist(path_images, set_type=0)
    preprocess_mnist(path_images, set_type=1)
    # create a dataset
    dataset = MNISTDataset(path_images, set_type=0)
    # ptrint shape of fist element and plot one output
    print(dataset[0][0].shape)
    import matplotlib.pyplot as plt

    plt.imshow(dataset[0][0].squeeze().numpy())
    plt.show()
