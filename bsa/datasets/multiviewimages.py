import os

import torch
from torch.utils.data import Dataset

from bsa.config import Config

C = Config()
import random
from torchvision.io import read_image
from bsa.datasets.utils import process_label_hipp as process_label, map_label_to_binary
from bsa.datasets.labels_data import get_participants_data, get_file_number, filter_indices_by_label

# there are 10 poses for each of the 10 subjects
hipp_labels = {
    'CN': 0,
    'AD': 1,
    'MCI': 2,
    'LMCI': 2,
    'EMCI': 2,
    'SMC': 0,
    'F': 0,
    'M': 1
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


class MVImagesDataset(Dataset):
    def __init__(self, root_dir, set_type=0, transform=None, *args, **kwargs):
        self.root_dir = root_dir
        self.set_type = set_type
        self.transform = transform
        which_partition = {
            0: 0,
            1: 1,
            2: 2,
            3: 0
        }
        if C.dataset_config['use_partitions']:
            partitions_indices = C.dataset_config['partitions_split'][which_partition[set_type]]
            partitions_dirs = ["partition_" + str(i + 1) for i in partitions_indices]
            root_partitions = os.path.join(os.path.dirname(root_dir), os.path.basename(root_dir) + "_partitions")

            partitions_dirs = [os.path.join(root_partitions, p) for p in partitions_dirs]
            dirs = {}
            for p in partitions_dirs:
                for dir_name in os.listdir(p):
                    file_number = get_file_number(dir_name)
                    if os.path.isdir(os.path.join(root_dir, dir_name)):
                        dirs[file_number] = os.path.join(root_dir, dir_name)
            # get indices of the dirs
            size_0 = C.dataset_config['dataset_type_0_size']
            size_1 = C.dataset_config['dataset_type_1_size']
            size_2 = C.dataset_config['dataset_type_2_size']
            size_3 = C.dataset_config['dataset_type_3_size']
            indices = list(range(len(dirs)))
            if set_type == 0:
                indices = indices[:size_0]
                random.shuffle(indices)
            elif set_type == 1:
                indices = indices[:size_1]  # fix cropping, all the data would be equatl is all the seed experiemnts
            elif set_type == 2:
                indices = indices[:size_2]
            elif set_type == 3:
                indices = indices[:size_3]
            else:
                raise ValueError('set_type must be 0 or 1 or 2 or 3')
        else:
            # search dir in root_dir
            dirs = {}
            for dir_name in os.listdir(root_dir):
                file_number = get_file_number(dir_name)
                if os.path.isdir(os.path.join(root_dir, dir_name)):
                    dirs[file_number] = os.path.join(root_dir, dir_name)
            # get of dir indices like the names of othe original mesh files inside there are images
            indices = get_indices_partition(set_type)
        # get of dir indices like the names of othe original mesh files inside there are images
        _dirs_keys = list(dirs.keys())
        _dirs_keys.sort()
        # TODO: IMPLEMENT HERE THE SPLIT BY PARTICIONS!!! ALSO her the filter left and filter code :)

        filter_code = C.dataset_config['filter_code']
        participants_data = get_participants_data()
        label_name = C.dataset_config['label_name']

        indices = filter_indices_by_label(indices, _dirs_keys, participants_data, label_name,
                                          filter_code=filter_code, process_label_fcn=process_label,
                                          get_file_number_fcn=lambda x: x)

        # filter hippocapuse side

        if C.dataset_config['hippocampus_side'] == 'both':
            pass
        elif C.dataset_config['hippocampus_side'] == 'left':
            indices = [i for i in indices if _dirs_keys[i].endswith('_left')]
        elif C.dataset_config['hippocampus_side'] == 'right':
            indices = [i for i in indices if _dirs_keys[i].endswith('_right')]
        else:
            raise ValueError(
                f"Expected 'hippocampus_side' to be 'left', 'right' or 'both', but got {C.dataset_config['hippocampus_side']}")
        # filter dir_keys based on indices
        dirs_keys = [_dirs_keys[i] for i in indices]
        self.indices = dirs_keys
        # select only those dirs that are in indices
        self.dirs = {k: dirs[k] for k in dirs_keys}
        # filter dirs based on indices
        self.dirs_and_fnames = {i: [] for i in self.dirs.keys()}
        for i, dir_path in self.dirs.items():
            for file_name in os.listdir(dir_path):
                if file_name.endswith('.png') or file_name.endswith('.jpg'):
                    self.dirs_and_fnames[i].append(os.path.join(dir_path, file_name))
        # this is code for hippocampus dataset later TODO: move it to an implementation of this class
        self.participants_data = participants_data
        self.label_name = label_name

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        idx = self.indices[idx]
        img_paths = self.dirs_and_fnames[idx]
        signals = []

        for img_path in img_paths:
            signal = read_image(img_path).float() / 255.0
            if self.transform:
                signal = self.transform(signal)
            signals.append(signal)
        # remove odd indices
        # indices_odd = [i for i in range(len(signals)) if i % 2 == 1]
        # signal = torch.stack(signals[indices_odd], dim=0)
        signal = torch.stack(signals, dim=0)
        # extract the label from file name
        img_path = img_paths[0]
        file_name = os.path.basename(img_path)
        label = self.get_label(file_name)
        return signal, label

    def reset(self):
        pass

    def shuffle(self):
        # suffle indices
        random.shuffle(self.indices)

    def get_label(self, file_name):
        file_number = get_file_number(file_name) # TODO: this can be a bug, but the next line fixes it. _M is removeing everying, but the file number is actually the sub-ADNI002S0295_M006, sabe for both sides!
        if "_M" in file_number:
            # remove _M from the label
            file_number = file_number.split("_M")[0]
        label = self.participants_data.loc[file_number][self.label_name]
        label = process_label(label)
        if C.dataset_config["map_label_to_binary"]:
            label = map_label_to_binary(label)
        return label
