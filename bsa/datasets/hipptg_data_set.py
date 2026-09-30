# from geoconv_examples.mpi_faust.data.preprocess_faust import get_file_number

from torch.utils.data import IterableDataset, Dataset
from torchvision.io import read_image
import torch
import random
import numpy as np
import os
import io

from bsa.datasets.labels_data import get_participants_data, get_file_number, get_one_time_point
from bsa.config import Config
from bsa.datasets.labels_data import filter_indices_by_label
from bsa.datasets.utils import process_label_hipp as process_label, map_label_to_binary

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
    # TODO: This is really hacky, I need to handle the get_file_number function better, inject from factory from config
    if C.dataset_config['dataset_name'] == 'hippocampus_age':
        return get_file_number_age_dataset(file_name)
    else:
        from bsa.datasets.labels_data import get_file_number as gfn
        return gfn(file_name)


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

def get_fold_indices(fold_number, set_type):
    # read the indices for the fold file
    fold_filepath = os.path.join(C.training["data_dir"] + "_folds", "fold_" + str(fold_number)+".txt")
    # this is file with indices, the set type 0 is train, 1 is val, type 3 is the small set of train. Test is not used
    # but I will just reuse the val for this.
    # the file has 3 lines, each line has the indices for the set type
    indices= []
    with open(fold_filepath, 'r') as f:
        lines = f.readlines()
        for line in lines:
            line = line.strip()
            if line:
                indices.append([int(i) for i in line.split(",")])
    if len(indices) != 4:
        raise ValueError(f"Expected 4 lines in the indices file, but got {len(indices)}. Check the file format")
    size_0 = C.dataset_config['dataset_type_0_size']
    size_1 = C.dataset_config['dataset_type_1_size']
    size_2 = C.dataset_config['dataset_type_2_size']
    size_3 = C.dataset_config['dataset_type_3_size']
    if set_type == 0:
        indices = indices[0]
        random.shuffle(indices)
        indices = indices[:size_0]
    elif set_type == 1:
        indices = indices[1]
        indices = indices[:size_1]
    elif set_type == 2:
        indices = indices[1]
        indices = indices[:size_2]
    elif set_type == 3:
        indices = indices[2]
        indices = indices[:size_3]
    else:
        raise ValueError(f"set_type must be 0, 1, 2 or 3, but got {set_type}")
    return indices


class _HippSetImages(Dataset):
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
        # standardize x
        if C.dataset_config['standardize_x']:
            signal = (signal - signal.mean()) / signal.std()

        if self.transform is not None:
            signal = self.transform(signal)
        return signal, label

class NpyDataset:
    def __init__(self, partitions_paths):
        self.datasets = []
        for zip_path in partitions_paths:
            dataset = np.load(zip_path, allow_pickle=True)
            self.datasets.append(dataset)
        self.files = []
        self.file_map_to_dataset = {}
        for i, dataset in enumerate(self.datasets):
            self.files.extend(dataset.files)
            for f in dataset.files:
                self.file_map_to_dataset[f] = i

        # unique_starts = set([f.split('_')[0]  for f in self.files])
        id_files = {}
        for f in self.files:
            start = f.split('_')[0]
            if start not in id_files:
                id_files[start] = []
            id_files[start].append(f)
        self.files_by_id = id_files
    def __getitem__(self, file_name):
        dataset_index = self.file_map_to_dataset[file_name]
        dataset = self.datasets[dataset_index]
        return dataset[file_name]
    def __len__(self):
        return max([len(f) for j, f in self.files_by_id.items()])
def align_files(SIGNAL, BC, GT):
    def remove_initial_part(fname, inital_part):
        return fname.replace(inital_part, '', 1)
    # create a set of file numbers for each list
    signal_numbers = {remove_initial_part(f, "SIGNAL_"): f for f in SIGNAL}
    bc_numbers = {remove_initial_part(f, "BC_"): f for f in BC}
    gt_numbers = {remove_initial_part(f, "GT_"): f for f in GT}
    # find the intersection of file numbers
    common_numbers = set(signal_numbers.keys()) & set(bc_numbers.keys()) & set(gt_numbers.keys())
    # create new lists with aligned files
    SIGNAL_aligned = [signal_numbers[n] for n in sorted(common_numbers)]
    BC_aligned = [bc_numbers[n] for n in sorted(common_numbers)]
    GT_aligned = [gt_numbers[n] for n in sorted(common_numbers)]
    # report aligment if was needed
    if len(SIGNAL_aligned) < len(SIGNAL) or len(BC_aligned) < len(BC) or len(GT_aligned) < len(GT):
        print(f"Aligned files: SIGNAL from {len(SIGNAL)} to {len(SIGNAL_aligned)}, BC from {len(BC)} to {len(BC_aligned)}, GT from {len(GT)} to {len(GT_aligned)}")
    return SIGNAL_aligned, BC_aligned, GT_aligned


def get_files(path_to_zip, set_type):
    if C.dataset_config['use_partitions']:
        partitions_paths = []
        if set_type == 0 or set_type == 3:
            # this a training set composed by partitions
            partition_split = C.dataset_config['partitions_split'][0]
        elif set_type == 1:
            partition_split = C.dataset_config['partitions_split'][1]
        elif set_type == 2:
            partition_split = C.dataset_config['partitions_split'][2]
        else:
            raise ValueError(f"set_type must be 0 or 1 or 2, but got {set_type}")
        all_partitions_dir = os.path.join(os.path.dirname(path_to_zip), os.path.basename(path_to_zip).replace('.zip', '')+"_partitions")
        for p in partition_split:
            pp = C.dataset_config["partitions_dirs"][p]
            partitions_paths.append(os.path.join(all_partitions_dir, pp))

        dataset = NpyDataset(partitions_paths)
        file_names = [os.path.basename(fn) for fn in dataset.files]

        SIGNAL = [file_name for file_name in file_names if file_name.startswith("SIGNAL")]
        BC = [file_name for file_name in file_names if file_name.startswith("BC") or file_name.startswith("COORDS")]
        GT = [file_name for file_name in file_names if file_name.startswith("GT")]

        # check the length are the same
        assert len(SIGNAL) == len(BC) == len(GT), "The number of SIGNAL, BC and GT files must be the same"
        if len(GT) == 0:
            # TODO: this for spheres? hack!
            GT = BC
        SIGNAL.sort(key=get_file_number), BC.sort(key=get_file_number), GT.sort(key=get_file_number)
        participants_dict = get_participants_data()
        label_name = C.dataset_config['label_name']
        # TODO: I need to use the get_indices_partition to get the correct indices
        # for now I will just use all the data as it is given by the partitions
        # indices = list(range(len(dataset)))
        # indices = get_indices_partition(set_type)

        size_0 = C.dataset_config['dataset_type_0_size']
        size_1 = C.dataset_config['dataset_type_1_size']
        size_2 = C.dataset_config['dataset_type_2_size']
        size_3 = C.dataset_config['dataset_type_3_size']
        indices = list(range(len(dataset)))
        if set_type == 0:
            indices = indices[:size_0]
            random.shuffle(indices)
        elif set_type == 1:
            indices = indices[:size_1] # fix cropping, all the data would be equatl is all the seed experiemnts
        elif set_type == 2:
            indices = indices[:size_2]
        elif set_type == 3:
            indices = indices[:size_3]

        filter_code = C.dataset_config['filter_code']

        # indices = filter_indices_by_label(indices, SIGNAL, participants_dict, label_name, filter_code=filter_code)
        

        indices = filter_indices_by_label(indices, SIGNAL, participants_dict, label_name,
                                          filter_code=filter_code, process_label_fcn=process_label,
                                          get_file_number_fcn=get_file_number)
        # get one time point
        if C.dataset_config['only_timepoint']:
            print('reducing to one time point from: ', len(indices))
            indices = get_one_time_point(indices, SIGNAL, take_last=True)
            print('to : ', len(indices))

        # get one time point
        if C.dataset_config['only_timepoint']:
            print('reducing to one time point from: ', len(indices))
            indices = get_one_time_point(indices, SIGNAL, take_last=True)
            print('to : ', len(indices))
        if C.dataset_config['hippocampus_side'] == 'both':
            pass
        elif C.dataset_config['hippocampus_side'] == 'left':
            indices = [i for i in indices if SIGNAL[i].endswith('_hip_left.pt')]
        elif C.dataset_config['hippocampus_side'] == 'right':
            indices = [i for i in indices if SIGNAL[i].endswith('_hip_right.pt')]
        else:
            raise ValueError(
                f"Expected 'hippocampus_side' to be 'left', 'right' or 'both', but got {C.dataset_config['hippocampus_side']}")
    else:
        dataset = np.load(path_to_zip, allow_pickle=True)
        file_names = [os.path.basename(fn) for fn in dataset.files]
        SIGNAL = [file_name for file_name in file_names if file_name.startswith("SIGNAL")]
        BC = [file_name for file_name in file_names if file_name.startswith("BC") or file_name.startswith("COORDS")]
        GT = [file_name for file_name in file_names if file_name.startswith("GT")]
        # aligh lists
        SIGNAL, BC, GT = align_files(SIGNAL, BC, GT)
        # check the length are the same
        assert len(SIGNAL) == len(BC) == len(GT), "The number of SIGNAL, BC and GT files must be the same"
        if len(GT) == 0:
            # TODO: this for spheres? hack!
            GT = BC
        SIGNAL.sort(key=get_file_number), BC.sort(key=get_file_number), GT.sort(key=get_file_number)
        participants_dict = get_participants_data()
        label_name = C.dataset_config['label_name']
        if C.dataset_config['use_folds']:
            fold_number = C.dataset_config['fold_number']
            indices = get_fold_indices(fold_number, set_type)
        else:
            indices = get_indices_partition(set_type)

        filter_code = C.dataset_config['filter_code']
        # indices = filter_indices_by_label(indices, SIGNAL, participants_dict, label_name, filter_code=filter_code)

        indices = filter_indices_by_label(indices, SIGNAL, participants_dict, label_name,
                                          filter_code=filter_code, process_label_fcn=process_label,
                                          get_file_number_fcn=get_file_number)
        # get one time point
        if C.dataset_config['only_timepoint']:
            print('reducing to one time point from: ', len(indices))
            indices = get_one_time_point(indices, SIGNAL, take_last=True)
            print('to : ', len(indices))

        # get one time point
        if C.dataset_config['only_timepoint']:
            print('reducing to one time point from: ', len(indices))
            indices = get_one_time_point(indices, SIGNAL, take_last=True)
            print('to : ', len(indices))
        if C.dataset_config['hippocampus_side'] == 'both':
            pass
        elif C.dataset_config['hippocampus_side'] == 'left':
            indices = [i for i in indices if SIGNAL[i].endswith('_hip_left.pt')]
        elif C.dataset_config['hippocampus_side'] == 'right':
            indices = [i for i in indices if SIGNAL[i].endswith('_hip_right.pt')]
        else:
            raise ValueError(
                f"Expected 'hippocampus_side' to be 'left', 'right' or 'both', but got {C.dataset_config['hippocampus_side']}")

    if len(indices) == 0:
        # REPORT ERROR with len of indices, BC, SIGNAL, GT, dataset, label_name, participants_dict
        print(f"Error: len(indices) == 0")
        print(f"len(BC) = {len(BC)}")
        print(f"len(SIGNAL) = {len(SIGNAL)}")
        print(f"len(GT) = {len(GT)}")
        print(f"len(dataset) = {len(dataset)}")
        print(f"label_name = {label_name}")
        print(f"participants_dict shape = {participants_dict.shape}")
        raise ValueError("No indices found for the given set_type and filter_code. Please check your configuration.")


    return BC, GT, SIGNAL, dataset, indices, label_name, participants_dict


class _HippSet(Dataset):
    def __init__(self, path_to_zip, set_type=0, only_signal=False, num_vertices=6890, device=None, transform=None, features='coords',**kwargs):
        kernel_size = None
        BC, GT, SIGNAL, dataset, indices, label_name, participants_dict = get_files(path_to_zip, set_type)

        # print('DASET CLASS -------> SIGNAL', SIGNAL)
        # print('DATST CLAS -------> indices', indices, 'len', len(indices))

        self.indices = list(indices)
        # DEV: there is possibility to reduce the number of items the list BC, Signal,...etc cuz the indexing is not correct
        # alternative is define a list of values and ouput only the correct values running over the indices allways
        self.BC = BC
        self.SIGNAL = SIGNAL
        self.GT = GT
        self.label_name = label_name
        self.participants_dict = participants_dict
        self._dataset = dataset
        self.only_signal = only_signal
        self.device = device
        self.num_vertices = num_vertices
        self.kernel_size = kernel_size
        self.set_type = set_type
        self.transform = transform
        self._mesh_files = self.get_mesh_files()
        self.features = features
        self.cnt = 0

    def get_mesh_files(self, with_actual_indices=False):
        if with_actual_indices:
            return [self.SIGNAL[i].replace("SIGNAL_", "").replace(".pt", "") + ".obj" for i in self.indices]
        else:
        #return [self.SIGNAL[i].replace("SIGNAL_", "") + ".obj" for i in self.indices]
            return [s.replace("SIGNAL_", "").replace(".pt", "") + ".obj" for s in self.SIGNAL]

    def shuffle(self):
        """"
        Shuffles the indices of the dataset.
        """
        random.shuffle(self.indices)

    def __len__(self):
        return len(self.indices)

    def subsample(self, n_samples, shuffle=False):
        if n_samples < len(self.indices):
            if shuffle:
                self.indices = random.sample(self.indices, n_samples)
            else:
                self.indices = self.indices[:n_samples]
        else: # if n_samples is greater than the length of the dataset, do nothing
            print('Warning: n_samples is greater than the length of the dataset, Dataset cannot be sub sampled')


    def __getitem__(self, idx):
        # Read signal
        idx = self.indices[idx]  # replace with the index in the indices list
        if idx >= len(self._dataset):
            raise IndexError(f"Index {idx} is out of bounds for dataset with length {len(self.dataset)}")
        with io.BytesIO(self._dataset[self.SIGNAL[idx]]) as buffer:
            signal = torch.load(buffer, weights_only=False)
            # fix x it is an array not a tensor
            if self.features == 'coords':
                if isinstance(signal.pos, torch.Tensor):
                    signal.x = signal.pos.clone().detach()
                else:
                    signal.x = torch.tensor(signal.pos, dtype=torch.float32)
            elif self.features.lower() == 'shot':
                # signal.x = torch.tensor(signal.x, dtype=torch.float32)
                assert hasattr(signal, 'x'), f"Signal does not have attribute 'x' for SHOT features in file {self.SIGNAL[idx]}"
                if isinstance(signal.x, torch.Tensor):
                    signal.x = signal.x.clone().detach()
                else:
                    signal.x = torch.tensor(signal.x, dtype=torch.float32)
            elif self.features == 'pseudo_anatomy':
                # ->
                from bsa.preprocessing.preprocess_utils import compute_pseudo_anatomy_features, align_meshes
                mesh_dir = C.dataset_config['registration_path']
                mesh_fname = os.path.join(mesh_dir, self._mesh_files[idx])
                # -> reference mesh
                ref_mesh_fname = C.descriptors["reference_mesh_path"]
                align_coords = align_meshes(mesh_fname, ref_mesh_fname, get_coords_only=True)
                pseudo_ana_features = compute_pseudo_anatomy_features(align_coords)
                signal.x = torch.tensor(pseudo_ana_features, dtype=torch.float32)
            elif self.features.lower() == 'ones':
                # make ones dummy
                signal.x = torch.ones((signal.pos.shape[0], 1), dtype=torch.float32)
            elif self.features.lower() == 'none':
                signal.x = None
            else:
                raise ValueError(f"Unknown features type: {self.features}, valid options are coords, shot, pseudo_anatomy, ones, none")
            signal.pos = torch.tensor(signal.pos, dtype=torch.float32)
        # apply transform if provided
        if self.transform is not None:
            signal = self.transform(signal)

        # min max x
        if C.dataset_config['standardize_x'] and self.features == 'shot':
            # signal = (signal - signal.mean()) / signal.std()
            signal.x = (signal.x - .014484899783542686) / .040344200778689776
            # signal = (signal - signal.min())/(signal.max() - signal.min())


        with io.BytesIO(self._dataset[self.BC[idx]]) as buffer:
            bc = torch.load(buffer)

        # TODO: introduce noise if flag is set

        value = get_file_number(self.BC[idx])
        value = value.split("_M")[0]

        # label = participants_dict[value]['age']
        label = self.participants_dict.loc[value][self.label_name]
        label = process_label(label)
        if C.dataset_config["map_label_to_binary"]:
            label = map_label_to_binary(label)
        # Ground truth: Return the indices of the ones for each row
        gt = torch.tensor(
            label, dtype=torch.int32)  # torch.tensor(dataset[GT[idx]], dtype=torch.int64)
        if self.only_signal:
            return signal
        else:
            return (signal, bc), gt


class HippDataset(Dataset):
    def __init__(self, path_to_zip, set_type=0, only_signal=False, device=None,
                 num_vertices=6890, **kwargs):
        self.only_signal = only_signal
        self.path_to_zip = path_to_zip
        self.set_type = set_type
        self.only_signal = only_signal
        self.device = device
        self.num_vertices = num_vertices
        # self.dataset = hipp_generator(
        #     self.path_to_zip, set_type=self.set_type, only_signal=self.only_signal, num_vertices=num_vertices,
        #     device=self.device
        # )
        self.transform = kwargs.pop('transform', None)

        self.get_item_dataset = _HippSet(path_to_zip, set_type, only_signal, num_vertices, device,
                                         transform=self.transform, **kwargs)
        # self.data_zip = np.load(path_to_zip, allow_pickle=True)
        self._map_files_idx()

    def _map_files_idx(self):
        mesh_files = self.get_item_dataset.get_mesh_files()
        self.dict_file_idx = {m: i for m, i in enumerate(mesh_files)}

    # def __iter__(self):
    #     return self.dataset

    def __getitem__(self, item):
        return self.get_item_dataset[item]

    def __len__(self):
        return len(self.get_item_dataset)

    def subsample(self, n_samples, shuffle=False):
        self.get_item_dataset.subsample(n_samples, shuffle)

    def reset(self):
        """Reset the dataset to the initial state."""
        pass

    def shuffle(self):
        self.get_item_dataset.shuffle()

    def get_by_file_name(self, mesh_file):
        index_file = self.dict_file_idx[mesh_file]
        return self.get_item_dataset[index_file]

    def get_mesh_files(self, with_actual_indices=False):
        # with actual indices meant that will use the indices filtered by label code and hippocampus side
        return self.get_item_dataset.get_mesh_files(with_actual_indices=with_actual_indices)


#
class HippImagesDataset(IterableDataset):
    def __init__(self, path_to_images, set_type=0, device=None, transform=None, batch_channel=True, **kwargs):
        self.path_to_images = path_to_images
        self.set_type = set_type
        self.device = device
        self.batch_channel = batch_channel
        self.transform = transform
        self.get_item_dataset = _HippSetImages(path_to_images, set_type, device, transform=transform,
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
        pass

    def shuffle(self):
        self.get_item_dataset.shuffle()

    def get_by_file_name(self, mesh_file):
        index_file = self.dict_file_idx[mesh_file]
        return self.get_item_dataset[index_file]

    def get_mesh_files(self):
        return self.get_item_dataset.get_mesh_files()
