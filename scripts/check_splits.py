# script to quckly test the dataset
# set agg backend avoinding the need of a display
import matplotlib
matplotlib.use('Agg')
from bsa.config import Config, read_config
import torch
from tqdm import tqdm
from torch.utils.data import DataLoader
import numpy as np
import os
import re
import argparse

parser = argparse.ArgumentParser(description="Check dataset splits for overlaps and statistics")
parser.add_argument('--config', type=str, required=False, default="hippocampus_adni_mv.ini",
                    help='Path to the config file')
parser.add_argument('--use_subid', action='store_true',
                    help='Whether to use sub-IDs for overlap checking')

# _config_file = "hippocampus_adni_small2.ini"
# use_subid = True
args = parser.parse_args()
_config_file = args.config
use_subid = args.use_subid

# _config_file = "hippocampus_adni_mv.ini"
c = read_config(_config_file)
C = Config()
C.set_config(c)
# C.dataset_config['dataset_type_0_size'] = 17324
from bsa.factory import Factory

# create the dataset
factory = Factory(config_file=_config_file)
DSet = factory.create_dataset()
data_dir = C.training['data_dir']
hippocampus_side = C.dataset_config["hippocampus_side"]
model_name = C.descriptors['model']
if model_name == "mvcnn":
    preproces_zip = data_dir
else:
    preproces_zip = data_dir + ".zip"
partitions_dir = data_dir + "_partitions"

device = torch.device("cpu")
dataset = DSet(preproces_zip, device=device, batch_size=3, set_type=0,  shuffle=False, num_workers=0, batch_channel=False)
dataloader = DataLoader(
    dataset,
    batch_size=1,  # batch size of 1 for testing
    shuffle=False,  # no shuffling for testing
    num_workers=10,  # no parallel loading for testing
)
def get_sub_id(s):
    m = re.search(r'(?<=sub-).*?(?=-ses)', s)
    x = m.group(0) if m else None  # -> "ADNI002S0413"
    return x

def get_mean_std_labels(dataset):
    means = []
    stds = []
    # print the dataset shapes
    cnt = 0
    labels = []
    if model_name == "mvcnn":
        for (signal, gt) in tqdm(dataset, desc="Loading dataset", total=len(dataset)):
            means.append(signal.mean().item())
            stds.append(signal.std().item())
            labels.append(gt)
            # print(f"Signal mean : {signal.mean()}, std: {signal.std()},  shape: {signal.shape}")
            # cnt +=1
            # if cnt > 100:
            #     break
            pass
    else:
        for ((signal, bc), gt) in tqdm(dataset, desc="Loading dataset", total=len(dataset)):
            if C.torch_geometric:
                signal = signal.x
            means.append(signal.mean().item())
            stds.append(signal.std().item())
            labels.append(gt.item())
            # print(f"Signal mean : {signal.mean()}, std: {signal.std()},  shape: {signal.shape}")
            # cnt +=1
            # if cnt > 100:
            #     break
            pass

    print(f"Dataset mean: {np.mean(means)}, std: {np.mean(stds)}")
    return np.mean(means), np.mean(stds), labels


#
dataset_0 = DSet(preproces_zip, device=device, num_vertices=3000, set_type=0)
dataset_1 = DSet(preproces_zip, device=device, num_vertices=3000, set_type=1)
dataset_2 = DSet(preproces_zip, device=device, num_vertices=3000, set_type=2)
dataset_3 = DSet(preproces_zip, device=device, num_vertices=3000, set_type=3)
print("Checking dataset splits...")
print('Dataset 0:')
mean_0, std_0, labels_0 = get_mean_std_labels(dataset_0)
print('Dataset 1:')
mean_1, std_1, labels_1 = get_mean_std_labels(dataset_1)
print('Dataset 2:')
mean_2, std_2, labels_2 = get_mean_std_labels(dataset_2)
print('Dataset 3:')
mean_3, std_3, labels_3 = get_mean_std_labels(dataset_3)

# plot histograms of labels for each dataset four plots in one figure
import matplotlib.pyplot as plt
import collections
labels_dict = {
    'Dataset 0': labels_0,
    'Dataset 1': labels_1,
    'Dataset 2': labels_2,
    'Dataset 3': labels_3,
}
num_list = len(labels_dict)
fig, axes = plt.subplots(num_list, 1, figsize = (8, num_list * 4))
if num_list == 1:
    axes = [axes]
for ax, (dname, dlabels) in zip(axes, labels_dict.items()):
    label_counts = collections.Counter(dlabels)
    ax.bar(label_counts.keys(), label_counts.values())
    ax.set_title(f'Label distribution for {dname}')
    ax.set_xlabel('Labels')
    ax.set_ylabel('Count')
plt.tight_layout()
plt.savefig('label_distributions.png')
print("Label distribution plots saved to label_distributions.png")


###
# SECTION II: Analyze the overlaps between datasets partitions
###
# We first get the zips
if model_name == "mvcnn":
    partitions_dirs = [os.path.join(partitions_dir, f) for f in os.listdir(partitions_dir) ]
    partitions_contents = {}
    for d in partitions_dirs:
        pname = os.path.basename(d)
        files = [f for f in os.listdir(d)]
        partitions_contents[pname] = list(set(files))
else:
    partitions_zips = [os.path.join(partitions_dir, f) for f in os.listdir(partitions_dir) if f.endswith('.zip')]
    from zipfile import ZipFile
    partitions_contents = {}
    for pzip in partitions_zips:
        with ZipFile(pzip, 'r') as zip_ref:
            pnamezip = os.path.basename(pzip)
            partitions_contents[pnamezip] = list(set(zip_ref.namelist()))
# get the BC ids from the filenames
def get_id_from_filename(fname, has_bc=False):
    # I take the BC_..._hip
    fname = os.path.basename(fname)
    if has_bc:
        id_part = fname.split("BC_")[1].split("_hip")[0]
    else:
        id_part = fname.split("_hip")[0]
    left_or_right = "L" if "left" in fname else "R"
    return id_part + "_" + left_or_right


BC_partitions_contents = {}
for pzip, contents in partitions_contents.items():
    # get the partition type from the filename
    partition_type = os.path.basename(pzip).split('_')[-1].replace('.zip', '')
    if model_name == "mvcnn":
        bc_contents_files = [get_id_from_filename(x) for x in contents]
    else:
        bc_contents_files = [get_id_from_filename(x, has_bc=True) for x in contents if x.startswith('BC')]
    print('one example contennts: ', contents[0])
    print('one example bc files: ', bc_contents_files[0])
    if hippocampus_side == "both":
        pass
    elif hippocampus_side == "left":
        bc_contents_files = [x for x in bc_contents_files if x.endswith('L')]
    elif hippocampus_side == "right":
        bc_contents_files = [x for x in bc_contents_files if x.endswith('R')]
    else:
        raise ValueError(f"Unknown hippocampus_side {hippocampus_side}")
    print('one bc contents files ', len(bc_contents_files))
    print('one xample ', bc_contents_files[0])
    if use_subid:
        # convert to subid only
        bc_contents_files = [get_sub_id(x) for x in bc_contents_files]
        bc_contents_files = list(set(bc_contents_files))
        print('one bc contents files subid ', len(bc_contents_files))
        print('one xample subid ', bc_contents_files[0])
    contents = bc_contents_files
    BC_partitions_contents[partition_type] = contents
    print('len partitions ', len(contents))


# now check overlaps

for part1 in BC_partitions_contents:
    for part2 in BC_partitions_contents:
        if part1 >= part2:
            continue
        set1 = set(BC_partitions_contents[part1])
        set2 = set(BC_partitions_contents[part2])
        intersection = set1.intersection(set2)
        print(f"Overlap between {part1} and {part2}: {len(intersection)} samples")

# plot venn diagram of the overlaps
import matplotlib.pyplot as plt
from venn import venn
import seaborn as sns
set_dict = { k: set(v) for k, v in BC_partitions_contents.items() }
# Plot 5-way venn
plt.figure(figsize=(8,8))
venn(set_dict)
plt.title("5-way Venn diagram of dictionary keys")
plt.savefig('venn_diagram.png')
plt.show()
print("Done")
