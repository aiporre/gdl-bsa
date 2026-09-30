import os
from sklearn.model_selection import GroupKFold
import re
import zipfile
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor
import argparse

parser = argparse.ArgumentParser(description="Split data in groups")
parser.add_argument("--zip_file", type=str, required=True, help="Path to the zip file")
parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
args = parser.parse_args()
print('args', args)

zip_file = args.zip_file
output_dir = args.output_dir
output_partitions_dir = os.path.join(output_dir, os.path.basename(zip_file).replace(".zip", "") + "_partitions")
os.makedirs(output_partitions_dir, exist_ok=True)

# decompres file
tmp = os.path.join(output_dir, "tmp")
os.makedirs(tmp, exist_ok=True)
# unzip the file if not already unzipped
if not os.path.exists(tmp) or len(os.listdir(tmp)) == 0:
    print('Extracting zip file...')
    with zipfile.ZipFile(zip_file, 'r') as zip_ref:
        total_files = len(zip_ref.namelist())
        for i, file in enumerate(zip_ref.namelist(), start=1):
            print(f"Extracting ({i / total_files * 100:.2f}%): {file}")
            zip_ref.extract(file, tmp)
else:
    print('Zip file already extracted.')
print('Extraction completed to:', tmp)
# funcito to get the suject id
pattern = re.compile(r"S\d+")
def get_subject_id(file_name):
    match = pattern.search(file_name)
    if match:
        return match.group(0)
    else:
        raise ValueError(f"No subject ID found in file name: {file_name}")

# find all files in the directory
all_files = [ f for f in os.listdir(tmp)]
# form triplet BC, SIGNAL and GT
all_file_tripplets = []
BC = [f for f in all_files if f.startswith("BC")]
SIGNAL = [f for f in all_files if f.startswith("SIGNAL")]
GT = [f for f in all_files if f.startswith("GT")]
# sort by name
def get_name(filename):
    return filename[filename.find("_")+1:]
SIGNAL.sort()
BC.sort()
GT.sort()

def align_as_triplets(_SIGNAL, _BC, _GT, get_file_number_fcn):
    # get numbers
    print('get_file_number_Fcn', get_file_number_fcn)
    print('Aligning SIGNAL, BC, GT files as triplets')
    signal_dict = {get_file_number_fcn(f):f for f in _SIGNAL}
    bc_dict = {get_file_number_fcn(f):f for f in _BC}
    gt_dict = {get_file_number_fcn(f):f for f in _GT}
    print('orignal lengths SIGNAL, BC, GT:', len(_SIGNAL), len(_BC), len(_GT))
    # find common numbers
    signal_numbers = list(signal_dict.keys())
    bc_numbers = list(bc_dict.keys())
    gt_numbers = list(gt_dict.keys())

    common_numbers = set(signal_numbers) & set(bc_numbers) & set(gt_numbers)
    SIGNAL_aligned, BC_aligned, GT_aligned = [], [], []
    print('Aligning files, found common numbers:', len(common_numbers))
    for num in common_numbers:
        SIGNAL_aligned.append(signal_dict[num])
        BC_aligned.append(bc_dict[num])
        GT_aligned.append(gt_dict[num])

    print('new aligned lengths SIGNAL, BC, GT:', len(SIGNAL_aligned), len(BC_aligned), len(GT_aligned))
    return SIGNAL_aligned, BC_aligned, GT_aligned

SIGNAL, BC, GT = align_as_triplets(SIGNAL, BC, GT, get_file_number_fcn=get_name)

# assert that the lengths are the same
assert len(BC) == len(SIGNAL) == len(GT), "The number of BC, SIGNAL and GT files must be the same"

for bc, signal, gt in zip(BC, SIGNAL, GT):
    # append now the tmp
    all_file_tripplets.append( [os.path.join(tmp, bc), os.path.join(tmp, signal), os.path.join(tmp, gt)] )
sub_ids = []
for _tripplet in all_file_tripplets:
    bc = _tripplet[0]
    f = os.path.basename(bc)
    sub_ids.append(get_subject_id(f))
print('Found subject ids:', set(sub_ids))
print('Total tripplets:', len(all_file_tripplets))
print('Total leng fo sub ids:', len(sub_ids))
# we use the sklearn to split the data
try:
    split_engine = GroupKFold(n_splits=5 , shuffle=True, random_state=42)
except TypeError:
    split_engine = GroupKFold(n_splits=5)
    split_engine.shuffle = True
    split_engine.random_state = 42


folds = {}
print('Total files:', len(all_files))
for fold, (train_idx, test_idx) in enumerate(split_engine.split(all_file_tripplets, groups=sub_ids), start=1):
    test_triplets = [all_file_tripplets[i] for i in test_idx]
    print(f"\nFold {fold}")
    folds[fold] = [item for triplet in test_triplets for item in triplet]
    print('Test triplets:', len(test_triplets))
    for triplet in test_triplets:
        print(triplet)
        break

# save the folds
def process_fold(fold, files):
    fname_input_dir = os.path.basename(zip_file).replace('.zip', '')
    fold_file = os.path.join(output_partitions_dir, f"partition_{fold}")
    # make sure the directory exists
    os.makedirs(os.path.dirname(fold_file), exist_ok=True)
    # save the files in the fold file.txt first
    with open(fold_file + ".txt", 'w') as f:
        for file in files:
            f.write(file + "\n")
    # now zip the files
    with zipfile.ZipFile(fold_file + ".zip", 'w') as zipf:
        for file in tqdm(files, desc=f"Zipping fold [{fold}] files"):
            arcname = os.path.relpath(file, tmp)
            zipf.write(file, arcname)
    print(f"Fold {fold} saved to {fold_file}.zip")

for fold, files in folds.items():
    process_fold(fold, files)
