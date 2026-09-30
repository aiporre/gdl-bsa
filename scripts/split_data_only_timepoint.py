import os
from sklearn.model_selection import GroupKFold
import re
import zipfile
from tqdm import tqdm
import argparse

# -------- Add your get_one_time_point function here --------
def get_file_number(file_name):
    # Adapt this as needed for your filename format
    return os.path.basename(file_name)

def get_one_time_point(indices, files, take_last):
    """
    Remove indices taking only the first or last scan per subject.

    :param indices: list of indices
    :param files: list of file names corresponding to indices
    :param take_last: True for last session, False for first session
    :return: list of selected indices
    """

    def extract_session(input_string):
        match = re.search(r"-M(\d+)_", input_string)
        if match:
            return int(match.group(1))
        else:
            return 0
    subject_files_multiple_sessions = {}
    for idx in indices:
        value = get_file_number(files[idx])
        if "-M" in value:
            subject_name = value.split("SIGNAL_")[1].split("-ses")[0]
            session = int(extract_session(value))
        else:
           raise ValueError(f"No session info found in file name: {value}")
        if subject_name not in subject_files_multiple_sessions:
            subject_files_multiple_sessions[subject_name] = []
        subject_files_multiple_sessions[subject_name].append((session, idx))
    # Select first or last session
    if take_last:
        selected_indices = [sorted(sessions, key=lambda x: x[0])[-1][1] for sessions in subject_files_multiple_sessions.values()]
    else:
        selected_indices = [sorted(sessions, key=lambda x: x[0])[0][1] for sessions in subject_files_multiple_sessions.values()]
    return selected_indices
# ----------------------------------------------------------

parser = argparse.ArgumentParser(description="Split data in groups")
parser.add_argument("--zip_file", type=str, required=True, help="Path to the zip file")
parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
args = parser.parse_args()
print('args', args)

zip_file = args.zip_file
output_dir = args.output_dir
output_partitions_dir = os.path.join(output_dir, os.path.basename(zip_file).replace(".zip", "") + "_partitions")
os.makedirs(output_partitions_dir, exist_ok=True)

tmp = os.path.join(output_dir, "tmp")
os.makedirs(tmp, exist_ok=True)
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

pattern = re.compile(r"S\d+")
def get_subject_id(file_name):
    match = pattern.search(file_name)
    if match:
        return match.group(0)
    else:
        raise ValueError(f"No subject ID found in file name: {file_name}")

all_files = [f for f in os.listdir(tmp)]
BC = [f for f in all_files if f.startswith("BC")]
SIGNAL = [f for f in all_files if f.startswith("SIGNAL")]
GT = [f for f in all_files if f.startswith("GT")]
BC.sort()
SIGNAL.sort()
GT.sort()
all_file_tripplets = []
for bc, signal, gt in zip(BC, SIGNAL, GT):
    all_file_tripplets.append([os.path.join(tmp, bc), os.path.join(tmp, signal), os.path.join(tmp, gt)])

# -------- Filter to one time point per subject --------
indices = list(range(len(all_file_tripplets)))
signal_files = [triplet[1] for triplet in all_file_tripplets]  # Use SIGNAL filenames
selected_indices = get_one_time_point(indices, signal_files, take_last=False)  # False for first session, True for last
all_file_tripplets = [all_file_tripplets[i] for i in selected_indices]
# -----------------------------------------------------
# suffle the tripplets with seed 42
import random
random.seed(42)
random.shuffle(all_file_tripplets)
sub_ids = []
for _tripplet in all_file_tripplets:
    bc = _tripplet[0]
    f = os.path.basename(bc)
    sub_ids.append(get_subject_id(f))
print('Found subject ids:', set(sub_ids))
print('Total tripplets:', len(all_file_tripplets))
print('Total length of sub ids:', len(sub_ids))

split_engine = GroupKFold(n_splits=5)
folds = {}
for fold, (train_idx, test_idx) in enumerate(split_engine.split(all_file_tripplets, groups=sub_ids), start=1):
    test_triplets = [all_file_tripplets[i] for i in test_idx]
    print(f"\nFold {fold}")
    folds[fold] = [item for triplet in test_triplets for item in triplet]
    print('Test triplets:', len(test_triplets))
    for triplet in test_triplets[:1]:
        print(triplet)

def process_fold(fold, files):
    fname_input_dir = os.path.basename(zip_file).replace('.zip', '')
    fold_file = os.path.join(output_partitions_dir, f"partition_{fold}")
    os.makedirs(os.path.dirname(fold_file), exist_ok=True)
    with open(fold_file + ".txt", 'w') as f:
        for file in files:
            f.write(file + "\n")
    with zipfile.ZipFile(fold_file + ".zip", 'w') as zipf:
        for file in tqdm(files, desc=f"Zipping fold [{fold}] files"):
            arcname = os.path.relpath(file, tmp)
            zipf.write(file, arcname)
    print(f"Fold {fold} saved to {fold_file}.zip")

for fold, files in folds.items():
    process_fold(fold, files)