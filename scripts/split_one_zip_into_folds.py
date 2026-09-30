# this scripts takes one zip file with all the data and splits it into k folds by indices
import zipfile
import os
from sklearn.model_selection import KFold
import argparse
#
# k_folds = 5
# N_type3 = 800
parser = argparse.ArgumentParser(description="Split a zip file into k folds.")
parser.add_argument("zip_file", type=str, help="Path to the input zip file.")
parser.add_argument("output_dir", type=str, help="Directory to save the output fold files.")
parser.add_argument("--k_folds", type=int, default=5, help="Number of folds to create.")
parser.add_argument("--N_type3", type=int, default=800, help="Number of samples for type 3.")
args = parser.parse_args()
zip_file = args.zip_file
output_dir = args.output_dir
k_folds = args.k_folds
N_type3 = args.N_type3

# get the files in the zip
zip= zipfile.ZipFile(zip_file, "r")
files = zip.namelist()

# filter the SIGNAL from the files
# print we are using SIGNAL as reference
signal_files = [f for f in files if f.startswith("SIGNAL")]
indices = list(range(len(signal_files)))

# create output dir
os.makedirs(output_dir, exist_ok=True)
# create k folds
kf = KFold(n_splits=k_folds, shuffle=True, random_state=42)
for fold, (train_index, test_index) in enumerate(kf.split(indices), start=1):
    _indices = test_index
    print(f"Fold {fold}: {len(_indices)} files")
    # i need the three types 0 for trianing 1 for validation a 2=1 for validation and 3 is a subset of 0
    type_0_indices = train_index
    type_1_indices = test_index
    type_2_indices = test_index
    type_3_indices = train_index[:N_type3] # subset of type
    # make file
    fold_file = os.path.join(output_dir, f"fold_{fold}.txt")
    with open(fold_file, 'w') as f:
        f.write(', '.join(str(idx) for idx in type_0_indices) + '\n')
        f.write(', '.join(str(idx) for idx in type_1_indices) + '\n')
        f.write(', '.join(str(idx) for idx in type_2_indices) + '\n')
        f.write(', '.join(str(idx) for idx in type_3_indices) + '\n')
    print(f"Fold {fold} saved to {fold_file}")


