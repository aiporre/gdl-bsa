# Simplified script to create a list of subject IDs for partitions
# TODO: Renamed from create_list_of_subject_id_for_partitions.py -> create_subject_list.py

import os
from pathlib import Path
import argparse

from bsa.config import Config, read_config
import torch

parser = argparse.ArgumentParser(
    description="Create a list of subject IDs for partitions (create_subject_list.py)."
)
parser.add_argument("--config_file", type=str, required=True, help="Path to the configuration file.")
parser.add_argument("--output_file", type=str, default="./scripts/output.txt", help="Output file path for subject list.")
parser.add_argument("--batch_size", type=int, default=100, help="Batch size for processing subjects.")
args = parser.parse_args()

CONFIG_FILE = args.config_file
BATCH_SIZE = args.batch_size
OUTPUT_FILE = args.output_file

config = read_config(CONFIG_FILE)
C = Config()
C.set_config(config)

# Resolve paths and device
data_dir = C.training.get("data_dir")
PATH_MESHES = Path(C.dataset_config.get("registration_path", ""))
print("Loaded configuration:", C)
preproces_zip = Path(str(data_dir) + ".zip")
device = torch.device("cpu")

# import dataset class late to avoid expensive imports when module is imported
from bsa.datasets.hipp_data_set import HippDataset as DSet

# Instantiate datasets for train (set_type=0) and test/pred (set_type=2)
# Use batch_size=0 to obtain dataset object without internal batching
try:
    # dataset = DSet(preproces_zip, device=device, batch_size=0, set_type=0, shuffle=False, num_workers=0, batch_channel=False)
    dataset_pred = DSet(preproces_zip, device=device, batch_size=0, set_type=2, shuffle=False, num_workers=0, batch_channel=False)
except Exception as e:
    print("Could not instantiate dataset:", e)
    raise

print("Dictionary of file indices available in dataset (if implemented):")
if hasattr(dataset_pred, 'dict_file_idx'):
    print(dataset_pred.dict_file_idx)
else:
    print("dict_file_idx not available on dataset")

print("Length of dataset:", len(dataset_pred))

# Optionally write a simple list of subject IDs to OUTPUT_FILE
try:
    mesh_files = dataset_pred.get_mesh_files() if hasattr(dataset_pred, 'get_mesh_files') else []
    subj_ids = [mf.replace('SIGNAL_', '').replace('.obj', '') for mf in mesh_files]
    if subj_ids:
        os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
        with open(OUTPUT_FILE, 'w') as f:
            for sid in subj_ids:
                f.write(sid + "\n")
        print(f"Wrote {len(subj_ids)} subject ids to {OUTPUT_FILE}")
    else:
        print("No mesh files found or dataset lacks get_mesh_files().")
except Exception as e:
    print("Could not write subject list:", e)