from bsa.datasets.constants import subject_id_labels
from bsa.config import Config
C = Config()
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


def process_label_hipp(label):
    if isinstance(label, str) and label.isdigit():
        return int(label)
    elif isinstance(label, int):
        # TODO: maybe we should convert to one-hot encoding
        return label
    elif C.dataset_config['label_name'] == 'age':
        return 1 if label < 30 else 0
    elif C.dataset_config['label_name'] == 'participant_id':
        return subject_id_labels[label]
    elif label in hipp_labels:
        return hipp_labels[label]
    else:
        print('available labels', hipp_labels.keys())
        raise ValueError(f"Expected a digit or a label, but got {label}")

def map_label_to_binary(label: int) -> int:
    # this is used only in the case where we have 1,2 labels. 2 is 0 and 1 to 1
    label_map = {1: 1, 2: 0}
    return label_map[label]

