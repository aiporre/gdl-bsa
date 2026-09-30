import os

import pandas as pd

from bsa.config import Config, read_config

C = Config()

def get_participants_data() -> pd.DataFrame:
    # search for participants.cvs file in the parent file
    if not hasattr(C.dataset_config, 'label_path'):
        registration_path = C.dataset_config['registration_path']
        parent_reg_path = os.path.dirname(registration_path if registration_path[-1] != '/' else registration_path[:-1])
        found = False
        for file in os.listdir(parent_reg_path):
            if 'participants.csv' == file or file == 'participants.tsv':
                found = True
                labels = file
                break
        assert found, f'participants.csv/tsv  or file not found in directory {parent_reg_path}'
        labels_path = os.path.join(parent_reg_path, labels)
    else:
        labels_path = C.dataset_config['label_path']
    # attempts with commas
    labels = pd.read_csv(labels_path, sep=',')
    if 'participant_id' not in labels.columns:
        labels = pd.read_csv(labels_path, sep='\t')
    ids = labels['participant_id'].apply(lambda x: get_file_number(x))
    labels.index = ids
    return labels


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
        # sub - 01_hip_lef
        # file_name.split(".")[0] -> Without file ending
        for elem in file_name.split("sub-")[-1].split(".")[0].split("_"):
            if elem.isdigit():
                return int(elem)
        raise RuntimeError(f"Filename '{file_name}' has no digit.")
    elif (C.dataset_config['dataset_name'] == 'hippocampus_adni'
          or C.dataset_config['dataset_name'] == 'hippocampus_adni_tg'):
        # the file name is sub-ADNI002S0295-ses-M006_hip_left
        # this case there is no number so only the ADNI002S0295 is returned
        value = file_name.split("sub-")[-1].split("-")[0]
        if "-M" in file_name:
            value_M = file_name.split("-M")[-1].split("_")[0]
            return "sub-" + value + "_M" + value_M
        else:
            return "sub-" + value
    elif C.dataset_config['dataset_name'] == 'mv':
        value = file_name.split("sub-")[-1].split("-")[0]
        if "-M" in file_name:
            value_M = file_name.split("-M")[-1].split("_")[0]
            file_number = "sub-" + value + "_M" + value_M
        else:
            file_number =  "sub-" + value
        # take the left or right string on the end of the fiel
        side_string = file_name.split("_")[-1].split(".")[0]
        if side_string in ['left', 'right']:
            file_number += "_" + side_string
        return file_number
    elif C.dataset_config['dataset_name'] == 'faust':
        return int(file_name.split("_")[-1].split(".")[0])
    elif C.dataset_config['dataset_name'] == 'cylinders' or C.dataset_config['dataset_name'] == 'cylinders_tg':
        return int(file_name.split("_")[2])
    else:
        raise RuntimeError(f"Unknown dataset name '{C.dataset_config['dataset_name']}'.")


def filter_indices_by_label(indices, files, participants_dict, label_name, filter_code=None,
                            process_label_fcn=None, get_file_number_fcn=None):
    # assert fcn ar not None
    assert process_label_fcn is not None, "process_label_fcn is None"
    assert get_file_number_fcn is not None, "get_file_number_fcn is None"
    # print('filtering by label', filter_code)
    if filter_code is None or all([f == 1 for f in filter_code]):
        # print('nothing to do filter is None or all 1')
        return indices
    labels = []
    for idx in indices:
        value = get_file_number_fcn(files[idx])
        if "_M" in value:
            # for adni with sessions
            value = value.split("_M")[0]
        if "_ses" in value:
            value = value.split("_ses")[0]
        label = participants_dict.loc[value][label_name]
        label = process_label_fcn(label)
        labels.append(label)
    # filter the indices that are not in the filter_code
    filtered_indices = []
    target_labels = [i for i, a in enumerate(filter_code) if a == 1]
    for idx, label in zip(indices, labels):
        if label in target_labels:
            filtered_indices.append(idx)
    # print('reducing from', len(indices), 'to', len(filtered_indices))
    assert len(
        filtered_indices) > 0, f"Filtered indices are empty. Check the filter_code: {filter_code} and the labels: {labels}"
    return filtered_indices


def get_one_time_point(indices, files, take_last, has_side='both'):
    """
    Remove indices taking the or the first scan per subject
    
    :param indices:
    :param files:
    :param take_last:
    :return:
    """
    # this a sample of file SIGNAL_sub-ADNI003S0908-ses-M006_hip_right.npy
    # collect all files names with the _M...
    subject_files_multiple_sessions = {}
    for idx in indices:
        value = get_file_number(files[idx])
        # get value
        if "_M" in value:
            subject_name = value.split("_M")[0]
            session = int(value.split("_M")[1])
        else:
            raise RuntimeError(f"File '{files[idx]}' does not contain session information.")
        if subject_name not in subject_files_multiple_sessions:
            subject_files_multiple_sessions[subject_name] = []
        subject_files_multiple_sessions[subject_name].append((session, idx))
    # now select the first or the last session
    if has_side != 'both':
        if take_last:
            selected_indices = [sorted(sessions, key=lambda x: x[0])[-1][1] for subject, sessions in
                                subject_files_multiple_sessions.items()]
        else:
            selected_indices = [sorted(sessions, key=lambda x: x[0])[0][1] for subject, sessions in
                                subject_files_multiple_sessions.items()]
    else:
        # then there are two indices per subject
        selected_indices = []
        for subject, sessions in subject_files_multiple_sessions.items():
            if take_last:
                sessions_sorted = sorted(sessions, key=lambda x: x[0], reverse=True)
            else:
                sessions_sorted = sorted(sessions, key=lambda x: x[0])
            # take the first two sessions
            selected_indices.extend([sessions_sorted[0][1]])
            session_value = sessions_sorted[0][0]
            if len(sessions_sorted) > 1 and sessions_sorted[1][0] == session_value:
                selected_indices.extend([sessions_sorted[1][1]])
            else:
                print(f"Warning: subject {subject} has only one session.")
    return selected_indices

