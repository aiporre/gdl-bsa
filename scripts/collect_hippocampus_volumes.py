import os
import fnmatch as fnm
import argparse
import nibabel as nib
import numpy as np
from scipy.ndimage import distance_transform_edt, zoom, binary_fill_holes

def bounding_box_of_mask(mask):
    """ return the coordinates of the bbox
    """
    coords = np.array(np.where(mask))
    if coords.size == 0:
        return None
    zmin, ymin, xmin = coords.min(axis=1)
    zmax, ymax, xmax = coords.max(axis=1)
    return (int(zmin), int(zmax), int(ymin), int(ymax), int(xmin), int(xmax))

def crop_mask(mask, pad=5):
    if mask.dtype != bool:
        mask_bool = mask != 0
    else:
        mask_bool = mask

    # allow scalar or 3-tuple/list for pad (z, y, x)
    if isinstance(pad, (int, np.integer)):
        pad_z = pad_y = pad_x = int(pad)
    else:
        try:
            pad_z, pad_y, pad_x = map(int, pad)
        except Exception:
            raise ValueError("`pad` must be an int or an iterable of three ints (z, y, x)")

    bbox = bounding_box_of_mask(mask_bool)
    if bbox is None:
        raise ValueError("Mask is empty (no True voxels).")

    zmin, zmax, ymin, ymax, xmin, xmax = bbox
    bz = zmax - zmin + 1
    by = ymax - ymin + 1
    bx = xmax - xmin + 1

    out_shape = (bz + 2 * pad_z, by + 2 * pad_y, bx + 2 * pad_x)
    out = np.zeros(out_shape, dtype=mask_bool.dtype)

    # place the tight bbox at offset pad in the output
    out[pad_z:pad_z + bz, pad_y:pad_y + by, pad_x:pad_x + bx] = mask_bool[
        zmin:zmax + 1,
        ymin:ymax + 1,
        xmin:xmax + 1
    ]

    origin = (zmin - pad_z, ymin - pad_y, xmin - pad_x)
    return out, origin

def normalize_volume(volume, new_shape, allow_crop=False):
    """
    uses crop to fit the volume to new shape
    :param volume:
    :param new_shape:
    :return:
    """
    # compute the crop values
    current_shape = volume.shape
    crop_slices = []
    if any( current_shape[i] > new_shape[i] for i in range(3)):
        print(f"Warning: volume shape {current_shape} is smaller than target shape {new_shape} in at least one dimension. Cropping will be partial.")
        if not allow_crop:
            raise ValueError("Volume is smaller than target shape in at least one dimension.")
    for i in range(3):
        diff = current_shape[i] - new_shape[i]
        if diff > 0:
            # need to crop
            crop_start = diff // 2
            crop_end = diff - crop_start
            crop_slices.append( slice(crop_start, current_shape[i] - crop_end) )
        else:
            # no crop needed
            crop_slices.append( slice(0, current_shape[i]) )
    cropped_volume = volume[crop_slices[0], crop_slices[1], crop_slices[2]]
    # now pad if needed
    pad_widths = []
    for i in range(3):
        diff = new_shape[i] - cropped_volume.shape[i]
        if diff > 0:
            pad_start = diff // 2
            pad_end = diff - pad_start
            pad_widths.append( (pad_start, pad_end) )
        else:
            pad_widths.append( (0, 0) )
    normalized_volume = np.pad(cropped_volume, pad_widths, mode='constant', constant_values=0)
    return normalized_volume


def compute_global_scale(largest_bbox, target_size=256, margin=5):
    """
    compute the scale factors to fit the largest bbox to new shape
    :param largest_bbox:
    :param new_shape:
    :return:
    """
    zmin, zmax, ymin, ymax, xmin, xmax = largest_bbox
    bbox_shape = (zmax - zmin + 1, ymax - ymin + 1, xmax - xmin + 1)
    largest_dim = max(bbox_shape)
    effective_size = target_size - 2 * margin
    scale_factor = effective_size / largest_dim
    print("After applying margin of", margin, "the effective size is", effective_size)
    print("Largest bbox shape:", bbox_shape, "scale factor to fit:", scale_factor)
    print("largest side will be", largest_dim * scale_factor)
    return scale_factor


def normalize_volume_lbbox(hipp_vol, scale, new_shape, margin=5):
    """
    uses the largest bbox to fit the volume to new shape scaled
    :param hipp_vol:
    :param scale:
    :param new_shape:
    :return:
    """
    # first scale the volume
    zoom_factors = (scale, scale, scale)
    print('input size', hipp_vol.shape, ' zoom factors:', zoom_factors)
    hipp_vol = hipp_vol.astype(bool)
    d_in = distance_transform_edt(hipp_vol)
    d_out = distance_transform_edt(~hipp_vol)
    sdf = d_in - d_out
    scaled_volume = zoom(sdf, zoom_factors, order=1)
    scaled_volume = (scaled_volume > 0.0)
    # fill joles
    scaled_volume = binary_fill_holes(scaled_volume).astype(np.uint8)
    # then padding to match new shape
    current_shape = scaled_volume.shape
    print('scaled size', current_shape)

    pad_widths = []
    for i in range(3):
        total_pad = new_shape[i] - current_shape[i]
        # check if margin is respected
        if total_pad < 2 * margin:
            print("Warning: Padding is exceeded.")
        # center the volume
        pad_start = total_pad//2
        pad_end = total_pad - pad_start
        pad_widths.append( (pad_start, pad_end) )
    normalized_volume = np.pad(scaled_volume, pad_widths, mode='constant', constant_values=0)
    return normalized_volume



def process_hippocampus_file(file_path, output_dir, overwrite=False, scale=None, target_size=256):
    # assert file exists
    if not os.path.exists(file_path):
        print(f"File does not exist: {file_path}")
        return False
    dest_signal = os.path.join(output_dir, "SIGNAL_" + os.path.basename(file_path)).replace(".nii.gz", "")
    dest_bc = os.path.join(output_dir, "BC_" + os.path.basename(file_path)).replace(".nii.gz", "")
    dest_gt = os.path.join(output_dir, "GT_" + os.path.basename(file_path)).replace(".nii.gz", "")
    dest_right = dest_signal + "_right.npy"
    dest_left = dest_signal + "_left.npy"
    if not overwrite and os.path.exists(dest_right) and os.path.exists(dest_left):
        print(f"Skipping existing files for: {file_path}")
        return 'skipped', None
    try:
        img = nib.load(file_path)
        data = img.get_fdata().astype('int16')
        # right is labels 2 and left is label 1
        right_hippocampus = (data == 2).astype('uint8')
        left_hippocampus = (data == 1).astype('uint8')
        # normalize both masks
        new_shape = (target_size, target_size, target_size)
        if scale is None:
            # crop both masks
            right_hippocampus, _ = crop_mask(right_hippocampus, pad=5)
            left_hippocampus, _ = crop_mask(left_hippocampus, pad=5)
            right_hippocampus = normalize_volume(right_hippocampus, new_shape)
            left_hippocampus = normalize_volume(left_hippocampus, new_shape)
        else:
            # crop both masks
            right_hippocampus, _ = crop_mask(right_hippocampus, pad=0)
            left_hippocampus, _ = crop_mask(left_hippocampus, pad=0)
            right_hippocampus = normalize_volume_lbbox(right_hippocampus, scale, new_shape)
            left_hippocampus = normalize_volume_lbbox(left_hippocampus, scale, new_shape)
        # save as numpy
        os.makedirs(output_dir, exist_ok=True)
        np.save(dest_right, right_hippocampus.astype('uint8'))
        np.save(dest_left, left_hippocampus.astype('uint8'))
        print(f"Saved right and left hippocampus volumes for: {file_path}")
        # save as np.array([0]) for bc and gt
        bc_left = dest_bc + "_left.npy"
        bc_right = dest_bc + "_right.npy"
        gt_left = dest_gt + "_left.npy"
        gt_right = dest_gt + "_right.npy"
        np.save(bc_left, np.array([0]))
        np.save(bc_right, np.array([0]))
        np.save(gt_left, np.array([0]))
        np.save(gt_right, np.array([0]))
        return 'success', (dest_right, dest_left)
    except Exception as e:
        print(f"Failed to process file {file_path}: {e}")
        return False, None


def plot_npy(file_0, file_1, save_dir):
    # load the npy files
    volume_0 = np.load(file_0)
    volume_1 = np.load(file_1)
    # plot center slices in each dimension
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    mid_z = volume_0.shape[0] // 2
    mid_y = volume_0.shape[1] // 2
    mid_x = volume_0.shape[2] // 2
    axes[0, 0].imshow(volume_0[mid_z, :, :], cmap='gray')
    axes[0, 0].set_title('Volume 0 - Axial')
    axes[0, 1].imshow(volume_0[:, mid_y, :], cmap='gray')
    axes[0, 1].set_title('Volume 0 - Coronal')
    axes[0, 2].imshow(volume_0[:, :, mid_x], cmap='gray')
    axes[0, 2].set_title('Volume 0 - Sagittal')
    axes[1, 0].imshow(volume_1[mid_z, :, :], cmap='gray')
    axes[1, 0].set_title('Volume 1 - Axial')
    axes[1, 1].imshow(volume_1[:, mid_y, :], cmap='gray')
    axes[1, 1].set_title('Volume 1 - Coronal')
    axes[1, 2].imshow(volume_1[:, :, mid_x], cmap='gray')
    axes[1, 2].set_title('Volume 1 - Sagittal')
    plt.tight_layout()
    plot_filename = os.path.join(save_dir, f"plot_{os.path.basename(file_0).replace('.npy', '')}.png")
    plt.savefig(plot_filename)
    plt.close()

def find_largest_bbox(root_dir, output_dir, file_pattern, exclude_pattern=None):
    largest_bbox = None
    largest_side = 0
    # check for file bbox_larAgest.txt
    larget_file = os.path.join(output_dir, "largest_bbox.txt")
    if os.path.exists(larget_file):
        with open(larget_file) as f:
            bbox_str = f.readline().strip()
            try:
                bbox_vals = list(map(int, bbox_str.split(',')))
                if len(bbox_vals) == 6:
                    largest_bbox = tuple(bbox_vals)
                    return largest_bbox
            except Exception as e:
                print(f"Failed to load largest bbox from file: {e}")
    # loop over files to find the largest bbox
    file_paths = find_files(root_dir, file_pattern, exclude_pattern)
    for file_path in file_paths:
        try:
            img = nib.load(file_path)
            data = img.get_fdata().astype('int16')
            for mask_value in [1, 2]:
                mask = (data == mask_value).astype('uint8')
                bbox = bounding_box_of_mask(mask)
                if bbox is not None:
                    zmin, zmax, ymin, ymax, xmin, xmax = bbox
                    bbox_shape = (xmax - xmin + 1, ymax - ymin + 1, zmax - zmin + 1)
                    this_largest_side = max(bbox_shape)
                    if largest_side < this_largest_side:
                        print(
                            f"New largest bbox found in file {file_path} with side {this_largest_side} and bbox {bbox}")
                        largest_side = this_largest_side
                        largest_bbox = bbox
        except Exception as e:
            print(f"Failed to process file {file_path} for largest bbox: {e}")

    print('Largest bounding box volume found:', largest_side, 'with bbox:', largest_bbox)
    # save to file
    if largest_bbox is not None:
        with open(larget_file, 'w') as f:
            f.write(','.join(map(str, largest_bbox)) + '\n')
    return largest_bbox

def find_files(root_dir, file_pattern, exclude_pattern=None):
    matched_files = []
    for dirpath, dirnames, filenames in os.walk(root_dir):
        for fname in filenames:
            if fnm.fnmatch(fname, file_pattern):
                file_path = os.path.join(dirpath, fname)
                matched_files.append(file_path)
                if exclude_pattern is not None:
                    if fnm.fnmatch(fname, exclude_pattern):
                        print(f"Excluding file: {file_path}")
                        matched_files.pop()
    return matched_files

def find_and_process_hippocampus_files(root_dir, output_dir, file_pattern, overwrite=False, is_plot=False, use_largest_bbox=False, exclude_pattern=None, target_size=256, margin=5):
    # loops over directories and find files matching pattern
    total_cnt = 0
    saved_cnt = 0
    skipped_cnt = 0
    failed_cnt = 0
    plots_dir = None
    if is_plot:
        plots_dir = os.path.join(output_dir, "plots")
        os.makedirs(plots_dir, exist_ok=True)

    # if use the largest bbox, we need to first find the largest bbox
    if use_largest_bbox:
        largest_bbox = find_largest_bbox(root_dir, output_dir, file_pattern, exclude_pattern)
        if largest_bbox is None:
            print("Warning: bbox scaling requested but no largest bbox was found. Falling back to no scaling.")
            global_scale = None
        else:
            global_scale = compute_global_scale(largest_bbox, target_size=target_size, margin=margin)
        print(f"Largest bounding box found: {largest_bbox}")
    else:
        global_scale = None
    hippocampus_files = find_files(root_dir, file_pattern, exclude_pattern)
    L = len(hippocampus_files)
    for file_path in hippocampus_files:
        if total_cnt % 5 == 0:
            print(f"Processing file {total_cnt + 1} / {L}: {file_path}, percentage: {(total_cnt + 1) / L * 100:.2f}%")
        total_cnt += 1
        # construct full file path
        fname = os.path.basename(file_path)
        lock_file = os.path.join(output_dir, fname + ".lock")
        if os.path.exists(lock_file):
            print(f"Lock file exists, skipping: {fname}")
            skipped_cnt += 1
            continue
        else:
            with open(lock_file, 'w') as lf:
                lf.write('lock')
        success, files = process_hippocampus_file(file_path, output_dir, overwrite, scale=global_scale, target_size=target_size)
        if success == 'success' and is_plot:
            plot_npy(files[0], files[1], plots_dir)
        if success == 'success':
            saved_cnt += 1
        elif success == 'skipped':
            skipped_cnt += 1
        else:
            failed_cnt += 1
        # remove lock file
        if os.path.exists(lock_file):
            os.remove(lock_file)
    print(f"Total files found: {total_cnt}")
    print(f"Total files saved: {saved_cnt}")
    print(f"Total files skipped: {skipped_cnt}")
    print(f"Total files failed: {failed_cnt}")
    return total_cnt, saved_cnt, skipped_cnt, failed_cnt





def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root_dir", type=str, help="Root directory to search for hippocampus volume files")
    parser.add_argument('output_dir', type=str, help='Directory to save the collected volumes')
    parser.add_argument('--overwrite', action='store_true', help='Whether to overwrite existing files')
    parser.add_argument("--file_pattern", type=str, default="*_mni_seg.nii.gz", help="File pattern to match hippocampus volume files")
    parser.add_argument("--plot", action='store_true', help="Whether to plot the volumes")
    parser.add_argument("--bbox_scale", action='store_true', help="Whether to use the largest bounding box when cropping")
    parser.add_argument("--target_size", type=int, default=256, help="Target cubic size for output volumes (single int). Default: 256")
    parser.add_argument("--margin", type=int, default=5, help="Margin in voxels used when scaling with largest bbox. Default: 5")
    parser.add_argument("--exclude_pattern", type=str, default=None, help="File pattern to exclude from processing")
    args = parser.parse_args()

    # file_pattern= "*_mni_seg.nii.gz"
    file_pattern = args.file_pattern
    is_plot = args.plot
    use_largest_bbox = args.bbox_scale
    exclude_pattern = args.exclude_pattern
    find_and_process_hippocampus_files(args.root_dir, args.output_dir, file_pattern, args.overwrite, is_plot, use_largest_bbox, exclude_pattern, target_size=args.target_size, margin=args.margin)

if __name__ == "__main__":
    main()

