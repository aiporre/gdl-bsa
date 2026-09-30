
import os
import argparse

from bsa.spiralnet.utils import compute_spiral_indices_with_pools
from bsa.config import read_config, Config


if __name__ == "__main__":

    args = argparse.ArgumentParser()
    args.add_argument("-c", "--config_filename", type=str, default="configs/config.ini")
    args.add_argument("--reference_mesh_path", type=str, default=None, help="Path to the reference mesh file")
    args.add_argument("--spiral_length", type=int, default=9, help="Length of the spiral sequence")
    args.add_argument("--dilation", type=int, default=1, help="Dilation factor for the spiral")
    args.add_argument("--pools", type=float, nargs='+', default=[0.25, 0.25, 0.25], help="Pooling factors for each layer")
    # root dir
    args.add_argument("--root_dir", type=str, default="./spiral_data", help="Root directory to save the spiral indices and transform matrices")

    values = args.parse_args()
    print("#################################################")
    print('Configurations')
    print(values)
    print("#################################################")

    config_filename = values.config_filename
    if values.reference_mesh_path is not None:
        print('Overriding reference mesh path in config file with command line argument')
        template_path = values.reference_mesh_path
    else:
        assert os.path.exists(config_filename), f"config file {config_filename} does not exist"
        C = Config()
        c = read_config(config_filename)
        C.set_config(c)
        template_path = C.descriptors['reference_mesh_path']
    spiral_length = values.spiral_length
    dilation = values.dilation
    pools = values.pools

    assert os.path.exists(template_path), f"Template mesh file {template_path} does not exist"

    # root_dir = "./spiral_data"
    root_dir = values.root_dir
    os.makedirs(root_dir, exist_ok=True)
    spiral_indices_list, down_Ts, up_Ts = compute_spiral_indices_with_pools(template_path, spiral_length, dilation, pools, root_dir)

    # save as three separate files binary files
    print(f"Spiral indices saved to {root_dir}")
