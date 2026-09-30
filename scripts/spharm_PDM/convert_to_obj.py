# simple script that creates obj files
import os
import trimesh
import sys
import argparse



def convert_to_obj(input_file, output_file):
    # Load the mesh from the input file
    mesh = trimesh.load(input_file)

    # Export the mesh to OBJ format
    mesh.export(output_file)
    print(f"Converted {input_file} to {output_file}")
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert 3D model files to OBJ format.")
    parser.add_argument("input_dir", type=str, help="Path to the input 3D model file.")
    parser.add_argument("output_dir", type=str, help="Path to the output OBJ file.")

    args = parser.parse_args()

    input_dir = args.input_dir
    output_dir = args.output_dir
    print('input_dir', input_dir)
    print('output_dir', output_dir)

    os.makedirs(output_dir, exist_ok=True)

for root, dirs, files in os.walk(input_dir, topdown=False):
    for f in files:
        if f.lower().endswith(".ply"):
            input_file = os.path.join(root, f)
            relative_dir = os.path.relpath(root, input_dir)
            output_dir_for_file = os.path.join(output_dir, relative_dir)
            os.makedirs(output_dir_for_file, exist_ok=True)
            output_file = os.path.join(output_dir_for_file, os.path.splitext(f)[0] + ".obj")
            # print("outputfile", output_file)
            try:
                convert_to_obj(input_file, output_file)
            except Exception as e:
                print(f"Failed converting {input_file}: {e}")