#!/usr/bin/env python
"""
Run ShapeAnalysisModuleWrapper on a folder of OBJ meshes:
1) Convert all .obj -> binary masks (spacing=0.01).
2) Invoke ShapeAnalysisModuleWrapper (no INI parsing).

Usage:
  /path/to/SlicerSALT --no-main-window --python-script run_shape_analysis_wrapper.py \
      --input_dir /path/to/objs --output_dir /path/to/output
"""

import os
import sys
import argparse
import vtk
from ShapeAnalysisModule import ShapeAnalysisModuleWrapper

# ---------------- OBJ -> mask ----------------
def obj_to_mask(obj_path, mask_path, spacing=0.01, padding_vox=2):
    reader = vtk.vtkOBJReader()
    reader.SetFileName(obj_path)
    reader.Update()
    poly = reader.GetOutput()
    if poly is None or poly.GetNumberOfPoints() == 0:
        raise RuntimeError("Failed to read OBJ or empty mesh: %s" % obj_path)

    bounds = poly.GetBounds()
    sx = sy = sz = float(spacing)
    pad = int(padding_vox)
    dim = [
        int((bounds[1] - bounds[0]) / sx) + 2 * pad,
        int((bounds[3] - bounds[2]) / sy) + 2 * pad,
        int((bounds[5] - bounds[4]) / sz) + 2 * pad,
    ]
    origin = [
        bounds[0] - pad * sx,
        bounds[2] - pad * sy,
        bounds[4] - pad * sz,
    ]

    white_image = vtk.vtkImageData()
    white_image.SetSpacing(sx, sy, sz)
    white_image.SetOrigin(origin)
    white_image.SetDimensions(dim)
    white_image.AllocateScalars(vtk.VTK_UNSIGNED_CHAR, 1)
    white_image.GetPointData().GetScalars().Fill(255)
    # bug??? 255 or 1?
    # white_image.GetPointData().GetScalars().Fill(1)

    pol2stenc = vtk.vtkPolyDataToImageStencil()
    pol2stenc.SetInputData(poly)
    pol2stenc.SetOutputOrigin(origin)
    pol2stenc.SetOutputSpacing(sx, sy, sz)
    pol2stenc.SetOutputWholeExtent(white_image.GetExtent())
    pol2stenc.Update()

    imgstenc = vtk.vtkImageStencil()
    imgstenc.SetInputData(white_image)
    imgstenc.SetStencilConnection(pol2stenc.GetOutputPort())
    imgstenc.ReverseStencilOff()
    imgstenc.SetBackgroundValue(0)
    imgstenc.Update()

    # Write NIfTI if extension suggests, else VTI
    if mask_path.lower().endswith(".nii") or mask_path.lower().endswith(".nii.gz"):
        w = vtk.vtkNIFTIImageWriter()
    else:
        w = vtk.vtkXMLImageDataWriter()
    w.SetFileName(mask_path)
    w.SetInputData(imgstenc.GetOutput())
    if w.Write() == 0:
        raise RuntimeError("Failed to write mask: %s" % mask_path)
    return mask_path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", required=True, help="Folder with OBJ meshes")
    ap.add_argument("--output_dir", required=True, help="Output folder")
    # Optional overrides via CLI (or set as env before run)
    ap.add_argument("--spacing", type=float, default=float(os.environ.get("MASK_SPACING", "0.1")))
    ap.add_argument("--padding_vox", type=int, default=int(os.environ.get("MASK_PADDING", "2")))
    # Wrapper parameter overrides
    ap.add_argument("--rescale", action="store_true", default=os.environ.get("WRAP_RESCALE", "false").lower() == "true")
    ap.add_argument("--space", default=os.environ.get("WRAP_SPACE", "0.5,0.5,0.5"))
    ap.add_argument("--label", type=int, default=int(os.environ.get("WRAP_LABEL", "1")))
    ap.add_argument("--gauss", action="store_true", default=os.environ.get("WRAP_GAUSS", "false").lower() == "true")
    ap.add_argument("--var", default=os.environ.get("WRAP_VAR", "0,0,0"))
    ap.add_argument("--iter", type=int, default=int(os.environ.get("WRAP_ITER", "500")))
    ap.add_argument("--subdiv", type=int, default=int(os.environ.get("WRAP_SUBDIV", "10")))
    ap.add_argument("--spharm_degree", type=int, default=int(os.environ.get("WRAP_SPHARM_DEGREE", "15")))
    ap.add_argument("--medial_mesh", action="store_true", default=os.environ.get("WRAP_MEDIAL_MESH", "false").lower() == "true")
    ap.add_argument("--theta_iter", type=int, default=int(os.environ.get("WRAP_THETA_ITER", "100")))
    ap.add_argument("--phi_iter", type=int, default=int(os.environ.get("WRAP_PHI_ITER", "100")))
    ap.add_argument("--use_reg_template", action="store_true", default=os.environ.get("WRAP_USE_REG_TEMPLATE", "false").lower() == "true")
    ap.add_argument("--reg_template", default=os.environ.get("WRAP_REG_TEMPLATE", " "))
    ap.add_argument("--use_flip_template", action="store_true", default=os.environ.get("WRAP_USE_FLIP_TEMPLATE", "false").lower() == "true")
    ap.add_argument("--flip_template", default=os.environ.get("WRAP_FLIP_TEMPLATE", " "))
    ap.add_argument("--choice_of_flip", type=int, default=int(os.environ.get("WRAP_CHOICE_OF_FLIP", "0")))
    args = ap.parse_args()

    input_dir = args.input_dir
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    # Convert all OBJ to masks in-place (same folder, suffix _mask.nii.gz)
    mask_files = []
    # mask dirs next to input_dir
    masks_dir = os.path.join(output_dir, "masks")
    if not os.path.exists(masks_dir):
        os.makedirs(masks_dir)
    for fname in sorted(os.listdir(input_dir)):
        if fname.lower().endswith(".obj"):
            obj_path = os.path.join(input_dir, fname)
            mask_path = os.path.join(masks_dir, fname.rsplit(".", 1)[0] + "_mask.nii.gz")
            # mask_path = os.path.join(masks_dir, fname.rsplit(".", 1)[0] + "_mask.vtk")
            print("Converting OBJ -> mask:", obj_path, "->", mask_path)
            obj_to_mask(obj_path, mask_path, spacing=args.spacing, padding_vox=args.padding_vox)
            mask_files.append(mask_path)

    if not mask_files:
        print("No OBJ files found in", input_dir)
        sys.exit(1)

    # Parse wrapper params
    sx, sy, sz = [float(x) for x in args.space.split(",")]
    vx, vy, vz = [int(x) for x in args.var.split(",")]

    # Instantiate and run wrapper
    ShapeAnalysisModuleInstance = ShapeAnalysisModuleWrapper(
        masks_dir,
        output_dir,
        args.rescale, sx, sy, sz, args.label,
        args.gauss, vx, vy, vz,
        args.iter,
        args.subdiv, args.spharm_degree,
        args.medial_mesh, args.theta_iter, args.phi_iter,
        args.use_reg_template, args.reg_template,
        args.use_flip_template, args.flip_template, args.choice_of_flip
    )
    ShapeAnalysisModuleInstance.startProcessing()

if __name__ == "__main__":
    main()