#!/usr/bin/env python
import os, sys, argparse, vtk
import slicer  # must run inside Slicer/SlicerSALT

def obj_to_binary_mask(obj_path, mask_path, spacing=0.2, padding_vox=2):
    # 1) Read OBJ
    reader = vtk.vtkOBJReader()
    reader.SetFileName(obj_path)
    reader.Update()
    poly = reader.GetOutput()
    if poly is None or poly.GetNumberOfPoints() == 0:
        raise RuntimeError(f"Failed to read OBJ or empty mesh: {obj_path}")

    # 2) Bounds and grid geometry
    bounds = poly.GetBounds()  # (xmin,xmax, ymin,ymax, zmin,zmax)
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

    # 3) Rasterize poly to stencil and cut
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

    # 4) Write mask (NIfTI if .nii/.nii.gz, else VTI)
    if mask_path.lower().endswith(".nii") or mask_path.lower().endswith(".nii.gz"):
        w = vtk.vtkNIFTIImageWriter()
    else:
        w = vtk.vtkXMLImageDataWriter()
    w.SetFileName(mask_path)
    w.SetInputData(imgstenc.GetOutput())
    if w.Write() == 0:
        raise RuntimeError(f"Failed to write mask: {mask_path}")
    return mask_path

def resolve_module_attr(name):
    norm = name.replace(" ", "").replace("-", "").lower()
    try:
        return getattr(slicer.modules, norm)
    except AttributeError:
        for a in dir(slicer.modules):
            if name.lower() in a.lower():
                return getattr(slicer.modules, a)
    raise RuntimeError(f"Could not resolve module: {name}")

def run_genparamesh(
    mask_path, out_dir, degree=15, num_points=4000,
    outParaName="_para", outSurfName="_surf",
    numIterations=500, label=1, debug=False,
    EulerFile=False, outEulerName="NULL",
    logFile=False, outLogName="NULL",
    initParaFileName="NULL"
):
    os.makedirs(out_dir, exist_ok=True)
    mod = resolve_module_attr("GenParaMesh")
    import slicer.cli

    params = {
        "infile": mask_path,
        "outParaName": outParaName,   # suffix; outputs go to out_dir + suffix
        "outSurfName": outSurfName,   # suffix; outputs go to out_dir + suffix
        "iter": int(numIterations),
        "label": int(label),
        "verb": bool(debug),
        "EulerFile": bool(EulerFile),
        "outEulerName": outEulerName,
        "logFile": bool(logFile),
        "outLogName": outLogName,
        # "initParaFileName": initParaFileName if initParaFileName != "NULL" else None,
        # These are specific to SPHARM-PDM, but not in the XML; we keep degree/points for downstream (ParaToSPHARM).
        # GenParaMesh CLI traditionally does not use degree/num_points; we keep them for consistency in pipeline.
    }
    # print __file__ of modudel
    print(">>>>>> module __file__: ", dir(mod))
    # print help
    print(">>>>>> module help: ", mod.helpText)
    res = slicer.cli.run(mod, None, params, wait_for_completion=True)
    if hasattr(res, "GetStatus") and res.GetStatus() != res.Completed:
        raise RuntimeError(f"GenParaMesh failed: status={res.GetStatus()} {res.GetStatusString()}")
    return out_dir

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_obj", required=True, help="Path to input OBJ surface.")
    ap.add_argument("--mask_output", required=True, help="Output mask path (.nii/.nii.gz or .vti).")
    ap.add_argument("--genpara_output_dir", required=True, help="Output directory for GenParaMesh results.")
    ap.add_argument("--spacing", type=float, default=0.2, help="Voxel spacing.")
    ap.add_argument("--padding_vox", type=int, default=2, help="Padding in voxels around mesh.")
    # GenParaMesh params from XML
    ap.add_argument("--outParaName", default="_para", help="Output Para Mesh suffix (default _para)")
    ap.add_argument("--outSurfName", default="_surf", help="Output Surface Mesh suffix (default _surf)")
    ap.add_argument("--numIterations", type=int, default=500, help="Number of iterations (default 500)")
    ap.add_argument("--label", type=int, default=1, help="Label id in input mask (default 1)")
    ap.add_argument("--debug", action="store_true", help="Verbose mode")
    ap.add_argument("--EulerFile", action="store_true", help="Write Euler number file")
    ap.add_argument("--outEulerName", default="euler.txt", help="Output Euler txt file name")
    ap.add_argument("--logFile", action="store_true", help="Write log file")
    ap.add_argument("--outLogName", default="genparamesh.log", help="Output log txt file name")
    ap.add_argument("--initParaFileName", default="NULL", help="Initialization para mesh (same topology)")

    # Keep degree/num_points for downstream compatibility (even though GenParaMesh XML doesn’t define them)
    ap.add_argument("--degree", type=int, default=15, help="(Unused here; kept for pipeline compatibility)")
    ap.add_argument("--num_points", type=int, default=4000, help="(Unused here; kept for pipeline compatibility)")

    args = ap.parse_args()

    mask = obj_to_binary_mask(args.input_obj, args.mask_output, spacing=args.spacing, padding_vox=args.padding_vox)
    print(f"Mask written: {mask}")

    outdir = run_genparamesh(
        mask, args.genpara_output_dir,
        degree=args.degree, num_points=args.num_points,
        outParaName=args.outParaName, outSurfName=args.outSurfName,
        numIterations=args.numIterations, label=args.label, debug=args.debug,
        EulerFile=args.EulerFile, outEulerName=args.outEulerName,
        logFile=args.logFile, outLogName=args.outLogName,
        initParaFileName=args.initParaFileName
    )
    print(f"GenParaMesh outputs in: {outdir}")

if __name__ == "__main__":
    main()