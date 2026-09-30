#!/usr/bin/env python
"""
Run Population Analysis on SPHARM-PDM outputs (no INI needed).

Usage:
  /path/to/SlicerSALT --no-main-window --python-script scripts/run_population_only.py \
      --pdm_dir /path/to/your_spharm_outputs \
      --output_dir /path/to/population_results
"""

import os
import sys
import argparse
import slicer  # must run inside Slicer/SlicerSALT

def resolve_module_attr(module_name):
    norm = module_name.replace(" ", "").replace("-", "").lower()
    try:
        return getattr(slicer.modules, norm)
    except AttributeError:
        pass
    for attr_name in dir(slicer.modules):
        if module_name.lower() in attr_name.lower():
            return getattr(slicer.modules, attr_name)
    raise RuntimeError(f"Could not resolve module: {module_name}")

def run_population_analysis(pdm_directory, output_dir):
    module_attr = resolve_module_attr("ShapePopulationViewer") or resolve_module_attr("population")
    import slicer.cli
    params = {
        "inputDirectory": pdm_directory,
        "outputDirectory": output_dir,
    }
    print(f"Running population analysis:\n  inputDirectory = {pdm_directory}\n  outputDirectory = {output_dir}")
    res = slicer.cli.run(module_attr, None, params, wait_for_completion=True)
    if hasattr(res, "GetStatus") and res.GetStatus() != res.Completed:
        raise RuntimeError(f"Population analysis failed: status={res.GetStatus()} {res.GetStatusString()}")
    print("Population analysis completed")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdm_dir", required=True, help="Folder containing per-case SPHARM outputs (para/surf).")
    ap.add_argument("--output_dir", required=True, help="Folder to write population analysis results.")
    args = ap.parse_args()

    if not os.path.isdir(args.pdm_dir):
        print(f"ERROR: pdm_dir not found or not a directory: {args.pdm_dir}")
        sys.exit(1)
    os.makedirs(args.output_dir, exist_ok=True)

    run_population_analysis(args.pdm_dir, args.output_dir)

if __name__ == "__main__":
    main()