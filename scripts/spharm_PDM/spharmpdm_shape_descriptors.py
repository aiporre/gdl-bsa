#!/usr/bin/env python
"""
SlicerSALT SPHARM-PDM Batch Processing Pipeline

Usage:
    CONFIG_FILE=config.json /path/to/Slicer --no-main-window --python-script scripts/spharmpdm_shape_descriptors.py

Or with environment variables:
    INPUT_DIR=/path/to/meshes OUTPUT_DIR=/path/to/results DEGREE=15 \
    /path/to/Slicer --no-main-window --python-script scripts/spharmpdm_shape_descriptors.py
"""

import os
import sys
import glob
import traceback
import json
from datetime import datetime
from pathlib import Path

import slicer  # must run inside Slicer/SlicerSALT
import vtk     # for OBJ -> VTK conversion

# ------------------------------------------------------------
# Configuration
def load_config():
    """Load configuration from environment or config file."""
    config = {
        "input_dir": os.environ.get("INPUT_DIR", ""),
        "output_dir": os.environ.get("OUTPUT_DIR", "spharm_batch_out"),
        "degree": int(os.environ.get("DEGREE", "15")),
        "num_samples": int(os.environ.get("NUM_SAMPLES", "4000")),
        "file_patterns": ["*.obj", "*.vtk", "*.ply", "*.vtp", "*.stl"],
        "run_population_analysis": True,
        "continue_on_error": True,
    }

    config_file = os.environ.get("CONFIG_FILE")
    if config_file and os.path.exists(config_file):
        try:
            with open(config_file, "r") as f:
                file_config = json.load(f)
                config.update(file_config)
        except Exception as e:
            print(f"Warning: Could not load config file: {e}")

    return config

# ------------------------------------------------------------
# Progress tracking
# ------------------------------------------------------------
class ProgressTracker:
    """Track processing progress and results."""

    def __init__(self, output_dir):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.log_file = self.output_dir / "processing_log.json"
        self.results = {
            "start_time": datetime.now().isoformat(),
            "processed": [],
            "failed": [],
            "skipped": [],
        }

    def add_result(self, filepath, status, message=""):
        entry = {
            "file": str(filepath),
            "timestamp": datetime.now().isoformat(),
            "message": message,
        }
        self.results[status].append(entry)
        self.save()

    def save(self):
        with open(self.log_file, "w") as f:
            json.dump(self.results, f, indent=2)

    def finish(self):
        self.results["end_time"] = datetime.now().isoformat()
        self.results["summary"] = {
            "total": sum(len(self.results[k]) for k in ["processed", "failed", "skipped"]),
            "successful": len(self.results["processed"]),
            "failed": len(self.results["failed"]),
            "skipped": len(self.results["skipped"]),
        }
        self.save()
        return self.results["summary"]

# ------------------------------------------------------------
# Module resolution helpers
# ------------------------------------------------------------
def resolve_module_attr(module_name):
    """Resolve Slicer module attribute from module name."""
    normalized = module_name.replace(" ", "").replace("-", "").lower()
    try:
        return getattr(slicer.modules, normalized)
    except AttributeError:
        pass

    for attr_name in dir(slicer.modules):
        if module_name.lower() in attr_name.lower():
            return getattr(slicer.modules, attr_name)

    raise RuntimeError(f"Could not resolve module: {module_name}")

def find_module_by_keywords(*keywords):
    """Find Slicer module by keyword search."""
    names = slicer.util.moduleNames()
    candidates = [n for n in names if any(kw.lower() in n.lower() for kw in keywords)]

    if not candidates:
        return None

    for kw in keywords:
        for c in candidates:
            if kw.lower() in c.lower():
                return c

    return candidates[0]

def find_spharm_module():
    return find_module_by_keywords("ParaToSPHARMMesh")
    return find_module_by_keywords("pdm", "spharm", "salt")

def find_population_analysis_module():
    return find_module_by_keywords("shapepopulation", "population", "analysis")

# ------------------------------------------------------------
# Input validation and conversion
# ------------------------------------------------------------
def validate_input_file(filepath):
    """Validate input mesh file."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")

    if os.path.getsize(filepath) == 0:
        raise ValueError(f"File is empty: {filepath}")

    valid_extensions = {".vtk", ".obj"}
    ext = os.path.splitext(filepath)[1].lower()
    if ext not in valid_extensions:
        raise ValueError(f"Unsupported format: {ext}")

    return True

def convert_obj_to_vtk(obj_path, vtk_path):
    reader = vtk.vtkOBJReader()
    reader.SetFileName(obj_path)
    reader.Update()

    polydata = reader.GetOutput()
    if polydata is None or polydata.GetNumberOfPoints() == 0:
        raise RuntimeError(f"Failed to read OBJ or empty mesh: {obj_path}")

    writer = vtk.vtkPolyDataWriter()
    writer.SetFileName(vtk_path)
    writer.SetInputData(polydata)
    writer.SetFileTypeToBinary()  # smaller files; switch to ASCII if needed
    if writer.Write() == 0:
        raise RuntimeError(f"Failed to write VTK file: {vtk_path}")
    return vtk_path

def ensure_vtk(input_file, converted_dir):
    ext = os.path.splitext(input_file)[1].lower()
    if ext == ".vtk":
        return input_file
    if ext == ".obj":
        os.makedirs(converted_dir, exist_ok=True)
        base = os.path.splitext(os.path.basename(input_file))[0]
        vtk_path = os.path.join(converted_dir, f"{base}.vtk")
        if not os.path.exists(vtk_path):
            convert_obj_to_vtk(input_file, vtk_path)
        return vtk_path
    raise ValueError(f"Unsupported format (expected .vtk or .obj): {input_file}")

# ------------------------------------------------------------
# SPHARM-PDM execution
# ------------------------------------------------------------
def run_spharm_for_file(module_name, input_file, outdir, degree, num_samples):
    """Run SPHARM-PDM on a single file."""
    print(f"\n  Processing:  {os.path.basename(input_file)}")

    # Validate input
    try:
        validate_input_file(input_file)
    except (FileNotFoundError, ValueError) as e:
        print(f"  ⊘ Skipping:  {e}")
        return False

    # Create output directory
    try:
        os.makedirs(outdir, exist_ok=True)
    except OSError as e:
        print(f"  ✗ Failed to create output directory: {e}")
        return False

    # Resolve module
    try:
        module_attr = resolve_module_attr(module_name)
    except RuntimeError as e:
        print(f"  ✗ module attribute failed: {e}")
        return False

    # Build parameters
    params = {
        "inputSurface": input_file,
        "outputDirectory": outdir,
        "degree": degree,
        "numberOfPoints": num_samples,
    }

    # Run CLI
    try:
        import slicer.cli

        res = slicer.cli.run(module_attr, None, params, wait_for_completion=True)

        if hasattr(res, "GetStatus"):
            status = res.GetStatus()

            # Save detailed log
            bname = os.path.basename(input_file)
            bname = os.path.splitext(bname)[0]
            log_path = os.path.join(outdir, f"{bname}_spharm_log_attempt.txt")
            with open(log_path, "w") as f:
                f.write(f"Status Code: {status}\n")
                f.write(f"Status String: {res.GetStatusString()}\n\n")
                f.write("Parameters:\n")
                for k, v in params.items():
                    f.write(f"  {k}: {v}\n")
                f.write(f"\nError Output:\n{res.GetErrorText()}\n")
                f.write(f"\nStandard Output:\n{res.GetOutputText()}\n")

            if status == res.Completed:
                print("  ✓ Success")
                return True
            else:
                print(status)
                print(f"  ✗ Failed (status: {status})")
                return False
        else:
            print("  ✓ Completed")
            return True

    except Exception as e:
        print(f"  ✗ Exception: {e}")
        return False


def run_population_analysis(module_name, pdm_directory, output_dir):
    """Run population analysis on processed results."""
    try:
        module_attr = resolve_module_attr(module_name)
        params = {
            "inputDirectory": pdm_directory,
            "outputDirectory": output_dir,
        }

        import slicer.cli

        print("\n Running population analysis...")
        slicer.cli.run(module_attr, None, params, wait_for_completion=True)
        print("Population analysis completed")
        return True
    except Exception as e:
        print(f"Population analysis failed: {e}")
        return False

# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
def main():
    """Main pipeline execution."""
    try:
        # Load configuration
        config = load_config()

        INPUT_DIR = config["input_dir"]
        OUTPUT_DIR = config["output_dir"]
        DEGREE = config["degree"]
        NUM_SAMPLES = config["num_samples"]

        # Validate input directory
        if not INPUT_DIR or not os.path.isdir(INPUT_DIR):
            print("ERROR: INPUT_DIR not set or not a directory")
            print("Set environment variable:  INPUT_DIR=/path/to/models")
            sys.exit(2)

        # Find model files
        model_files = []
        for pattern in config["file_patterns"]:
            model_files.extend(glob.glob(os.path.join(INPUT_DIR, pattern)))
        model_files = sorted(model_files)

        if not model_files:
            print(f"No model files found in {INPUT_DIR}")
            sys.exit(2)

        print("=" * 60)
        print("SlicerSALT SPHARM-PDM Batch Processing Pipeline")
        print("=" * 60)
        print(f"Input directory:   {INPUT_DIR}")
        print(f"Output directory: {OUTPUT_DIR}")
        print(f"Found {len(model_files)} models")
        print(f"Degree: {DEGREE}, Samples: {NUM_SAMPLES}")
        print("=" * 60)

        # Find SPHARM module
        spharm_module = find_spharm_module()
        if not spharm_module:
            print("ERROR:  SPHARM module not found.  Ensure SlicerSALT is installed.")
            sys.exit(3)
        print(f"Using SPHARM module: {spharm_module}")

        # Initialize progress tracker
        tracker = ProgressTracker(OUTPUT_DIR)

        # Conversion cache dir for OBJ -> VTK
        converted_dir = os.path.join(OUTPUT_DIR, "_converted_vtk")
        os.makedirs(converted_dir, exist_ok=True)

        # Process each file
        for i, f in enumerate(model_files, 1):
            print(f"\n[{i}/{len(model_files)}] {os.path.basename(f)}")
            file_basename = os.path.splitext(os.path.basename(f))[0]
            outdir = os.path.join(OUTPUT_DIR, file_basename)

            # Ensure VTK input (convert OBJ -> VTK if needed)
            try:
                vtk_input = ensure_vtk(f, converted_dir)
            except Exception as e:
                print(f"  ⊘ Skipping (conversion failed): {e}")
                tracker.add_result(f, "failed", f"Conversion failed: {e}")
                if not config["continue_on_error"]:
                    break
                else:
                    continue

            success = run_spharm_for_file(spharm_module, vtk_input, outdir, DEGREE, NUM_SAMPLES)

            if success:
                tracker.add_result(f, "processed")
            else:
                tracker.add_result(f, "failed", "SPHARM processing failed")
                if not config["continue_on_error"]:
                    break

        # Population analysis
        if config["run_population_analysis"]:
            pop_module = find_population_analysis_module()
            if pop_module:
                print(f"\nFound population analysis module: {pop_module}")
                pop_output = os.path.join(OUTPUT_DIR, "population_results")
                run_population_analysis(pop_module, OUTPUT_DIR, pop_output)
            else:
                print("\nNo population analysis module found (optional)")

        # Print summary
        summary = tracker.finish()
        print("\n" + "=" * 60)
        print("PROCESSING SUMMARY")
        print("=" * 60)
        print(f"Total files:   {summary['total']}")
        print(f"Successful:    {summary['successful']} ✓")
        print(f"Failed:       {summary['failed']} ✗")
        print(f"Skipped:      {summary['skipped']} ⊘")
        print(f"\nResults:  {OUTPUT_DIR}")
        print(f"Log: {tracker.log_file}")
        print("=" * 60)

        # Exit with appropriate code
        sys.exit(0 if summary["failed"] == 0 else 1)

    except Exception as e:
        print(f"\nFATAL ERROR: {e}")
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()