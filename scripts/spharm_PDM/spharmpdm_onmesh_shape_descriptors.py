#!/usr/bin/env python
"""
SPHARM-PDM Population Analysis Pipeline - Corrected for Surface Meshes

Usage:
    INPUT_DIR=/path/to/meshes OUTPUT_DIR=/path/to/results DEGREE=15 \
    /path/to/Slicer --no-main-window --python-script spharmpdm_shape_descriptors_corrected.py
"""

import os
import sys
import glob
import traceback
import json
import shutil
from datetime import datetime
from pathlib import Path


def load_config():
    """Load configuration from environment or config file."""
    config = {
        'input_dir': os.environ.get("INPUT_DIR", ""),
        'output_dir': os.environ.get("OUTPUT_DIR", "spharm_batch_out"),
        'degree': int(os.environ.get("DEGREE", "15")),
        'subdivision_level': int(os.environ.get("SUBDIV_LEVEL", "10")),
        'theta_iterations': int(os.environ.get("THETA_ITER", "100")),
        'phi_iterations': int(os.environ.get("PHI_ITER", "100")),
        'file_patterns': ['*.obj', '*.vtk', '*.ply', '*.vtp', '*.stl'],
        'continue_on_error': True
    }
    return config


class ProgressTracker:
    """Track processing progress and results."""

    def __init__(self, output_dir):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.log_file = self.output_dir / 'processing_log.json'
        self.results = {
            'start_time': datetime.now().isoformat(),
            'processed': [],
            'failed': [],
            'skipped': []
        }

    def add_result(self, filepath, status, message=''):
        entry = {
            'file': str(filepath),
            'timestamp': datetime.now().isoformat(),
            'message': message
        }
        self.results[status].append(entry)
        self.save()

    def save(self):
        with open(self.log_file, 'w') as f:
            json.dump(self.results, f, indent=2)

    def finish(self):
        self.results['end_time'] = datetime.now().isoformat()
        self.results['summary'] = {
            'total': sum(len(self.results[k]) for k in ['processed', 'failed', 'skipped']),
            'successful': len(self.results['processed']),
            'failed': len(self.results['failed']),
            'skipped': len(self.results['skipped'])
        }
        self.save()
        return self.results['summary']


def convert_obj_to_vtk(obj_file, vtk_file):
    """Convert OBJ file to VTK format using Slicer."""
    try:
        success, model_node = slicer.util.loadModel(obj_file, returnNode=True)
        if not success:
            raise ValueError(f"Failed to load OBJ file: {obj_file}")

        success = slicer.util.saveNode(model_node, vtk_file)
        if not success:
            raise ValueError(f"Failed to save VTK file: {vtk_file}")

        slicer.mrmlScene.RemoveNode(model_node)
        return True
    except Exception as e:
        print(f"  ✗ Conversion failed: {e}")
        return False


def find_spharm_modules():
    """Find SPHARM-related CLI modules."""
    module_names = slicer.util.moduleNames()
    spharm_modules = {}

    # Look for specific SPHARM modules
    for name in module_names:
        name_lower = name.lower()
        if 'spharm' in name_lower or 'parametrization' in name_lower:
            if 'pdm' in name_lower or 'mesh' in name_lower:
                spharm_modules[name] = getattr(slicer.modules, name.replace(' ', '').replace('-', '').lower(), None)

    return spharm_modules


def run_spharm_on_single_mesh(input_vtk, output_dir, config):
    """Run SPHARM-PDM on a single mesh using CLI modules."""

    try:
        # Find ParaToSPHARMMesh module (the main SPHARM module for surface meshes)
        spharm_modules = find_spharm_modules()

        # Look for the right module
        para_to_spharm = None
        for module_name, module_obj in spharm_modules.items():
            if 'paratospharm' in module_name.lower() or 'mesh' in module_name.lower():
                para_to_spharm = module_obj
                break

        if not para_to_spharm:
            # Try generic SPHARM module
            try:
                para_to_spharm = slicer.modules.paratospharmmeshtool
            except:
                try:
                    para_to_spharm = slicer.modules.spharmpdm
                except:
                    raise RuntimeError("Could not find SPHARM-PDM CLI module")

        # Set up parameters for ParaToSPHARMMesh
        base_name = os.path.splitext(os.path.basename(input_vtk))[0]

        params = {
            'inputSurface': input_vtk,
            'outputDirectory': output_dir,
            'subdivLevel': config['subdivision_level'],
            'spharmDegree': config['degree'],
            'thetaIteration': config['theta_iterations'],
            'phiIteration': config['phi_iterations'],
            'medialMesh': False
        }

        print(f"    → Running SPHARM-PDM on {base_name}")

        # Run the CLI module
        import slicer.cli
        result = slicer.cli.run(para_to_spharm, None, params, wait_for_completion=True)

        if hasattr(result, 'GetStatus'):
            status = result.GetStatus()
            if status == result.Completed:
                print(f"    ✓ SPHARM completed for {base_name}")
                return True
            else:
                print(f"    ✗ SPHARM failed for {base_name} (status: {status})")
                return False
        else:
            print(f"    ✓ SPHARM completed for {base_name}")
            return True

    except Exception as e:
        print(f"    ✗ SPHARM failed: {e}")
        return False


def run_population_analysis(output_dir, config):
    """Run population analysis on SPHARM results."""

    try:
        # Find SPHARM coefficient files
        coeff_files = list(Path(output_dir).glob("*.coeff"))

        if len(coeff_files) < 2:
            print(f"    ⊘ Population analysis skipped: need at least 2 coefficient files, found {len(coeff_files)}")
            return True

        print(f"    → Running population analysis on {len(coeff_files)} shapes")

        # Try to find population analysis module
        try:
            pop_module = slicer.modules.shapepopulationviewer
        except:
            try:
                pop_module = slicer.modules.shapeanalysispopulation
            except:
                print(f"    ⊘ Population analysis module not found")
                return True

        # Set up population analysis parameters
        params = {
            'inputDirectory': output_dir,
            'outputDirectory': os.path.join(output_dir, "population_analysis")
        }

        os.makedirs(params['outputDirectory'], exist_ok=True)

        # Run population analysis
        import slicer.cli
        result = slicer.cli.run(pop_module, None, params, wait_for_completion=True)

        print(f"    ✓ Population analysis completed")
        return True

    except Exception as e:
        print(f"    ✗ Population analysis failed: {e}")
        return False


def main():
    """Main pipeline execution."""

    try:
        config = load_config()

        INPUT_DIR = config['input_dir']
        OUTPUT_DIR = config['output_dir']

        if not INPUT_DIR or not os.path.isdir(INPUT_DIR):
            print("ERROR: INPUT_DIR not set or not a directory")
            sys.exit(1)

        # Find model files
        model_files = []
        for pattern in config['file_patterns']:
            model_files.extend(glob.glob(os.path.join(INPUT_DIR, pattern)))
        model_files = sorted(model_files)

        if not model_files:
            print(f"No model files found in {INPUT_DIR}")
            sys.exit(2)

        print("=" * 70)
        print("SPHARM-PDM Population Analysis Pipeline (Surface Mesh Version)")
        print("=" * 70)
        print(f"Input directory:     {INPUT_DIR}")
        print(f"Output directory:    {OUTPUT_DIR}")
        print(f"Found models:        {len(model_files)}")
        print(f"SPHARM degree:       {config['degree']}")
        print(f"Subdivision level:   {config['subdivision_level']}")
        print("=" * 70)

        # Create shared output directory for all SPHARM results
        spharm_output_dir = os.path.join(OUTPUT_DIR, "spharm_results")
        os.makedirs(spharm_output_dir, exist_ok=True)

        # Convert to VTK if needed
        vtk_dir = os.path.join(OUTPUT_DIR, "vtk_inputs")
        os.makedirs(vtk_dir, exist_ok=True)

        tracker = ProgressTracker(OUTPUT_DIR)
        successful_files = []

        # Process each file
        for i, model_file in enumerate(model_files, 1):
            print(f"\n[{i}/{len(model_files)}] Processing: {os.path.basename(model_file)}")

            # Convert to VTK if needed
            if model_file.lower().endswith('.vtk'):
                vtk_file = model_file
            else:
                base_name = os.path.splitext(os.path.basename(model_file))[0]
                vtk_file = os.path.join(vtk_dir, f"{base_name}.vtk")

                if not convert_obj_to_vtk(model_file, vtk_file):
                    tracker.add_result(model_file, 'failed', 'Failed to convert to VTK')
                    continue

            # Run SPHARM-PDM on this mesh
            success = run_spharm_on_single_mesh(vtk_file, spharm_output_dir, config)

            if success:
                tracker.add_result(model_file, 'processed')
                successful_files.append(model_file)
            else:
                tracker.add_result(model_file, 'failed', 'SPHARM processing failed')

        # Run population analysis if we have multiple successful results
        if len(successful_files) >= 2:
            print(f"\n" + "=" * 50)
            print("RUNNING POPULATION ANALYSIS")
            print("=" * 50)
            run_population_analysis(spharm_output_dir, config)
        else:
            print(f"\nSkipping population analysis: need at least 2 successful results, got {len(successful_files)}")

        # Print summary
        summary = tracker.finish()
        print("\n" + "=" * 70)
        print("PROCESSING SUMMARY")
        print("=" * 70)
        print(f"Total input files:   {summary['total']}")
        print(f"Successfully processed: {summary['successful']} ✓")
        print(f"Failed processing:   {summary['failed']} ✗")
        print(f"Skipped files:       {summary['skipped']} ⊘")

        if summary['successful'] > 0:
            coeff_files = list(Path(spharm_output_dir).glob("*.coeff"))
            print(f"\nSPHARM Results:")
            print(f"  - Coefficient files: {len(coeff_files)}")
            print(f"  - Results directory: {spharm_output_dir}")

        print(f"\nDetailed log: {tracker.log_file}")
        print("=" * 70)

        sys.exit(0 if summary['successful'] > 0 else 1)

    except Exception as e:
        print(f"\nFATAL ERROR: {e}")
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()