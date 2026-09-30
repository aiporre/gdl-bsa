# this is an script to compute shape descriptors for a set of shapes
import shutil
import time
import os
from pathlib import Path
from typing import Any


from bsa.config import Config, read_config
import torch
# import pandas as pd
import tqdm
import shapeworks as sw
import numpy as np
import glob

import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed, ThreadPoolExecutor
import argparse

# from numba.core.typing.arraydecl import numpy_version

# HARDCODES VARIABLES OLD SKOOL HAHAH
# CONFIG_FILE = Path("./configs/adni_configurations1/hippocampus_adni_shapeworks.ini")
# CONFIG_FILE = Path("./hippocampus_adni.ini")
# ACTIVATE_CNT = False
# CONTINUE_OPT = False
# leave 5 cores free
# WORKERS = 2
# BATCH_SIZE = 100
parser = argparse.ArgumentParser(description="Compute shape descriptors using ShapeWorks.")
parser.add_argument("--config_file", type=str, required=True, help="Path to the configuration file.")
parser.add_argument("--output_dir", type=str, default="/path/to/logs/shapeworks/adni_1", help="Output directory for shape descriptors.")
parser.add_argument("--activate_cnt", action="store_true", help="Activate count limit for testing.")
parser.add_argument("--continue_opt", action="store_true", help="Continue optimization from previous run.")
parser.add_argument("--workers", type=int, default=4, help="Number of worker threads to use.")
parser.add_argument("--batch_size", type=int, default=100, help="Batch size for processing subjects.")
args = parser.parse_args()
CONFIG_FILE = args.config_file
ACTIVATE_CNT = args.activate_cnt
CONTINUE_OPT = args.continue_opt
WORKERS = args.workers
BATCH_SIZE = args.batch_size
OUTPUT_DIR = args.output_dir
print('WORKERS used:', WORKERS)
config = read_config(CONFIG_FILE)
C = Config()
C.set_config(config)
data_dir = C.training["data_dir"]
PATH_MESHES = Path(C.dataset_config["registration_path"])
print(C)
preproces_zip = Path(data_dir + ".zip")
device = torch.device("cpu")
from bsa.datasets.hipp_data_set import HippDataset as DSet

dataset = DSet(preproces_zip, device=device, batch_size=0, set_type=0, shuffle=False, num_workers=0, batch_channel=False)
dataset_pred = DSet(preproces_zip, device=device, batch_size=0, set_type=2, shuffle=False, num_workers=0, batch_channel=False)
print(" dic of file indices")
# print(dataset.dict_file_idx)
print("lenth of dataset", len(dataset))


def find_meshes(base_path=None):
    """
    Find all mesh files in the given base_path (or the global PATH_MESHES).
    Returns a list of Path objects.
    """
    base = base_path or PATH_MESHES
    meshs = [base / m for m in dataset.get_mesh_files(with_actual_indices=True)]
    return meshs


def find_meshes_pred(base_path=None):
    base = base_path or PATH_MESHES
    meshs = [base / m for m in dataset_pred.get_mesh_files(with_actual_indices=True)]
    return meshs


a = find_meshes()
print("files in dataset training", len(a))
print(a[:10])

a = find_meshes_pred()
print("files in dataset test", len(a))
print(a[:10])


def find_bounding_box(coords):
    """

    :param coords:  x,y and z coordinates of the mesh as Nx3 numpy array
    :return:
    """
    x, y, z = coords[:, 0], coords[:, 1], coords[:, 2]
    min_x, max_x = np.min(x), np.max(x)
    min_y, max_y = np.min(y), np.max(y)
    min_z, max_z = np.min(z), np.max(z)
    lower_coord = np.array([min_x, min_y, min_z])
    upper_coord = np.array([max_x, max_y, max_z])
    return lower_coord, upper_coord


def process_mesh(mesh, groomed_dir, i):
    # Accept either str or Path, but work with Path internally
    mesh = Path(mesh)
    groomed_dir = Path(groomed_dir)
    m_id = mesh.stem
    shape_name = f"shape_{m_id}_{i}"
    gm_out_path = groomed_dir / f"{shape_name}.vtk"
    if gm_out_path.exists():
        print(f"groomed mesh {gm_out_path} already exists, skipping grooming.")
        return str(gm_out_path)
    shape = sw.Mesh(str(mesh))
    xyz = shape.points()
    lower, upper = find_bounding_box(xyz)
    # measure diagonal
    diag = np.linalg.norm(upper - lower)
    # scale to range of 0 to 100
    k = 100.0 / max([diag, 1e-5])
    shape.translate([float(-c) for c in lower])
    shape.scale([k, k, k])
    gm = shape.smooth(iterations=50, relaxation=0.1)
    gm = gm.remesh(numVertices=2000, adaptivity=0.1)
    gm.write(str(gm_out_path))
    return str(gm_out_path)

def compute_unique_id_from_list(input_list):
    """
    Compute a unique identifier for a list of items by hashing their string representations.
    """
    import hashlib

    # Convert each item to its string representation and concatenate them
    concatenated_str = ''.join(str(item) for item in input_list)

    # Compute the SHA256 hash of the concatenated string
    unique_id = hashlib.sha256(concatenated_str.encode()).hexdigest()

    return unique_id


# this si the training function
# TODO: I need evaluation and testing.
def run_batch(subjects, output_dir, batch_id, parameters):
    # takes the subjects as subset of the project and creates a porject the run optimization
    print("run_batch", batch_id, "with subjects", len(subjects))
    print(">>>>>>>>> running batch from dir ", batch_id," - ", Path.cwd())
    prj = sw.Project()
    prj.set_subjects(subjects)
    prj.set_parameters("optimize", parameters)

    #batch_dir = Path(output_dir) / f"batch_{batch_id:05d}"
    batch_dir = Path(output_dir)
    # create a lock file
    lock_file = batch_dir / f"batch_{batch_id:05d}_optimization.lock"
    if lock_file.exists():
        print(f"Batch {batch_id} is already being processed by another instance. Skipping.")
        return None

    print(f">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>> Created lock file for batch {batch_id} at {lock_file}")
    #batch_dir.mkdir(parents=True, exist_ok=True)
    # check the ids of the the particles
    finished_opt_file = batch_dir/ f"batch_{batch_id:05d}_optimization_finished.txt"
    print(">>>>>>>>>>>>>>>>>>>>>> check if is computed!! finished_opt_file", finished_opt_file)
    if finished_opt_file.exists():
        _particle_dir = batch_dir / f"shape_pca_project_batch_{batch_id:05d}_particles"
        _particle_files = [str(f) for f in sorted(_particle_dir.glob("*_local.particles"))]
        particle_id_num = compute_unique_id_from_list(_particle_files)
        # read id from file
        with open(finished_opt_file, "r") as f:
            saved_id = f.read().strip()
        if saved_id == particle_id_num:
            print(f"Batch {batch_id} optimization already finished with matching ID, skipping optimization.")
            return _particle_files

    # create the lock file
    with open(lock_file, "w") as f:
        f.write("lock")
    # save project
    prj_file = batch_dir / f"shape_pca_project_batch_{batch_id:05d}.swproj"
    prj.save(str(prj_file))
    print(f"Project file saved to {prj_file}")

    #  run optimization
    opt = sw.Optimize()
    opt.SetUpOptimize(prj)

    start_time = time.time()
    print("\nRunning optimization...\n")
    opt.Run()
    end_time = time.time()
    print("\nOptimization complete.\n")
    print(f"Optimization took {end_time - start_time:.2f} seconds.")


    # return te particle files
    particle_dir = batch_dir / f"shape_pca_project_batch_{batch_id:05d}_particles"
    particle_files = [str(f) for f in sorted(particle_dir.glob("*_local.particles"))]
    # compute the unique id
    particle_id_num = compute_unique_id_from_list(particle_files)
    # save the id to a file
    with open(finished_opt_file, "+w") as f:
        f.write(particle_id_num)
        print("saved particle id num to file", particle_id_num)
        print('finished optimization for batch', batch_id, " at ", finished_opt_file)
    # delete lock file
    if lock_file.exists():
        lock_file.unlink()
    print('done batch', batch_id)
    return particle_files


def compute_shape_descriptor(meshes, output_dir, continue_opt=True, workers=WORKERS, batch_size=BATCH_SIZE):
    """
    Compute shape descriptors for a list of meshes and save them to a file csv
    """
    smooth_meshes = []
    mesh_name_id = []
    cnt = 1
    meshes = sorted(meshes)
    # save the groomed meshes
    groomed_dir = Path(output_dir) / "groomed_meshes"
    groomed_dir.mkdir(parents=True, exist_ok=True)
    gm_files = []
    # mesh id is the name without the path and extension
    with ProcessPoolExecutor(max_workers=workers) as executor:
        # executor.map preserves input order
        results = list(
            tqdm.tqdm(
                executor.map(process_mesh, meshes, [groomed_dir] * len(meshes), range(len(meshes))),
                total=len(meshes),
                desc="processing meshes",
            )
        )

    for gm in results:
        gm_files.append(gm)

    print("gm_files", len(gm_files))
    if gm_files:
        print("gm one file", gm_files[0])

    # try to find if there are particles already
    particle_dir = Path(output_dir) / "shape_pca_project_particles"
    gm_to_particle = {}
    if continue_opt and particle_dir.exists():
        print("particle_dir exists, preloading then in the optimization", particle_dir)
        particle_files = sorted([str(p) for p in particle_dir.glob("*_local.particles")])
        for p in particle_files:
            gm_name = Path(p).name.replace("_local.particles", ".vtk")
            gm_to_particle[gm_name] = p
    print("gm_to_particle", len(gm_to_particle))
    # setting the subject as in the example ellipses
    subjects = []
    number_domains = 1
    for i in range(len(gm_files)):
        subject = sw.Subject()
        subject.set_number_of_domains(number_domains)
        subject.set_groomed_filenames([str(gm_files[i])])
        if continue_opt:
            _x = Path(gm_files[i]).name
            if _x in gm_to_particle:
                _particle_files = [gm_to_particle[_x]]
                subject.set_local_particle_filenames(_particle_files)
                subject.set_world_particle_filenames(_particle_files)
        subjects.append(subject)

    parameters = sw.Parameters()
    parameter_dict = {
        "number_of_particles": 128,  # i need to experiment here
        "use_normals": 1,
        "normals_strength": 10.0,
        "checkpointing_interval": 1000,
        "keep_checkpoints": 0,
        "iterations_per_split": 1000,
        "optimization_iterations": 2000,
        "starting_regularization": 1000.0,
        "ending_regularization": 10.0,
        "relative_weighting": 1.0,
        "initial_relative_weighting": 0.05,
        "procrustes_interval": 10,
        "procrustes_scaling": 0,
        "save_init_splits": 0,
        "verbosity": 1,
        "multiscale": True,
        "multiscale_particles": 32,
        "narrow_band": 4,
    }
    if continue_opt:
        parameter_dict["procrustes"] = 0
        parameter_dict["procrustes_scaling"] = 0
    # place the parameters in the sw.Parameters object
    for key, value in parameter_dict.items():
        parameters.set(key, sw.Variant([value]))
    skip_pca = False
    if workers == 1:
        particle_files = run_optimization(output_dir, parameters, subjects)
    else:
        # run in batches:
        subject_batches = []
        all_particle_files = []
        print("---------->>. batch_size:", batch_size)
        for i in range(int(np.ceil(len(subjects) / batch_size))):
            N = min(len(subjects), (i + 1) * batch_size)
            subject_batches.append(subjects[i * batch_size : N])
        print("number of batches to run:", len(subject_batches), " from", len(subjects), " subjects")
        # Process batches in parallel using ThreadPoolExecutor

        org_dir = Path.cwd()
        print('change to output dir', output_dir)
        os.chdir(str(output_dir))
        print('start batch processing with batches/workers:', min(len(subject_batches), workers))
        with ThreadPoolExecutor(max_workers=min(len(subject_batches), workers)) as executor:
            futures = []
            for batch_id, batch_subjects in enumerate(subject_batches):
                print("launch batch processing: ", batch_id, " with ", len(batch_subjects), " subjects")
                future = executor.submit(run_batch, batch_subjects, output_dir, batch_id, parameters)
                futures.append(future)

            # Collect results
            for future in tqdm.tqdm(as_completed(futures), total=len(futures), desc="Processing batches"):
                batch_particles = future.result()
                if batch_particles is None:
                    skip_pca = True
                    print("One of batches is running on a different node, skipping PCA computation.")
                else:
                    all_particle_files.extend(batch_particles)
            # complete list of particle files
            combined_dir = Path(output_dir) / "shape_pca_project_particles"
            combined_dir.mkdir(parents=True, exist_ok=True)
            # move (rename) the particle files to the combined dir
            for pf in all_particle_files:
                base_name = Path(pf).name
                dest_path = combined_dir / base_name
                if not dest_path.exists():
                    shutil.copyfile(pf, str(dest_path))
            particle_files = sorted([str(f) for f in combined_dir.glob("*_local.particles")])
        print('back to org dir', org_dir)
        os.chdir(str(org_dir))
    # Step 4: PCA Analysis
    if not skip_pca:
        for i, a in enumerate(particle_files):
            print("i", i, "--- ", a)
        gen_pca_output(output_dir, particle_files)


def run_optimization(output_dir, parameters, subjects: list[sw.Subject]) -> list[str]:
    # setting the project
    project = sw.Project()
    project.set_subjects(subjects)
    project.set_parameters("optimize", parameters)
    # sve poj
    project_file = Path(output_dir) / "shape_pca_project.swproj"
    project.save(str(project_file))
    print(f"Project file saved to {project_file}")

    # run optimiztion with out the gui
    # change to the output dir
    org_dir = Path.cwd()
    os.chdir(str(output_dir))
    opt = sw.Optimize()
    opt.SetUpOptimize(project)

    start_time = time.time()
    print("\nRunning optimization...\n")
    opt.Run()
    end_time = time.time()
    print("\nOptimization complete.\n")
    print(f"Optimization took {end_time - start_time:.2f} seconds.")
    # come back to the original dir
    os.chdir(str(org_dir))

    particle_dir = Path(output_dir) / "shape_pca_project_particles"
    particle_dir.mkdir(parents=True, exist_ok=True)
    particle_files = sorted([str(f) for f in particle_dir.glob("*_local.particles")])
    return particle_files


def gen_pca_output(output_dir, particle_files):
    print("\nAnalysis - ShapeWorks PCA Python API\n")
    particle_files = [str(p) for p in particle_files]
    particle_data = sw.ParticleSystem(particle_files)
    print("particle_data", particle_data)
    shape_stats = sw.ParticleShapeStatistics()
    # Calculate the PCA for the read particle system
    shape_stats.PCA(particleSystem=particle_data, domainsPerShape=1)
    # Calculate the loadings
    shape_stats.principalComponentProjections()
    pca_loadings = shape_stats.pcaLoadings()

    print("\nThe sample size of the dataset is : ", shape_stats.sampleSize())
    print("\nThe dimensions of the dataset are : ", shape_stats.numDims())

    # Calculate the variance explained by each mode using the eigen values
    eigen_values = np.array(shape_stats.eigenValues())
    explained_variance = sorted((eigen_values / sum(eigen_values)), reverse=True)
    explained_variance = np.array(explained_variance) * 100

    # Cummulative variance
    cumulative_variance = np.array(shape_stats.percentVarByMode()) * 100
    # Extract the eigen vectors
    eigen_vectors = np.array(shape_stats.eigenVectors())

    # Save results
    print("\nSaving the PCA loadings and eigen vectors in the directory : " + str(output_dir))
    outp = Path(output_dir)
    np.savetxt(outp / "pca_loadings.txt", pca_loadings)
    np.savetxt(outp / "pca_eigen_vectors.txt", eigen_vectors)
    np.savetxt(outp / "explained_variance.txt", explained_variance)
    np.savetxt(outp / "cumulative_variance.txt", cumulative_variance)
    np.savetxt(outp / "eigen_values.txt", eigen_values)
    print("done")
    plot_output_dir = outp / "plots"
    plot_output_dir.mkdir(parents=True, exist_ok=True)
    # Ensure the directory path ends with a slash for the plotting API expecting a string path
    plot_output_dir_str = str(plot_output_dir)
    if not plot_output_dir_str.endswith("/"):
        plot_output_dir_str += "/"
    sw.plot.pca_loadings_violinplot(pca_loadings, cumulative_variance, plot_output_dir_str)
    sw.plot.plot_pca_metrics(cumulative_variance, explained_variance, plot_output_dir_str)


def process_mesh_2(mesh, groomed_dir, i):
    mesh = Path(mesh)
    groomed_dir = Path(groomed_dir)
    mesh_id = mesh.stem
    shape_name = f"shape_{mesh_id}_{i}"
    gm_out_path = groomed_dir / f"{shape_name}.vtk"
    if gm_out_path.exists():
        print("gm_out_path exists, skipping", gm_out_path)
        return str(gm_out_path), str(mesh)
    shape = sw.Mesh(str(mesh))
    gm = shape.remesh(numVertices=5000, adaptivity=0.1)
    gm = gm.smooth(iterations=50, relaxation=0.1)

    gm.write(str(gm_out_path))

    return str(gm_out_path), str(mesh)


def fix_domains_shape_descriptors(meshes, output_dir, training_dir, training_meshes, workers=WORKERS, batch_size=BATCH_SIZE):
    """
    meshes found

    :param meshes: path the meshes for prediction
    :param output_dir: directory where predictions are saved
    :param training_dir: directory with training data
    :param training_meshes: path the training meshes originally used for fitting the first particles
    :return:
    """
    output_dir = Path(output_dir)
    training_dir = Path(training_dir)
    shape_model_dir = training_dir / "shape_pca_project_particles"
    # find the mean shape
    sw.utils.findMeanShape(str(shape_model_dir))
    mean_shape_path = shape_model_dir / "meanshape_local.particles"
    # now use the fixed particles with the mean
    fixed_local_particles = sorted([str(p) for p in shape_model_dir.glob("*_local.particles")])
    # remove the meanshape_local.particles
    fixed_local_particles = [f for f in fixed_local_particles if "meanshape_local.particles" not in f]
    print("------->>>>>>>> FIXED LOCAL PARTICLES LIST........", fixed_local_particles)
    all_local_particles = fixed_local_particles + [str(mean_shape_path)] * 4

    smooth_meshes = []
    meshes = sorted(meshes)
    meshes_processed = []
    cnt = 1
    gm_files = []
    shape_names = []

    # save the groomed meshes
    groomed_dir = output_dir / "groomed_meshes"
    groomed_dir.mkdir(parents=True, exist_ok=True)

    with ProcessPoolExecutor(max_workers=WORKERS) as executor:
        results = list(
            tqdm.tqdm(
                executor.map(process_mesh_2, meshes, [groomed_dir] * len(meshes), range(len(meshes))),
                total=len(meshes),
                desc="processing meshes",
            )
        )

    for gm, mesh in results:
        gm_files.append(gm)
        meshes_processed.append(mesh)
        cnt += 1

    # now sav

    print("gm_files", gm_files[0])
    print("created groomed_dir", groomed_dir, " wuith gm file = ", len(gm_files))

    # -------------------- here the predition statys
    #                                    (pred)
    # create a new project in the outputdir
    project_location = output_dir
    # fill the subjects
    subjects = []
    # Add current shape model (e.g. fixed subjects)
    training_meshes = sorted(training_meshes)
    training_meshes_processed = []
    training_groomed_meshes = []
    print("len training_meshes", len(training_meshes))
    for i in range(len(training_meshes)):
        _gm_fname = training_dir / "groomed_meshes" / f"shape_{i}.vtk"
        if _gm_fname.exists():
            training_meshes_processed.append(training_meshes[i])
            training_groomed_meshes.append(str(_gm_fname))
    print("len training_meshes", len(training_meshes_processed))
    print("len of gromms", len(training_groomed_meshes))

    # set the fixed particles in order
    for i in range(len(training_meshes_processed)):
        subject = sw.Subject()
        _org_mesh_files = [str(training_meshes_processed[i])]
        _groomed_mesh_files = [training_groomed_meshes[i]]
        _particle_files = [fixed_local_particles[i]]
        subject.set_original_filenames(_org_mesh_files)
        subject.set_groomed_filenames(_groomed_mesh_files)
        subject.set_local_particle_filenames(_particle_files)
        subject.set_world_particle_filenames(_particle_files)
        subject.set_extra_values({"fixed": "yes"})
        subjects.append(subject)

    if workers == 1:
        # add new shapes i.e. the prediction meshes
        for i in range(len(meshes_processed)):
            subject = sw.Subject()
            _org_mesh_files = [meshes_processed[i]]
            _groomed_mesh_files = [gm_files[i]]
            # here just the avg
            _particle_files = [str(mean_shape_path)]
            subject.set_original_filenames(_org_mesh_files)
            subject.set_groomed_filenames(_groomed_mesh_files)
            subject.set_local_particle_filenames(_particle_files)
            subject.set_world_particle_filenames(_particle_files)
            subject.set_extra_values({"fixed": "no"})
            subjects.append(subject)

        run_prediction(output_dir, subjects)
    else:
        # run in batches
        subject_batches = []
        all_particle_files = []
        # batch only the new meshes aka prediction meshes
        prediction_subjects = []
        for i in range(len(meshes_processed)):
            subject = sw.Subject()
            _org_mesh_files = [meshes_processed[i]]
            _groomed_mesh_files = [gm_files[i]]
            # here just the avg
            _particle_files = [str(mean_shape_path)]
            subject.set_original_filenames(_org_mesh_files)
            subject.set_groomed_filenames(_groomed_mesh_files)
            subject.set_local_particle_filenames(_particle_files)
            subject.set_world_particle_filenames(_particle_files)
            subject.set_extra_values({"fixed": "no"})
            prediction_subjects.append(subject)
        # now create batches only for the prediction subjects
        for i in range(int(np.ceil(len(prediction_subjects) / batch_size))):
            N = min(len(prediction_subjects), (i + 1) * batch_size)
            batch_subjects = subjects + prediction_subjects[i * batch_size : N]
            subject_batches.append(batch_subjects)
        print("number of batches to run:", len(subject_batches), " from", len(prediction_subjects), " prediction subjects")
        # Process batches in parallel using ThreadPoolExecutor
        org_dir = Path.cwd()
        print('change to output dir', output_dir)
        os.chdir(str(output_dir))
        skip_pca = False
        print('start batch processing with batches/workers:', min(len(subject_batches), workers))
        with ThreadPoolExecutor(max_workers=min(len(subject_batches), workers)) as executor:
            futures = []
            for batch_id, batch_subjects in enumerate(subject_batches):
                print("launch batch processing: ", batch_id, " with ", len(batch_subjects), " subjects")
                future = executor.submit(run_batch, batch_subjects, output_dir, batch_id, sw.Parameters())
                futures.append(future)

            # Collect results
            for future in tqdm.tqdm(as_completed(futures), total=len(futures), desc="Processing batches"):
                batch_particles = future.result()
                if batch_particles is None:
                    skip_pca = True
                    print("One of batches is running on a different node, skipping PCA computation.")
                else:
                    all_particle_files.extend(batch_particles)
            # complete list of particle files
            combined_dir = Path(output_dir) / "shape_pca_project_pred_particles"
            combined_dir.mkdir(parents=True, exist_ok=True)
            # move (rename) the particle files to the combined dir
            for pf in all_particle_files:
                base_name = Path(pf).name
                dest_path = combined_dir / base_name
                if not dest_path.exists():
                    shutil.copyfile(pf, str(dest_path))
            particle_files = sorted([str(f) for f in combined_dir.glob("*_local.particles")])
        print('back to org dir', org_dir)
        os.chdir(str(org_dir))
        # Step 4: PCA Analysis
        if not skip_pca:
            for i, a in enumerate(particle_files):
                print("i", i, "--- ", a)
            gen_pca_output(output_dir, particle_files)



def run_prediction(output_dir: Path, subjects: list[Any]):
    # --> now the project
    project = sw.Project()
    project.set_subjects(subjects)
    parameters = sw.Parameters()
    # Create a dictionary for all the parameters required by optimization
    parameter_dictionary = {
        "number_of_particles": 128,
        "use_normals": 1,
        "normals_strength": 10.0,
        "checkpointing_interval": 1000,
        "keep_checkpoints": 0,
        "iterations_per_split": 1000,
        "optimization_iterations": 1000,
        "starting_regularization": 1000,
        "ending_regularization": 0.1,
        "relative_weighting": 1.0,
        "initial_relative_weighting": 0.05,
        "procrustes_interval": 10,
        "procrustes_scaling": 0,
        "save_init_splits": 0,
        "verbosity": 1,
        "multiscale": "true",
        "multiscale_particles": 32,
        "narrow_band": 4,
    }

    # place the parameters in the sw.Parameters object
    for key in parameter_dictionary:
        parameters.set(key, sw.Variant(parameter_dictionary[key]))

    project.set_parameters("optimize", parameters)

    # Set studio parameters
    studio_dictionary = {
        "show_landmarks": 0,
        "tool_state": "analysis",
    }

    studio_parameters = sw.Parameters()
    for key in studio_dictionary:
        studio_parameters.set(key, sw.Variant(studio_dictionary[key]))
    project.set_parameters("studio", studio_parameters)

    project_file = output_dir / "shape_pca_project_pred.swproj"
    project.save(str(project_file))
    print("Project file saved to {}".format(project_file))

    # Run optimization
    org_dir = Path.cwd()
    os.chdir(str(output_dir))
    opt = sw.Optimize()
    opt.SetUpOptimize(project)
    print("\nRunning optimization...\n")
    opt.Run()
    print("\nOptimization complete.\n")
    # come back to the original dir
    os.chdir(str(org_dir))

    # For direct usage, get particles from optimizer and save locally if needed
    particle_dir = output_dir / Path(project_file).name.replace(".swproj", "_particles")
    particle_dir.mkdir(parents=True, exist_ok=True)
    particle_files = sorted([str(p) for p in particle_dir.glob("*_local.particles")])
    print("\nStep 4. PCA Analysis")
    print("partivle files")
    gen_pca_output(output_dir, particle_files)


def main():
    """
    Main function to compute shape descriptors for a set of meshes.
    """
    # find all meshes in the path
    meshes = find_meshes(PATH_MESHES)
    meshes = meshes[:10] if ACTIVATE_CNT else meshes

    print(f"Found {len(meshes)} meshes for training.")

    # compute shape descriptors and save them to a csv file
    _output_dir_global = Path(OUTPUT_DIR).resolve()
    # output_dir = Path("/path/to/logs/shapeworks/adni_2/shape_descriptors_pca_output").resolve() # this is the training dir
    output_dir = _output_dir_global / "shape_descriptors_pca_output"
    output_dir.mkdir(parents=True, exist_ok=True)
    compute_shape_descriptor(meshes, output_dir, continue_opt=CONTINUE_OPT, workers=WORKERS, batch_size=BATCH_SIZE)
    print(f"Shape descriptors saved to {output_dir}")
    # ------------------- prediction
    meshes_pred = find_meshes_pred(PATH_MESHES)
    meshes_pred = meshes_pred[:10] if ACTIVATE_CNT else meshes_pred
    print(f"found {len(meshes_pred)} meshes for prediction.")
    # output_dir_pred = Path("/path/to/logs/shapeworks/adni_1/preds").resolve()  # this is the training dir
    output_dir_pred = _output_dir_global / "preds"
    output_dir_pred.mkdir(parents=True, exist_ok=True)
    fix_domains_shape_descriptors(meshes_pred, output_dir_pred, output_dir, meshes, workers=WORKERS, batch_size=BATCH_SIZE)
    print(f"Shape descriptors saved to {output_dir_pred}")


if __name__ == "__main__":
    main()
