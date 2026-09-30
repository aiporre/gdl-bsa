import matplotlib as mpl
mpl.use("Agg")
import optuna
import argparse
import pickle
import joblib

from optuna.visualization import plot_optimization_history
from optuna.visualization import plot_slice
from optuna.visualization import plot_param_importances
from optuna.visualization import plot_parallel_coordinate


args = argparse.ArgumentParser()
args.add_argument("path_to_study", type=str, help="study pickke path")
args.add_argument("model_type", type=str, help="name of the model so your plots can diffte")

values = args.parse_args()
name = values.model_type

#study = optuna.load_study(values.path_to_study)
study = joblib.load(values.path_to_study)

print("Study name:", study.study_name)
print("Best value:", study.best_value)
print("Best params:", study.best_params)

plot_optimization_history(study).write_image(name+"_optimization_history.png")
plot_param_importances(study).write_image(name+"_param_importances.png")
plot_slice(study).write_image(name+"_slice.png")
plot_parallel_coordinate(study).write_image(name+"_parallel_coordinate.png")
