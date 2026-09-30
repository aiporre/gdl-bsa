import argparse

import os
import json


latex_match_names = {
        "p@1_split": "sP@1",
        "p@4_split": "sP@4",
        "p@10_split": "sP@10",
        "NMI_split": "NMI",
        "MAP_split": "mAP",
        "R_precision_split": "RP",
        "p@1_retrival": "P@1",
        "p@4_retrival": "P@4",
        "p@10_retrival": "P@10",
        "NMI_retrival": "NMI",
        "MAP_retrival": "mAP",
        "R_precision_retrival": "RP"
    }
def fill_latex_rows(results, model_name="Model"):
    # Optional: escape underscores for LaTeX
    safe_name = model_name.replace("_", r"\_")

    latex_rows = (
        f"         & {safe_name}                & "
        f"{results['MAP_split']:.4f}  & "
        f"{results['p@1_split']:.4f} / {results['p@4_split']:.4f} / {results['p@10_split']:.4f} & "
        f"{results['p@1_retrival']:.4f} / {results['p@4_retrival']:.4f} / {results['p@10_retrival']:.4f} & "
        f"{results['R_precision_retrival']:.4f} & "
        f"{results['NMI_retrival']:.4f} \\\\"
    )
    return latex_rows

def collect_model_results(log_dir, output_file):
    # take the traing_resutls.json from the log_dir
    results_json = os.path.join(log_dir, "testing_results.json")
    if not os.path.exists(results_json):
        raise FileNotFoundError(f"{results_json} not found.")
    # {
    #     "p@1_split": 0.432,
    #     "p@4_split": 0.403,
    #     "p@10_split": 0.39840000000000003,
    #     "NMI_split": 0.016381051017038867,
    #     "MAP_split": 0.4049540870013113,
    #     "R_precision_split": 0.3861968508539166,
    #     "p@1_retrival": 0.474,
    #     "p@4_retrival": 0.42,
    #     "p@10_retrival": 0.421,
    #     "NMI_retrival": 0.0047062565982240135,
    #     "MAP_retrival": 0.40383334606786836,
    #     "R_precision_retrival": 0.3915944433777095
    # }
    with open(results_json, "r") as f:
        results = json.load(f)
    print("Collected results:")
    for k, v in results.items():
        print(f"{k}: {v:.4f}")
    latex_row = fill_latex_rows(results, model_name=os.path.basename(log_dir))
    print("Latex row:")
    print(latex_row)
    return results, latex_row

def get_results_json(log_dir):
    results_json = os.path.join(log_dir, "testing_results.json")
    if not os.path.exists(results_json):
        results_json = os.path.join(log_dir, "0_testing_results.json")
    return results_json

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect model results from log files.")
    parser.add_argument("--log_dir", type=str, required=True, help="Directory containing log files.")
    parser.add_argument("--output_file", type=str, required=True, help="Output file to save collected results.")
    parser.add_argument("--mode", type=str, choices=["single", "multiple", "many"], default="single", help="Whether to process a single log directory or multiple subdirectories.")

    args = parser.parse_args()
    what_to_do = args.mode
    if what_to_do == "single":
        # single study runs
        collect_model_results(args.log_dir, args.output_file)
    elif what_to_do == "multiple":
        # single study runs with multiple models one run
        log_dirs = [os.path.join(args.log_dir, d) for d in os.listdir(args.log_dir) if os.path.isdir(os.path.join(args.log_dir, d))]
        with open(args.output_file, "w") as out_f:
            for log_dir in log_dirs:
                try:
                    results_json = get_results_json(log_dir)
                    if not os.path.exists(results_json):
                        print(f"Warning: {results_json} not found. Skipping.")
                        continue
                    with open(results_json, "r") as f:
                        results = json.load(f)
                    latex_row = fill_latex_rows(results, model_name=os.path.basename(log_dir))
                    out_f.write(latex_row + "\n")
                    print(f"Processed {log_dir}")
                except Exception as e:
                    print(f"Error processing {log_dir}: {e}")
    elif what_to_do == "many":
        # multiple study runs with multiple models each run I need to compute the mean and std
        study_dirs = [os.path.join(args.log_dir, d) for d in os.listdir(args.log_dir) if os.path.isdir(os.path.join(args.log_dir, d))]
        models_results = {}
        with open(args.output_file, "w") as out_f:
            for study_dir in study_dirs:
                log_dirs = [os.path.join(study_dir, d) for d in os.listdir(study_dir) if os.path.isdir(os.path.join(study_dir, d))]
                for log_dir in log_dirs:
                    try:
                        model_name = os.path.basename(log_dir).replace("adni_","").replace("_left", "")
                        results_json = get_results_json(log_dir)

                        if not os.path.exists(results_json):
                            print(f"Warning: {results_json} not found. Skipping.")
                            continue
                        with open(results_json, "r") as f:
                            results = json.load(f)
                        if model_name not in models_results:
                            models_results[model_name] = {k: [] for k in results.keys()}
                        for k, v in results.items():
                            models_results[model_name][k].append(v)
                    except Exception as e:
                        print(f"Error processing {log_dir}: {e}")
            for model_name, metrics in models_results.items():
                mean_std_results = {}
                for k, v in metrics.items():
                    mean = sum(v) / len(v)
                    std = (sum((x - mean) ** 2 for x in v) / len(v)) ** 0.5
                    mean_std_results[k] = (mean, std)
                latex_row = (
                    f"         & {model_name}                & "
                    f"{mean_std_results['MAP_split'][0]:.4f} $\\pm$ {mean_std_results['MAP_split'][1]:.4f}  & "
                    f"{mean_std_results['p@1_split'][0]:.4f} $\\pm$ {mean_std_results['p@1_split'][1]:.4f} / "
                    f"{mean_std_results['p@4_split'][0]:.4f} $\\pm$ {mean_std_results['p@4_split'][1]:.4f} / "
                    f"{mean_std_results['p@10_split'][0]:.4f} $\\pm$ {mean_std_results['p@10_split'][1]:.4f} & "
                    f"{mean_std_results['p@1_retrival'][0]:.4f} $\\pm$ {mean_std_results['p@1_retrival'][1]:.4f} / "
                    f"{mean_std_results['p@4_retrival'][0]:.4f} $\\pm$ {mean_std_results['p@4_retrival'][1]:.4f} / "
                    f"{mean_std_results['p@10_retrival'][0]:.4f} $\\pm$ {mean_std_results['p@10_retrival'][1]:.4f} & "
                    f"{mean_std_results['R_precision_retrival'][0]:.4f} $\\pm$ {mean_std_results['R_precision_retrival'][1]:.4f} & "
                    f"{mean_std_results['NMI_retrival'][0]:.4f} $\\pm$ {mean_std_results['NMI_retrival'][1]:.4f} \\\\"
                )
                out_f.write(latex_row + "\n")
                print(f"Processed model {model_name}")
    else:
        raise ValueError(f"Unknown mode: {what_to_do}")