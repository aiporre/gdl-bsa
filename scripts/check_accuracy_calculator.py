import torch

from bsa.metriclearning.utils import AccuracyCalculatorV2, AccuracyCalculator
from bsa.metriclearning.accuracies import compute_precision_metrics

import pandas as pd



def run_implemented_accuracy_calculator(embeddings, labels):
    accuracy_calculator = AccuracyCalculator(include=('precision_at_1', 'precision_at_4', 'precision_at_10',
                                                      'mean_average_precision', 'r_precision', 'NMI'), device=torch.device('cpu'))
    # convert embeddings and labels to torch tensors
    embeddings = torch.from_numpy(embeddings).contiguous()
    labels = torch.from_numpy(labels).contiguous()
    # embeddings = torch.randn((10, 16)) # Example embeddings
    # labels = torch.randint(0, 5, (10,)) # Example labels
    results = accuracy_calculator.get_accuracy(embeddings, labels, embeddings, labels, ref_includes_query=True)
    return results
def run_custom_accuracy_calculator(embeddings, labels):
    accuracy_calculator = AccuracyCalculatorV2(include=('precision_at_1', 'precision_at_4', 'precision_at_10',
                                                      'mean_average_precision', 'r_precision', 'NMI'), device=torch.device('cpu'), distance_name='cosine')
    # convert embeddings and labels to torch tensors
    embeddings = torch.from_numpy(embeddings).contiguous()
    labels = torch.from_numpy(labels).contiguous()
    # embeddings = torch.randn((10, 16)) # Example embeddings
    # labels = torch.randint(0, 5, (10,)) # Example labels
    results = accuracy_calculator.get_accuracy(embeddings, labels, embeddings, labels, ref_includes_query=True)
    return results

def run_compute_precision_metrics(embeddings, labels):
    # convert embeddings and labels to torch tensors
    embeddings = torch.from_numpy(embeddings).contiguous()
    labels = torch.from_numpy(labels).contiguous()
    ks = (1, 4, 10)
    results = compute_precision_metrics(embeddings, labels, ks=ks, metric="cosine", ref_includes_query=True)
    return results


def load_embeddings_labels(emb_csv_file):
    # load a csv
    df = pd.read_csv(emb_csv_file)
    # takes te embedding column
    embedding_cols = [col for col in df.columns if col.startswith('embedding')]
    # sort by number in the column name to maintain order
    embedding_cols = sorted(embedding_cols, key=lambda x: int(x.split('_')[1]))
    X = df[embedding_cols].to_numpy()
    Y = df["label"].to_numpy()
    return X, Y

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Check Accuracy Calculator")
    parser.add_argument("emb_csv_file", type=str, help="Path to the embeddings CSV file.")
    args = parser.parse_args()
    print('Loading embeddings and labels from:', args.emb_csv_file)
    embeddings, labels = load_embeddings_labels(args.emb_csv_file)
    print(' -------------------- ')
    print(' Accuracy Calculator V1 Results this has knn fais and L2 as defaults:')
    results = run_implemented_accuracy_calculator(embeddings, labels)
    print("Accuracy Calculator Results:")
    for metric, value in results.items():
        print(f"{metric}: {value:.4f}")
    print(' -------------------- ')
    print(' Accuracy Calculator V2 Results this has custom knn and distance function:')
    results = run_custom_accuracy_calculator(embeddings, labels)
    print("Custom Accuracy Calculator Results:")
    for metric, value in results.items():
        print(f"{metric}: {value:.4f}")

    print(' -------------------- ')
    print(' Compute Precision Metrics Results this has custom knn and distance function:')
    ks = (1, 4, 10)
    metrics = run_compute_precision_metrics(embeddings, labels)
    print("Metrics (cosine, ref_includes_query=True):")
    for kind, d in metrics.items():
        print(f"{kind}:")
        for k in ks:
            print(f"  @{k}: {d[k]:.4f}")

