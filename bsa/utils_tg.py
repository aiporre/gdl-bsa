import os

from bsa.config import Config

C = Config()
if C.torch_geometric:
    from torch_geometric.loader import DataLoader as TGDataLoader
import torch
from pytorch_metric_learning.samplers import MPerClassSampler


def get_dataloader(dataset, batch_size, num_workers, *args, **kwargs):
    # if use sampler need to compute the labels and batches
    use_sampler = kwargs.pop("use_sampler", False)
    if use_sampler:
        # get labels
        print("Using MPerClassSampler... finding labels.")
        assert (batch_size % C.descriptors[
            "num_classes"] == 0), "Batch size must be a multiple of the number of classes when using MPerClassSampler."
        labels = []
        # preload labels from file in C.training["logs"] if exists
        labels_training_fname = os.path.join(C.training["logging_dir"], "labels.txt")
        if os.path.exists(labels_training_fname):
            print(f"  Loading labels from {labels_training_fname}")
            with open(labels_training_fname, "r") as f:
                for line in f:
                    labels.append(int(line.strip()))
            if len(labels) != len(dataset):
                print(
                    f"  Warning: loaded labels length {len(labels)} does not match dataset length {len(dataset)}. Recomputing labels."
                )
                labels = []
        # if not loaded from file, compute labels
        if len(labels) == 0:
            N = len(dataset) // 10
            for i, (data, y) in enumerate(dataset):
                labels.append(y.item() if torch.is_tensor(y) else y)
                if i % N == 0:
                    print(f"  Processed {i} / {len(dataset)} samples... percentage: {i / len(dataset) * 100:.1f}%")
            print("  Finished loading labels.")
            # save labels to file for future use
            with open(labels_training_fname, "w") as f:
                for label in labels:
                    f.write(f"{label}\n")
            print(f"  Saved labels to {labels_training_fname}")

        # create sampler
        sampler = MPerClassSampler(
            labels,
            m=batch_size // C.descriptors["num_classes"],
            length_before_new_iter=len(dataset),
        )
        # check batch sise is compatible with sampler
        kwargs['sampler'] = sampler
    # set the dataloader
    if C.torch_geometric:
        train_loader = TGDataLoader(dataset, batch_size=batch_size, num_workers=num_workers, *args, **kwargs)

    else:

        train_loader = torch.utils.data.DataLoader(
            dataset, batch_size=batch_size, num_workers=1, *args, **kwargs  # , shuffle=True

        )
    return train_loader
