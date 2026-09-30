import os
import pandas as pd
import numpy as np
import tqdm
from torch.utils.data import IterableDataset

from bsa.metriclearning.metric_learner import MetricLearnerBase


def preprocess_embeddings(
        target_dir: str,
        dataset: IterableDataset,
        metric_learner: MetricLearnerBase,
        embs = None,
        labels = None,
):
    # Create target directory
    if not os.path.exists(target_dir):
        os.makedirs(target_dir)
    # predict the embeddings and save label all samples
    if embs is not None and labels is not None:
        np.save(f"{target_dir}/embeddings.npy", embs)
        np.save(f"{target_dir}/labels.npy", labels)
        return
    embs, labels = metric_learner.compute_embeddings(dataset)
    embs = embs.detach().cpu().numpy()
    labels = labels.detach().cpu().numpy()
    # save the embeddings and labels
    np.save(f"{target_dir}/embeddings.npy", embs)
    np.save(f"{target_dir}/labels.npy", labels)
