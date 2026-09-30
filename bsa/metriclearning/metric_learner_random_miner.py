import sys

import numpy as np
import torch
from tqdm import tqdm

from bsa.metriclearning.accuracies import KNNAccuracy
from bsa.metriclearning.distances import EuclideanDistance
from bsa.metriclearning.metric_learner import MetricLearnerBase, MetricLoss, RandomMiner
from bsa.models.geodesic.geocnn import custom_exp_scheduler


class MetricLearnerRandom(MetricLearnerBase):
    def __init__(self, model, dataset, loss_fcn=None, batch_size=16, iteration_steps=100, **kwargs):
        super().__init__()
        self.model = model
        self.dataset = dataset
        self.loss_fcn = MetricLoss() if loss_fcn is None else loss_fcn
        self.iteration_steps = iteration_steps
        self.batch_size = 16
        self.miner = RandomMiner(dataset, batch_size, iteration_steps, **kwargs)
        init_lr = kwargs['initial_lr'] if 'initial_lr' in kwargs else 0.001
        self.weight_decay = kwargs['weight_decay'] if 'weight_decay' in kwargs else 0.005
        self.optimizer = torch.optim.AdamW(
            params=self.model.parameters(), lr=init_lr, weight_decay=self.weight_decay, eps=1e-07
        )
        self.optimizer.param_groups[0]["initial_lr"] = init_lr
        self.training_history = {}
        self.best_loss = np.inf
        self.stale_counter = 0
        self.decay_rate = kwargs['decay_rate'] if 'decay_rate' in kwargs else 0.9
        self.decay_steps = kwargs['decay_steps'] if 'decay_steps' in kwargs else 50
        self.prev_steps = 0

    def train(self, epochs):
        self.prev_steps = 0
        for epoch in tqdm(epochs, desc="Training"):
            loss_epoch = self.train_loop()
            # print the epoch loss
            print(f"Epoch {epoch} Loss: {np.mean(loss_epoch):.4e}")

    def train_loop(self, epoch=0):
        step = 0
        loss_epoch = []
        for batch_indices in (pbar := tqdm(self.miner, desc="Training")):
            a = []
            p = []
            n = []
            self.optimizer.zero_grad()
            for a_index, p_index, n_index in batch_indices:
                a.append(self.dataset[a_index])
                p.append(self.dataset[p_index])
                n.append(self.dataset[n_index])
            a_emb = torch.stack([self.model(a_data[0]) for a_data in a])
            p_emb = torch.stack([self.model(p_data[0]) for p_data in p])
            n_emb = torch.stack([self.model(n_data[0]) for n_data in n])

            loss_value = self.loss_fcn(a_emb, p_emb, n_emb)
            loss_epoch.append(loss_value.item())
            pbar.set_description(f"Loss {epoch}: {loss_value:.4e}")
            loss_value.backward()
            self.optimizer.step()
            custom_exp_scheduler(
                self.optimizer,
                self.prev_steps + step,
                decay_rate=self.decay_rate,
                decay_steps=self.decay_steps)
            step += 1
        self.prev_steps = step
        loss_epoch = float(np.mean(loss_epoch))
        return {
            "epoch_loss": loss_epoch, "epoch_accuracy": 0
        }

    def validation_loop(self, val_dataset):
        self.model.eval()
        with torch.no_grad():
            val_loss = 0.
            val_accuracy = 0.
            random_miner = RandomMiner(
                val_dataset, self.batch_size, self.iteration_steps
            )
            step = 0
            for batch_indices in tqdm(random_miner, desc="Validation", total=self.iteration_steps):
                a = []
                p = []
                n = []
                for a_index, p_index, n_index in batch_indices:
                    a.append(self.dataset[a_index])
                    p.append(self.dataset[p_index])
                    n.append(self.dataset[n_index])
                a_emb = torch.stack([self.model(a_data[0]) for a_data in a])
                p_emb = torch.stack([self.model(p_data[0]) for p_data in p])
                n_emb = torch.stack([self.model(n_data[0]) for n_data in n])
                loss_value = self.loss_fcn(a_emb, p_emb, n_emb)
                val_loss += loss_value.item()
                # val_accuracy += accuracy.item()
                step += 1
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            knn = KNNAccuracy(self.model, self.dataset, device, EuclideanDistance(), k=5)
            emb_query = []
            y_query = []
            val_dataset.reset()
            for x, y in val_dataset:
                emb = self.model(x)
                emb_query.append(emb)
                y_query.append(y)
            emb_query = torch.stack(emb_query)

            # I/O
            mean_loss = val_loss / step if step > 0 else 0
            # print shapes of inputs
            mean_accuracy = knn(emb_query, y_query)
            if True:
                sys.stdout.write(
                    f" - Val.-Loss: {mean_loss} - "
                    f"Val.-Accuracy: {mean_accuracy}"
                )
        return {"val_epoch_loss": mean_loss, "val_epoch_accuracy": mean_accuracy}

    def update_dataset(self, dataset):
        self.dataset = dataset
