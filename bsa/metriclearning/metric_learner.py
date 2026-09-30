# base class for the metric learner
import os
import random

import pandas as pd
from pytorch_metric_learning.losses import BaseMetricLossFunction
from pytorch_metric_learning.reducers import AvgNonZeroReducer
from torch.utils.data import Dataset
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from bsa.config import Config
from bsa.metriclearning.utils import PCAprojection, plot_embeddings, fig2img, log_gradients, get_distance_function, \
    get_miner, AccuracyCalculator
from bsa.metriclearning.utils import get_loss_fcn, UMapProjection, ICAProjection

C = Config()
from bsa.metriclearning.Testers import FaustTester
from bsa.metriclearning.accuracies import KNNAccuracy
from bsa.metriclearning.distances import LpDistance, EuclideanDistance
from bsa.metriclearning.miners import DataMiner
from bsa.models.geodesic.geocnn import custom_exp_scheduler
# TODO: implement the pytorch metric learning internally
from pytorch_metric_learning import testers
from pytorch_metric_learning.utils.loss_and_miner_utils import convert_to_triplets
from bsa.utils_tg import get_dataloader

if C.torch_geometric:
    from bsa.metriclearning.Testers import TGTester

import matplotlib.pyplot as plt
from itertools import cycle
import torch, numpy as np
from torch.cuda.amp import autocast, GradScaler

class RandomMiner(DataMiner):
    def __init__(self, dataset, batch_size, iteration_steps, **kwargs):
        super().__init__(iteration_steps, **kwargs)
        self.batch_size = batch_size
        self.dataset = dataset
        self.label_and_indices = {}
        self.labels_available = []
        self.__map_labels()

    def __map_labels(self):

        def add_new(i, l):
            if l in self.label_and_indices:
                self.label_and_indices[l].append(i)
            else:
                self.label_and_indices[l] = [i]

        for i, (x, y) in tqdm(enumerate(self.dataset), desc="Mapping labels", total=len(self.dataset)):
            # check if the shape is 0-d tensor
            if len(y.shape) == 0:
                y = y.unsqueeze(0)
                add_new(i, y)

            for ii, l in enumerate(y):
                if isinstance(l, torch.Tensor):
                    l = l.item()
                add_new(ii + i, l)
        self.labels_available = list(self.label_and_indices.keys())

    def get_batch(self) -> list:
        batch = []
        for _ in range(self.batch_size):
            label = random.choice(self.labels_available)
            anchor_index = random.choice(self.label_and_indices[label])
            list_without_anchor_index = self.label_and_indices[label].copy()
            list_without_anchor_index.remove(anchor_index)
            positive_index = random.choice(list_without_anchor_index)
            labels_without_anchor = self.labels_available.copy()
            labels_without_anchor.remove(label)
            negative_label = random.choice(labels_without_anchor)
            negative_index = random.choice(self.label_and_indices[negative_label])
            batch.append((anchor_index, positive_index, negative_index))
        return batch


class MetricLoss:
    def __init__(self, distance_fcn: str = 'L2', delta=0.5, margin=2):
        self.delta = delta
        self.margin = margin
        if distance_fcn == 'L2':
            distance_fcn = LpDistance()
        self.distance_fcn = distance_fcn

    def __call__(self, a, p, n):
        dp = self.distance_fcn.distance_pair(a, p)
        dn = self.margin - self.distance_fcn.distance_pair(a, n)
        loss = self.delta * dp + (1 - self.delta) * torch.relu(dn)
        loss = loss.sum()
        return loss


class TripletLossDelta(BaseMetricLossFunction):
    def __init__(self, delta=0.5, margin=0.2, distance_fcn: str = 'L2', **kwargs):
        super().__init__(**kwargs)
        self.delta = delta
        self.margin = margin
        if distance_fcn == 'L2':
            distance_fcn = LpDistance()
        self.distance_fcn = distance_fcn
        self.add_to_recordable_attributes(list_of_names=["delta", "margin"], is_stat=False)

    def compute_loss(self, embeddings, labels, indices_tuple, ref_emb, ref_labels):
        if labels is None and indices_tuple is None:
            raise ValueError("Either labels or indices_tuple must be provided")
        indices_tuple = convert_to_triplets(
            indices_tuple, labels, ref_labels, t_per_anchor="all"
        )
        anchor_idx, positive_idx, negative_idx = indices_tuple
        if len(anchor_idx) == 0:
            return self.zero_losses()
        mat = self.distance(embeddings, ref_emb)
        dp = mat[anchor_idx, positive_idx]
        dn = mat[anchor_idx, negative_idx]
        dn = self.margin - dn
        loss = self.delta * dp + (1 - self.delta) * torch.relu(dn)
        return {
            "loss": {
                "losses": loss,
                "indices": indices_tuple,
                "reduction_type": "triplet",
            }
        }

    def get_default_reducer(self):
        return AvgNonZeroReducer()


class MetricLearnerBase:
    def train(self, epochs):
        pass

    def train_loop(self):
        pass

    def validation_loop(self, val_dataset, epoch=0, train_dataset=None):
        pass

    def update_dataset(self, dataset):
        pass

    def compute_embeddings(self, target_dataset):
        pass


class EmbeddingDataset(Dataset):
    def __init__(self, embeddings, labels):
        self.embeddings = embeddings
        self.labels = labels

    def __len__(self):
        return len(self.embeddings)

    def __getitem__(self, idx):
        return self.embeddings[idx], self.labels[idx]

# class CustomKNN:
#     def __init__(self, distance, batch_size=None):
#         if batch_size:
#             self.distance = BatchedDistance(distance, batch_size=batch_size)
#         else:
#             self.distance = distance
#
#     def __call__(self, query, k, reference, ref_includes_query=False):
#         if ref_includes_query:
#             k = k + 1
#         get_largest = self.distance.is_inverted
#         if isinstance(self.distance, BatchedDistance):
#             device = query.device
#             distances = torch.zeros(len(query), k, device=device)
#             indices = torch.zeros(len(query), k, device=device, dtype=torch.long)
#             self.distance.iter_fn = get_topk(distances, indices, k, get_largest)
#             self.distance(query, reference)
#         else:
#             mat = self.distance(query, reference)
#             distances, indices = torch.topk(mat, k, largest=get_largest, dim=1)
#         return return_results(distances, indices, ref_includes_query)


class MetricLearner(MetricLearnerBase):
    def __init__(self, model, dataset, device, loss_fcn=None, batch_size=16, iteration_steps=100, in_images=False,
                 **kwargs):
        super().__init__()
        self.model = model
        self.dataset = dataset
        self.device = device
        self.loss_fcn = MetricLoss() if loss_fcn is None else loss_fcn
        self.iteration_steps = iteration_steps
        self.batch_size = batch_size
        self.grad_accum_steps = kwargs.get('grad_accum_steps', 1)
        # TODO: refactor too many distance functions
        # distance = distances.LpDistance(normalize_embeddings=False, p=2)
        # distance = distances.CosineSimilarity()
        # #self.distance = 'L2'
        # self.distance = 'cosine'
        # #self.distance_fcn = EuclideanDistance()
        # self.distance_fcn = CosineDistance()
        distance_name = C.training.get('distance')  # TODO this onw in config.ini
        kwargs['normalize_embeddings'] = False
        self.distance_fcn = get_distance_function(distance_name, **kwargs)
        # MARGIN = 0.2 #TODO: make this configurable: THIS IS FOR geoconv
        # MARGIN = 0.5  #TODO: make this configurable: THIS IS FOR geoconv margin 1
        # MARGIN = 0.000051 # this for pointnet 
        # MARGIN = 0.0001 #TODO: make this configurable
        # self.loss = losses.TripletMarginLoss(margin=MARGIN, distance=self.distance_fcn, reducer=reducer)
        loss_name = C.training.get('loss')
        self.loss = get_loss_fcn(loss_name, self.distance_fcn, **kwargs)
        # self.loss = losses.TripletMarginLoss(margin=MARGIN, distance=distance, reducer=reducer)
        # self.loss = TripletLossDelta(margin=MARGIN, distance=distance, reducer=reducer)
        miner_name = C.training.get('miner')
        self.miner = get_miner(miner_name, self.distance_fcn, **kwargs)
        self.use_miner = C.training['miner_args']['use_miner'] if 'use_miner' in C.training['miner_args'] else True
        self.use_sampler = C.training['miner_args']['use_sampler'] if 'use_sampler' in C.training['miner_args'] else False
        init_lr = kwargs['init_lr']  # if 'init_lr' in kwargs else 0.001
        self.weight_decay = kwargs['weight_decay']  # if 'weight_decay' in kwargs else 0.005
        self.optimizer = torch.optim.AdamW(
            params=self.model.parameters(), lr=init_lr, weight_decay=self.weight_decay, eps=1e-07
        )
        self.accuracy_calculator = AccuracyCalculator(
            include=("precision_at_1", "precision_at_4", "precision_at_10",
                     "NMI", "mean_average_precision", "r_precision"), device=torch.device("cpu"))
            # , distance_name = distance_name)
        self.optimizer.param_groups[0]["initial_lr"] = init_lr
        self.training_history = {}
        self.best_loss = np.inf
        self.stale_counter = 0
        self.decay_rate = kwargs['decay_rate'] if 'decay_rate' in kwargs else 0.9
        self.decay_steps = kwargs['decay_steps'] if 'decay_steps' in kwargs else 50
        self.prev_steps = 0
        self.steps_global = 0
        self.steps_budget = kwargs['steps_budget'] if 'steps_budget' in kwargs else -1
        self.in_images = in_images
        self.logging_dir = kwargs['logging_dir'] if 'logging_dir' in kwargs else '/path/to/logs'
        self.exp_number = kwargs['exp_number'] if 'exp_number' in kwargs else 0
        tensorboard_dir = os.path.join(self.logging_dir, 'runs', "exp_" + str(self.exp_number))
        if not os.path.exists(tensorboard_dir):
            os.makedirs(tensorboard_dir, exist_ok=True)
        self.writer = SummaryWriter(tensorboard_dir)
        # TODO: PCA is not configurable from confi.in
        self.pca_dim_reduction = PCAprojection(n_components=2)
        self.ica_dim_reduction = ICAProjection(n_components=2)
        self.umap_dim_reduction = UMapProjection(n_components=2)
        self.embeddings_plot_freq = kwargs.get('embeddings_plot_freq', 5)
        self.is_hyperparam_tuning = C.training.get('is_hyperparam_tuning')

    def train(self, epochs):
        self.prev_steps = 0
        for epoch in tqdm(epochs, desc="Training"):
            loss_epoch = self.train_loop()
            # print the epoch loss
            print(f"Epoch {epoch} Loss: {np.mean(loss_epoch):.4e}")

    def train_loop(self, epoch=0):
        self.model.train()
        step = 0
        loss_epoch = []
        self.dataset.shuffle()
        train_loader = get_dataloader(dataset=self.dataset, batch_size=self.batch_size, num_workers=1, use_sampler=self.use_sampler)
        triplet_counter = 0
        d_ap_means = []
        d_an_means = []
        deltas_means = []
        steps_budget_stop_flag = False
        for batch_idx, (data, labels) in (
        pbar := tqdm(enumerate(train_loader), desc="Training", total=len(train_loader))):
            if not isinstance(data, list):
                data, labels = data.float().to(self.device), labels.long().to(self.device)
            elif C.torch_geometric:
                data, coods = data
                data = data.to(self.device)
                # data = [d.to(self.device) for d in data]
                labels = labels.long().to(self.device)
                # TODO: check if this is correct
                # raise NotImplementedError("torch_geometric is not implemented yet...CONTINUE HERE!!")
            else:
                data = [d.to(self.device) for d in data]
                labels = labels.long().to(self.device)

            self.optimizer.zero_grad()
            embeddings = self.model(data)
            # print how many repeated labels are in the batch
            indices_tuple = self.miner(embeddings, labels)
            if self.use_miner:
                if len(indices_tuple[0]) == 0:
                    print("No triplets mined, skipping batch...")
                    continue
                loss_value = self.loss(embeddings, labels, indices_tuple)
            else:
                loss_value = self.loss(embeddings, labels)
            loss_value.backward()
            loss_epoch.append(loss_value.item())
            self.optimizer.step()

            pbar.set_description(
                f"Loss Epoch {epoch}/step={step},batch={batch_idx}: {loss_value:.4e}, number tripplets: {self.miner.num_triplets}, number of embeddings: {len(embeddings)}")
            custom_exp_scheduler(
                self.optimizer,
                self.prev_steps + step,
                decay_rate=self.decay_rate,
                decay_steps=self.decay_steps
            )
            triplet_counter += self.miner.num_triplets
            step += 1
            self.steps_global = self.prev_steps + step
            if self.steps_budget>0 and self.steps_global >= self.steps_budget:
                print(f"Reached the maximum number of training steps: {self.steps_budget}. Stopping training.")
                steps_budget_stop_flag = True
            # every 10 steps
            step_global = epoch * len(train_loader) + step
            self.writer.add_scalar('Loss/batch_training', loss_value, step_global)
            # compute the mean distance d(a, p) and d(a, n)
            anchors = embeddings[indices_tuple[0]]
            positives = embeddings[indices_tuple[1]]
            negatives = embeddings[indices_tuple[2]]
            d_ap = self.distance_fcn.distance_pair(anchors, positives).mean().item()
            d_an = self.distance_fcn.distance_pair(anchors, negatives).mean().item()
            # compute the delta
            delta = self.distance_fcn.distance_pair(anchors, negatives) - self.distance_fcn.distance_pair(anchors, positives)
            delta = delta.mean().item()
            if not np.isnan(d_ap) and not np.isnan(d_an) and not np.isnan(delta):
                d_ap_means.append(d_ap)
                d_an_means.append(d_an)
                deltas_means.append(delta)
            if step % 100 == 0 or step == 1 or step == len(train_loader):
                step_global = epoch * len(train_loader) + step
                DAP = np.mean(d_ap_means) if len(d_ap_means) > 0 else 0
                DAN = np.mean(d_an_means) if len(d_an_means) > 0 else 0
                DELTA = np.mean(deltas_means) if len(deltas_means) > 0 else 0
                print(' the mean distance d(a, p): ', DAP)
                print(' the mean distance d(a, n): ', DAN)
                print(' the mean distance 𝚫 = d(a, n) - d(a, p): ', DELTA)
                if self.miner.type_of_triplets == "hard":
                    if DELTA < 0 or (DAN - DAP)<0:
                        print("All good: (HARD)the triples are mined correctly, d(a, n) < d(a, p)")
                    else:
                        print(f"Warning: (HARD) the triples are not mined correctly, DAP = {DAP}, DAN = {DAN}, DELTA = {DELTA}")
                elif self.miner.type_of_triplets == "easy":
                    if DELTA > self.miner.margin or DAN > (DAP + self.miner.margin):
                        print("All good: (EASY) the triples are mined correctly, d(a, n) >= d(a, p) + m")
                    else:
                        print(f"Warning: (EASY) the triples are not mined correctly, DAP = {DAP}, DAN = {DAN}, DELTA = {DELTA}")
                elif self.miner.type_of_triplets == "semihard":
                    # type of facenet the negatives still bigger than the positives distances but now they are in
                    # the margin
                    if (DELTA >0)  and DELTA< self.miner.margin:
                        print("All good: (semihard) the triples are mined correctly, d(a, p) < d(a, n) < d(a, p) + m")
                    elif (DAP < DAN) and DAP < DAP + self.miner.margin:
                        print(f"Warning: (semihard) the triples are not mined correctly, DAP = {DAP}, DAN = {DAN}, DELTA = {DELTA}")
                    else:
                        print(f"Warning: (semihard) the triples are not mined correctly, DAP = {DAP}, DAN = {DAN}, DELTA = {DELTA}")

                log_gradients(self.model, self.writer, step_global)
                # plot distance matrix of the embeddings
                with torch.no_grad():
                    # TODO: Distance matrix makes no sense if samples are not sorted by label, and not for batch, that is also not good.
                    # TODO: this is not normalized.
                    D = self.distance_fcn.distance_matrix(embeddings).detach().cpu().numpy()
                    print('the max distance in the distance matrix: ', D.max())
                    # min distance excluding the diagonal
                    D = D + np.eye(D.shape[0]) * D.max()
                    # sort the values by label
                    labels_tmp = labels.cpu().numpy()
                    sort_idx = np.argsort(labels_tmp)
                    D = D[sort_idx, :][:, sort_idx]
                    print("the min distance in the distance matrix: ", D.min())
                    fig, ax = plt.subplots()
                    IM = ax.imshow(D)
                    cbar = fig.colorbar(IM)
                    cbar.ax.set_title(f"{self.distance_fcn} distance")
                    ax.set_title("Distance Matrix")
                    plt.draw()
                    # get figure as array
                    img_D = fig2img(fig)
                    plt.close()
                self.writer.add_image('Distance Matrix', img_D, step_global)
                plt.close()
            if steps_budget_stop_flag:
                print('Stopping training as step budget reached')
                break
            # if step > 4:
            #     break
        self.prev_steps += step
        loss_epoch = float(np.mean(loss_epoch))
        # running one batch validation accuracy
        acc_value = 0

        self.writer.add_scalar('Loss/training', loss_epoch, epoch)
        self.writer.add_scalar("Learning Rate", self.optimizer.param_groups[0]["lr"], epoch)
        print('Training total number of triplets:', triplet_counter)
        return {
            "epoch_loss": loss_epoch, "epoch_accuracy": acc_value, "steps_budget_stop": steps_budget_stop_flag
        }


    def train_loop_steps(self,
                   eval_every_steps: int = 5,
                   report_hook=None,  # <- Optuna will pass this in
                   amp: bool = False,
                   debug_every_steps: int = 200,
                   save_best_model_callback=None,
                   val_dataset=None,
                   training_history = None):  # distance-matrix cadence
        """
        Step-budgeted training loop.
        - Counts 1 step per optimizer.step()
        - Reports to Optuna every `eval_every_steps`
        - Splits work across epochs implicitly via infinite loader
        """
        if training_history is None:
            training_history = {}

        self.model.train()
        scaler = GradScaler(enabled=amp)

        # ---- budgets & counters ----
        max_steps = self.steps_budget

        self.dataset.shuffle()
        train_loader = get_dataloader(dataset=self.dataset,
                                      batch_size=self.batch_size,
                                      num_workers=0 if C.torch_geometric else max(1, getattr(self, "num_workers", 4)),
                                      pin_memory=False if C.torch_geometric else True,
                                      use_sampler=self.use_sampler)
        inf_loader = cycle(train_loader)
        triplet_counter = 0
        d_ap_means, d_an_means = [], []
        loss_epoch = []
        loss_steps = []

        # continue from previous runs if fine-tuning
        # TODO: this goes in the checkpoint!!
        global_step = int(getattr(self, "steps_global", 0))
        steps_on_dataset = len(train_loader)
        epoch = int(global_step // steps_on_dataset)
        best_loss = np.inf
        best_accuracy = 0
        patience_zero_triplets = 10
        # ---- main training loop ----
        if global_step >= max_steps:
            print(f"WARNING: Training already completed: {global_step} steps >= {max_steps} steps budget")
            val_metric = self.fast_validation(val_dataset, amp=amp)
            best_accuracy = val_metric
            # ensure model is back in training mode even if we skip the main loop
            self.model.train()
        with tqdm(initial=global_step, total=max_steps, desc="Training steps") as pbar:
            while global_step < max_steps:
                # ---- gradient accumulation block ----
                self.optimizer.zero_grad(set_to_none=True)
                effective_triplets = 0
                loss_accum = 0.0

                for _ in range(self.grad_accum_steps):
                    data, labels = next(inf_loader)

                    # send to device (handles list / torch_geometric / tensor)
                    if not isinstance(data, list):
                        data, labels = data.float().to(self.device), labels.long().to(self.device)
                    elif getattr(C, "torch_geometric", False):
                        data, _coords = data
                        data = data.to(self.device)
                        labels = labels.long().to(self.device)
                    else:
                        data = [d.to(self.device) for d in data]
                        labels = labels.long().to(self.device)

                    with autocast(enabled=amp):
                        embeddings = self.model(data)
                        indices_tuple = self.miner(embeddings, labels)

                        loss_value = self.loss(embeddings, labels, indices_tuple)
                        # miner may return no triplets; handle safely
                        has_triplets = True
                        try:
                            anchors = embeddings[indices_tuple[0]]
                            positives = embeddings[indices_tuple[1]]
                            negatives = embeddings[indices_tuple[2]]
                            has_triplets = anchors.numel() > 0
                        except Exception:
                            has_triplets = False

                        if has_triplets:
                            # track average distances as a sanity check
                            with torch.no_grad():
                                d_ap = self.distance_fcn.distance_pair(anchors, positives).mean().item()
                                d_an = self.distance_fcn.distance_pair(anchors, negatives).mean().item()
                                if not np.isnan(d_ap) and not np.isnan(d_an):
                                    d_ap_means.append(d_ap)
                                    d_an_means.append(d_an)
                                effective_triplets += getattr(self.miner, "num_triplets", 0)
                        if not has_triplets:
                            patience_zero_triplets -= 1
                    scaler.scale(loss_value / self.grad_accum_steps).backward()
                    loss_accum += float(loss_value.detach().float())
                # ---- end of gradient accumulation block ----

                # one optimizer step = one counted "step"
                scaler.step(self.optimizer)
                scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                global_step += 1
                self.steps_global = global_step
                triplet_counter += effective_triplets
                loss_epoch.append(loss_accum)
                loss_steps.append(loss_accum)

                # LR schedule (use global step, not epoch math)
                # custom_exp_scheduler(self.optimizer,
                #                      self.steps_global,
                #                      decay_rate=self.decay_rate,
                #                      decay_steps=self.decay_steps)
                # print current step values
                # pbar.set_description(
                #     f"Loss Epoch {epoch}/step={step},batch={batch_idx}: {loss_value:.4e}, number tripplets: {self.miner.num_triplets}, number of embeddings: {len(embeddings)}")
                pbar.set_description(f"step {global_step}/{max_steps}: loss_accum={loss_accum} number of triplets={effective_triplets} , best_loss {best_loss}, best_accuracy {best_accuracy}")
                pbar.update(1)
                # ---------- lightweight console/tensorboard logging ----------
                if (global_step % 10) == 0 or global_step == 1:
                    self.writer.add_scalar('Loss/batch_training', loss_accum, global_step)

                if (global_step % 100) == 0 or global_step == 1:
                    DAP = float(np.mean(d_ap_means)) if d_ap_means else 0.0
                    DAN = float(np.mean(d_an_means)) if d_an_means else 0.0
                    is_ok = "all good dp > dn" if DAP > DAN else "Warning, dp <= dn"
                    print(
                        f"[{global_step}] loss={loss_accum:.4e} triplets={effective_triplets}  d_ap={DAP:.4f} d_an={DAN:.4f} ({is_ok})")
                # heavy debug viz less often (avoid HPO slowdown)
                if debug_every_steps and (global_step % debug_every_steps == 0):
                    try:
                        with torch.no_grad():
                            D = self.distance_fcn.distance_matrix(embeddings).detach().float().cpu().numpy()
                            Dmax = float(np.max(D))
                            print("the max distance in the distance matrix: ", Dmax)
                            D = D + np.eye(D.shape[0]) * Dmax

                            sort_idx = np.argsort(labels.detach().cpu().numpy())
                            D = D[sort_idx, :][:, sort_idx]
                            print("the min distance in the distance matrix: ",D.min())
                            fig, ax = plt.subplots()
                            IM = ax.imshow(D)
                            cbar = fig.colorbar(IM)
                            cbar.ax.set_title(f"{self.distance_fcn} distance")
                            ax.set_title("Distance Matrix")
                            plt.draw()
                            # get figure as array
                            img_D = fig2img(fig)
                            plt.close(fig)
                        self.writer.add_image('Debug/DistanceMatrix', img_D, global_step)
                    except Exception as e:
                        print("Distance-matrix debug skipped:", e)
                if (global_step % eval_every_steps) == 0 or global_step >= max_steps or global_step == 1:
                    # cheap validation metric on a small, fixed val set
                    val_metric = self.fast_validation(val_dataset, amp=amp)
                    if val_metric > best_accuracy:
                        best_accuracy = val_metric
                        _epoch_computed = global_step // steps_on_dataset
                        if save_best_model_callback is not None:
                            save_best_model_callback(self.model, _epoch_computed)

                    # send to Optuna pruner
                    if report_hook is not None:
                        report_hook(global_step, float(val_metric))

                    # log scalars
                    self.writer.add_scalar('Val/proxy_metric', float(val_metric), global_step)
                    self.writer.add_scalar('Learning Rate', float(self.optimizer.param_groups[0]["lr"]), global_step)
                    # put model to train
                    self.model.train()

                # taking the epoch from the global step and steps on dataset
                if global_step % steps_on_dataset == 0 or global_step> max_steps:
                    print(f"--- Finished epoch {epoch} ---")
                    loss_avg_epoch = float(np.mean(loss_epoch)) if len(loss_epoch)>0 else 0.0
                    if best_loss > loss_avg_epoch:
                        best_loss = loss_avg_epoch
                    self.writer.add_scalar('Loss/training', loss_avg_epoch, epoch)
                    epoch += 1
                    loss_epoch = []
                    # run training and validation metrics to get more logging
                    training_dict = {}
                    _epoch_computed = global_step // steps_on_dataset
                    if epoch == 0 or epoch % self.embeddings_plot_freq == 0:

                        training_dict = self.train_metrics(train_data=self.dataset, train_dict=training_dict,
                                                           epoch=_epoch_computed)
                        print(f"Training results: ({epoch}) --> {training_dict}")
                        validation_dict = self.validation_loop(val_dataset=val_dataset, epoch=_epoch_computed,
                                                               train_dataset=self.dataset)

                        # ensure model returns to train mode after validation
                        self.model.train()

                        # append to the trainig_history
                        training_history[f"epoch_{_epoch_computed}"] = {
                            "epoch": _epoch_computed,
                            "steps": global_step,
                            "loss_epoch": loss_avg_epoch,
                            "best_loss": best_loss,
                            "accuracy_epoch": training_dict["epoch_accuracy"],
                            "loss_validation": validation_dict["val_epoch_loss"],
                            "accuracy_validation": validation_dict["val_epoch_accuracy"],
                        }




                    # final stop if budget met
                if global_step >= max_steps:
                    print(f"Reached the maximum number of training steps: {max_steps}. Stopping training.")
                    break
                # stop if no triplets found for a long time
                if patience_zero_triplets <= 0:
                    print("Stopping training due to repeated zero-triplet mining.")
                    break
                # TODO logging best loss best accuracy etc also not validation accuracy complete metrics! DO I need them? this is just a fast training approach for HPO
        training_avg_loss = float(np.mean(loss_steps)) if len(loss_steps)>0 else 0.0
        return {
            "epoch_loss": training_avg_loss,
            "epoch_accuracy": 0.0,  # (keep if your outer code expects it)
            "epoch": epoch,
            'steps': global_step,
            "best_loss": best_loss,
            "best_accuracy": best_accuracy,
            "training_history": training_history
        }

    def train_metrics(self, train_data, train_dict, epoch=0):
        self.model.eval()
        # compute validations loss
        train_data.batch_channel = False
        if self.in_images:
            tester = testers.BaseTester(dataloader_num_workers=1)
        elif C.torch_geometric:
            tester = TGTester(get_dataloader, dataloader_num_workers=1)
        else:
            tester = FaustTester(dataloader_num_workers=1)

        # cumpute embeding and train 50/50 KNNaccuarcy
        with torch.no_grad():
            embs, labels = tester.get_all_embeddings(train_data, self.model)
            embs = embs.squeeze()
            labels = labels.squeeze()
            # train_embs = embs[:len(embs) // 2]
            # train_labels = labels[:len(labels) // 2]
            # test_embs = embs[len(embs) // 2:]
            # test_labels = labels[len(labels) // 2:]
        # acc_values = self.accuracy_calculator.get_accuracy(
        #     test_embs.cpu(), test_labels.cpu(), train_embs.cpu(), train_labels.cpu(), False
        # )
        acc_values = self.accuracy_calculator.get_accuracy(embs, labels, ref_includes_query=True)
        acc_value = acc_values["precision_at_1"]
        self.writer.add_scalar('Accuracy/training', acc_value, epoch)
        self.writer.add_scalar('P_at_1/training', acc_values["precision_at_1"], epoch)
        self.writer.add_scalar('P_at_4/training', acc_values["precision_at_4"], epoch)
        self.writer.add_scalar('P_at_10/training', acc_values["precision_at_10"], epoch)
        self.writer.add_scalar("NMI/training", acc_values["NMI"], epoch)
        self.writer.add_scalar("MAP/training", acc_values["mean_average_precision"], epoch)
        self.writer.add_scalar("R_precision/training", acc_values["r_precision"], epoch)
        # append to train dict
        train_dict['epoch_accuracy'] = acc_value
        train_dict['NMI'] = acc_values["NMI"]
        train_dict['MAP'] = acc_values["mean_average_precision"]
        train_dict['R_precision'] = acc_values["r_precision"]
        train_dict['P_at_1'] = acc_values["precision_at_1"]
        train_dict['P_at_4'] = acc_values["precision_at_4"]
        train_dict['P_at_10'] = acc_values["precision_at_10"]
        self.model.train()
        return train_dict

    def _test(self, train_embeddings, test_embeddings, train_labels, test_labels, epoch=0):
        # train_labels = train_labels.squeeze(1)
        print('shapes of train_embeddings, test_embeddings, train_labels, test_labels: ', train_embeddings.shape,
              test_embeddings.shape, train_labels.shape, test_labels.shape)
        # test_labels = test_labels.squeeze(1)
        print("Computing accuracy")
        accuracies, p, r = self.compute_PR_values(test_embeddings, test_labels, train_embeddings, train_labels, use_splits=False)
        # save p, r in a csv
        df = pd.DataFrame({"precision": p, "recall": r})
        df.to_csv(os.path.join(self.logging_dir, "pr.csv"))

        # Plot the Precision-Recall curve
        plt.figure()
        plt.plot(r, p, marker='.')
        plt.title('Precision-Recall Curve')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.grid(True)
        plt.draw()

        # plot scatter plot of the embeddings training and test
        z_training, y_training = self.pca_dim_reduction.fit(train_embeddings, train_labels)
        z_test, y_test = self.pca_dim_reduction.transform(test_embeddings, test_labels)
        self.writer.add_figure("Embeddings/train", plot_embeddings(z_training, y_training, epoch), global_step=epoch)
        self.writer.add_figure("Embeddings/validation", plot_embeddings(z_test, y_test, epoch), global_step=epoch)
        # plot the ICA embeddings
        z_training, y_training = self.ica_dim_reduction.fit(train_embeddings, train_labels)
        z_test, y_test = self.ica_dim_reduction.fit(test_embeddings, test_labels)
        self.writer.add_figure("ICA/train", plot_embeddings(z_training, y_training, epoch), global_step=epoch)
        self.writer.add_figure("ICA/validation", plot_embeddings(z_test, y_test, epoch), global_step=epoch)
        # plot umap embeddings
        z_training, y_training = self.umap_dim_reduction.fit(train_embeddings, train_labels)
        z_test, y_test = self.umap_dim_reduction.fit(test_embeddings, test_labels)
        self.writer.add_figure("UMAP/train", plot_embeddings(z_training, y_training, epoch), global_step=epoch)
        self.writer.add_figure("UMAP/validation", plot_embeddings(z_test, y_test, epoch), global_step=epoch)

        # Log image of PR-curve in TensorBoard
        fig = plt.gcf()
        img = fig2img(fig)
        plt.close()
        self.writer.add_image('Precision-Recall Curve', img, global_step=epoch)

        print("Test set accuracy (Precision@1) = {}".format(accuracies["precision_at_1"]))

        self.writer.add_scalar('Accuracy/validation', accuracies['precision_at_1'], epoch)
        self.writer.add_scalar('P_at_1/validation', accuracies["precision_at_1"], epoch)
        self.writer.add_scalar('P_at_4/validation', accuracies["precision_at_4"], epoch)
        self.writer.add_scalar('P_at_10/validation', accuracies["precision_at_10"], epoch)
        self.writer.add_scalar("NMI/validation", accuracies["NMI"], epoch)
        self.writer.add_scalar("MAP/validation", accuracies["mean_average_precision"], epoch)
        self.writer.add_scalar("R_precision/validation", accuracies["r_precision"], epoch)
        # continue with the
        return  accuracies

    def compute_PR_values(self, test_embeddings, test_labels, train_embeddings, train_labels, use_splits=False):
        # accuracies = self.accuracy_calculator.get_accuracy(
        #     test_embeddings.cpu(), test_labels.cpu(), train_embeddings.cpu(), train_labels.cpu(), False
        # )
        # compute accuracies retrival
        if not use_splits:
            accuracies = self.accuracy_calculator.get_accuracy(
                test_embeddings.cpu(), test_labels.cpu(), ref_includes_query=True
            )
        else:
            accuracies = self.accuracy_calculator.get_accuracy(
                test_embeddings.cpu(), test_labels.cpu(), train_embeddings.cpu(), train_labels.cpu(), ref_includes_query=False
            )
        # knn calculation
        # TODO: this KKNAccuary is not the same as in the paper of GCNN
        knn = KNNAccuracy(self.model, self.dataset, self.device, EuclideanDistance(), k=1)
        knn.embeddings = train_embeddings
        knn.labels = train_labels
        emb_query = torch.stack([e for e in test_embeddings]).to(self.device)
        y_query = torch.stack([y for y in test_labels]).to(self.device)
        p, r = knn.PR_curve(emb_query, y_query)
        p = [pp.detach().cpu().numpy() if isinstance(pp, torch.Tensor) else pp for pp in p]
        r = [rr.detach().cpu().numpy() if isinstance(rr, torch.Tensor) else rr for rr in r]
        return accuracies, p, r


    def testing_loop(self, test_dataset, ratio_ref=2, files=None):
        if test_dataset is None:
            # read form files
            assert files is not None, "Either test_dataset or files must be provided"
            assert len(files) == 2, "files must be a list of two files: embeddings and labels"
            emb_file = files[0]
            lab_file = files[1]
            assert os.path.exists(emb_file), f"Embeddings file {emb_file} does not exist"
            assert os.path.exists(lab_file), f"Labels file {lab_file} does not exist"
            embs = torch.from_numpy(np.loadtxt(emb_file, delimiter=',', dtype=float))
            labels = torch.from_numpy(np.loadtxt(lab_file, delimiter=',', dtype=float)).long()
            # suffle with the same permutation
            perm = torch.randperm(len(embs))
            embs = embs[perm]
            labels = labels[perm]
            # filter code
            filter_code = C.dataset_config['filter_code']
            if filter_code != (1, 1, 1):
                print(f"Filtering test set with filter code: {filter_code}")
                mask = torch.ones(len(labels), dtype=torch.bool)
                for idx, fc in enumerate(filter_code):
                    if fc == 0:
                        mask = mask & (labels != idx)
                embs = embs[mask]
                labels = labels[mask]
                print(f"After filtering, test set size: {len(labels)}")

            train_embs = embs[:len(embs) // ratio_ref]
            train_labels = labels[:len(labels) // ratio_ref]
            test_embs = embs[len(embs) // ratio_ref:]
            test_labels = labels[len(labels) // ratio_ref:]

        else:
            if self.in_images:
                tester = testers.BaseTester(dataloader_num_workers=1)
            elif C.torch_geometric:
                tester = TGTester(get_dataloader, dataloader_num_workers=1)
            else:
                tester = FaustTester(dataloader_num_workers=1)
            # cumpute embeding and train 50/50 KNNaccuarcy
            with torch.no_grad():
                embs, labels = tester.get_all_embeddings(test_dataset, self.model)
                embs = embs.squeeze()
                labels = labels.squeeze()
                # suffle with the same permutation
                perm = torch.randperm(len(embs))
                embs = embs[perm]
                labels = labels[perm]

                train_embs = embs[:len(embs) // ratio_ref]
                train_labels = labels[:len(labels) // ratio_ref]
                test_embs = embs[len(embs) // ratio_ref:]
                test_labels = labels[len(labels) // ratio_ref:]
        accuracies_split, p, r = self.compute_PR_values(test_embs, test_labels, train_embs, train_labels, use_splits=True)
        print('Testing results split: ', accuracies_split)
        # compute on the whole test set
        accuracies_retrival = self.accuracy_calculator.get_accuracy(
            embs.cpu(), labels.cpu(), embs.cpu(), labels.cpu(), ref_includes_query=True
        )
        print('Testing results retrival: ', accuracies_retrival)

        # make a dictionary with both results
        testing_dict = {
        "p@1_split": accuracies_split["precision_at_1"],
        "p@4_split": accuracies_split["precision_at_4"],
        "p@10_split": accuracies_split["precision_at_10"],
        "NMI_split": accuracies_split["NMI"],
        "MAP_split": accuracies_split["mean_average_precision"],
        "R_precision_split": accuracies_split["r_precision"],
        "p@1_retrival": accuracies_retrival["precision_at_1"],
        "p@4_retrival": accuracies_retrival["precision_at_4"],
        "p@10_retrival": accuracies_retrival["precision_at_10"],
        "NMI_retrival": accuracies_retrival["NMI"],
        "MAP_retrival": accuracies_retrival["mean_average_precision"],
        "R_precision_retrival": accuracies_retrival["r_precision"],
        }
        PR_df = pd.DataFrame({"precision": p, "recall": r})
        # plot and save in logging dir
        # Plot the Precision-Recall curve
        plt.figure()
        plt.plot(r, p, marker='.')
        plt.title('Precision-Recall Curve')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.grid(True)
        plt.draw()
        plt.savefig(os.path.join(self.logging_dir, "pr_test.png"))
        # save p, r in a csv
        PR_df.to_csv(os.path.join(self.logging_dir, "pr_test.csv"))
        # save the testing dict in a json
        import json
        with open(os.path.join(self.logging_dir, f"{self.exp_number}_testing_results.json"), 'w') as f:
            json.dump(testing_dict, f, indent=4)

        # now make all the plots of the embeddings
        z_pca, y = self.pca_dim_reduction.fit(embs, labels)
        fig = plot_embeddings(z_pca, y, step=0)
        fig.savefig(os.path.join(self.logging_dir, f"embeddings_test_{self.exp_number}_pca.png"))
        plt.close(fig)
        z_ica, y = self.ica_dim_reduction.fit(embs, labels)
        fig = plot_embeddings(z_ica, y, step=0)
        fig.savefig(os.path.join(self.logging_dir, f"embeddings_test_{self.exp_number}_ica.png"))
        plt.close(fig)
        z_umap, y = self.umap_dim_reduction.fit(embs, labels)
        fig = plot_embeddings(z_umap, y, step=0)
        fig.savefig(os.path.join(self.logging_dir, f"embeddings_test_umap_{self.exp_number}.png"))
        plt.close(fig)

        # make csv with the embeddings and labels and dim reductions z[1] and z[0]
        embedding_data = { 'embedding_'+str(i): embs[:, i].cpu().numpy() for i in range(embs.shape[1]) }
        embedding_data['label'] = labels.cpu().numpy()
        embedding_data['pca_0'] = z_pca[:, 0]
        embedding_data['pca_1'] = z_pca[:, 1]
        embedding_data['ica_0'] = z_ica[:, 0]
        embedding_data['ica_1'] = z_ica[:, 1]
        embedding_data['umap_0'] = z_umap[:, 0]
        embedding_data['umap_1'] = z_umap[:, 1]
        # now add the subject ids if they are in the dataset
        if test_dataset is not None and hasattr(test_dataset, 'dict_file_idx'):
            mesh_files = test_dataset.get_mesh_files(with_actual_indices=True) if hasattr(test_dataset, 'get_mesh_files') else []
            subj_ids = [mf.replace('SIGNAL_', '').replace('.obj', '') for mf in mesh_files]
            if len(subj_ids)>0:
                embedding_data['subject_id'] = subj_ids
        emb_df = pd.DataFrame(embedding_data)
        emb_df.to_csv(os.path.join(self.logging_dir, f"testing_{self.exp_number}_embeddings.csv"), index=False)
        # a parquet
        emb_df.to_parquet(os.path.join(self.logging_dir, f"testing_{self.exp_number}_embeddings.parquet"), index=False)

        return testing_dict, embs, labels

    def fast_validation(self, val_dataset, amp=False):
        assert val_dataset is not None, "Validation dataset is required for fast validation"
        # try to subsample the validation dataset to 200 samples if it is larger than that
        if len(val_dataset) > 200:
            try:
                val_dataset.subsample(n_samples=200, shuffle=False)
            except Exception as e:
                print("Warning: could not subsample validation dataset, using full dataset")
        val_metric = 0.0
        val_loader = get_dataloader(dataset=val_dataset, batch_size=self.batch_size, num_workers=1)
        if val_loader is not None:
            self.model.eval()
            with torch.no_grad(), autocast(enabled=amp):
                # --- Stage 1: Extract all embeddings and labels from the validation set ---
                print("Extracting embeddings for the whole validation set...\n")
                all_embeddings = []
                all_labels = []
                for data, labels in tqdm(val_loader, desc="Embedding Extraction"):
                    if not isinstance(data, list):
                        data, labels = data.float().to(self.device), labels.long().to(self.device)
                    elif C.torch_geometric:
                        data, coods = data
                        data = data.to(self.device)
                        # data = [d.to(self.device) for d in data]
                        labels = labels.long().to(self.device)
                        # TODO: check if this is correct
                        # raise NotImplementedError("torch_geometric is not implemented yet...CONTINUE HERE!!")
                    else:
                        data = [d.to(self.device) for d in data]
                        labels = labels.long().to(self.device)

                    # Store embeddings and labels on CPU to save GPU memory
                    em = self.model(data)
                    all_embeddings.append(em.cpu())
                    all_labels.append(labels.cpu())

                all_embeddings = torch.cat(all_embeddings, dim=0).to(self.device)
                all_labels = torch.cat(all_labels, dim=0).to(self.device)

                total = all_labels.numel()

                # --- Stage 2: Compute 1-NN accuracy on the entire dataset ---
                print(f"\n Computing 1-NN accuracy for {total} samples...")

                # Option A: Faster, but memory-intensive (for reasonably sized validation sets)
                # This creates a [N, N] distance matrix, where N is the number of samples.
                try:
                    # dist_matrix = torch.cdist(all_embeddings, all_embeddings)
                    dist_matrix = self.distance_fcn.distance_matrix(all_embeddings)
                    # Exclude self-comparisons by adding a large value to the diagonal
                    dist_matrix.fill_diagonal_(float('inf'))

                    # Find the index of the nearest neighbor for each sample
                    nn_indices = torch.argmin(dist_matrix, dim=1)

                    # Get the labels of the nearest neighbors
                    predicted_labels = all_labels[nn_indices]

                    correct = (predicted_labels == all_labels).sum().item()

                except torch.cuda.OutOfMemoryError:
                    # Option B: Slower, but memory-efficient (iterates in batches)
                    print(
                        "\n CUDA out of memory with full distance matrix. Switching to a slower, memory-efficient method.")
                    correct = 0

                    # Process in chunks to avoid creating a massive distance matrix
                    chunk_size = 256
                    for i in tqdm(range(0, total, chunk_size), desc="Memory-Efficient 1-NN"):
                        chunk_embeddings = all_embeddings[i:i + chunk_size]
                        chunk_labels = all_labels[i:i + chunk_size]

                        # Compute distance from the current chunk to all other embeddings
                        dist_matrix_chunk = self.distance_fcn.distance_matrix(chunk_embeddings, all_embeddings)#torch.cdist(chunk_embeddings, all_embeddings)
                        for j in range(len(chunk_embeddings)):
                            dist_matrix_chunk[j, i + j] = float('inf')  # Ignore self-distance

                        nn_indices = torch.argmin(dist_matrix_chunk, dim=1)
                        predicted_labels = all_labels[nn_indices]

                        correct += (predicted_labels == chunk_labels).sum().item()
                if total>0:
                    val_metric = correct / total
                    print(f"\n Validation 1-NN Accuracy (whole dataset): {val_metric:.4f} ({correct}/{total})")
                else:
                    raise ValueError("Validation dataset is empty after subsampling/filtering, cannot compute accuracy.")

            # with torch.no_grad(), autocast(enabled=amp):
            #     correct = total = 0
            #     for x, y in tqdm(val_loader, desc="Fast val proxy calc"):
            #         if not isinstance(x, list):
            #             x, y = x.float().to(self.device), y.long().to(self.device)
            #         else:
            #             x = [d.to(self.device) for d in x];
            #             y = y.long().to(self.device)
            #         em = self.model(x)
            #         # tiny proxy: 1-NN within batch (replace with your fast eval)
            #         sim = torch.cdist(em, em)  # L2 distances
            #         nn = torch.argmin(sim + torch.eye(sim.size(0), device=sim.device) * 1e6, dim=1)
            #         pred = y[nn]
            #         correct += (pred == y).sum().item();
            #         total += y.numel()
            #     val_metric = correct / max(1, total)
            #     print(f"Fast val proxy acc (1-NN in-batch): {val_metric:.4f} ({correct}/{total})")
        return val_metric
        # if self.in_images:
        #     tester = testers.basetester(dataloader_num_workers=1)
        # elif c.torch_geometric:
        #     tester = tgtester(get_dataloader, dataloader_num_workers=1)
        # else:
        #     tester = fausttester(dataloader_num_workers=1)
        #
        # with torch.no_grad():
        #     embs, labels = tester.get_all_embeddings(val_dataset, self.model)
        #     embs = embs.squeeze()
        #     labels = labels.squeeze()
        # # compute the accuracy
        # accuracies = self.accuracy_calculator.get_accuracy(
        #     embs.cpu(), labels.cpu(), embs.cpu(), labels.cpu(), ref_includes_query=True
        # )
        # print('Fast validation results: ', accuracies)
        # return accuracies

    def validation_loop(self, val_dataset, epoch=0, train_dataset=None):
        if epoch == 0 or epoch % self.embeddings_plot_freq == 0:
            pass
        else:
            print(f"Skipping validation loop for epoch {epoch} as it is not a multiple of {self.embeddings_plot_freq}")
            # return {"val_epoch_loss": 0, "val_epoch_accuracy": 0}
            return {'val_epoch_loss': None, 'val_epoch_accuracy': None}
        self.model.eval()
        if self.in_images:
            tester = testers.BaseTester(dataloader_num_workers=1)
        elif C.torch_geometric:
            tester = TGTester(get_dataloader, dataloader_num_workers=1)
        else:
            tester = FaustTester(dataloader_num_workers=1)
        if train_dataset is None:
            train_dataset = self.dataset
        train_dataset.batch_channel = False
        val_dataset.batch_channel = False
        train_dataset.reset()
        val_dataset.reset()
        with torch.no_grad():
            train_emb, train_labels = tester.get_all_embeddings(train_dataset, self.model)
            val_emb, val_labels = tester.get_all_embeddings(val_dataset, self.model)
            train_emb, train_labels = train_emb.squeeze(), train_labels.squeeze()
            val_emb, val_labels = val_emb.squeeze(), val_labels.squeeze()
            acc_values = self._test(train_emb, val_emb, train_labels, val_labels, epoch=epoch)
            acc_value = acc_values["precision_at_1"]
        train_dataset.batch_channel = True
        val_dataset.batch_channel = True
        train_dataset.reset()
        val_dataset.reset()
        mean_accuracy = acc_value
        # compute validations loss
        with torch.no_grad():
            # TODO: the reduce dataset has error in torch gemetric
            d = val_dataset  # reduce_dataset(val_dataset, N=min(100, len(val_dataset)))
            # step = 0
            # step_max = 5
            # print(f'validation with random miner for   {step_max}steps')
            # val_dataset.shuffle()
            # val_loader = torch.utils.data.DataLoader(
            #     d, batch_size=self.batch_size, num_workers=1  # , shuffle=True
            # )
            val_loader = get_dataloader(dataset=d, batch_size=self.batch_size, num_workers=1)
            loss_epoch = []
            if self.is_hyperparam_tuning:
                for i in range(5):
                    loss_epoch.append(10)
            else:
                for batch_idx, (data, labels) in (
                pbar := tqdm(enumerate(val_loader), desc="Validation loss calculation", total=len(val_loader))):
                    if not isinstance(data, list):
                        data, labels = data.float().to(self.device), labels.long().to(self.device)

                    elif C.torch_geometric:
                        data, coods = data
                        data = data.to(self.device)
                        labels = labels.long().to(self.device)
                    else:
                        data = [d.to(self.device) for d in data]
                        labels = labels.long().to(self.device)

                    embeddings = self.model(data)
                    indices_tuple = self.miner(embeddings, labels)
                    if self.use_miner:
                        if len(indices_tuple[0]) == 0:
                            print("No triplets mined, skipping batch...")
                            continue
                        loss_value = self.loss(embeddings, labels, indices_tuple)
                    else:
                        loss_value = self.loss(embeddings, labels)
                    loss_epoch.append(loss_value.item())
                    pbar.set_description(
                        f"Loss validation : {loss_value:.4e}, number tripplets: {self.miner.num_triplets}")
                    # if not self.miner.num_triplets == 0:
                    #     step += 1
                    # else:
                    #     print('Warning: no triplets mined step is not incremented, current step ', step)
                    # if step > step_max:
                    #     break
            # for batch_indi
            # # I/O
            mean_loss = sum(loss_epoch) / len(loss_epoch) if len(loss_epoch) > 0 else 0
            if mean_loss == 0:
                print('Warning: loss is zero, no best model will be saved')

        train_dataset.batch_channel = False
        val_dataset.batch_channel = False
        # TODO: make log into loss/validation and accuracy/validation
        # TODO: log learning rate
        # TODO: idem for other Learners
        self.writer.add_scalar('Loss/validation', mean_loss, epoch)
        validation_dict = {
            "val_epoch_loss": mean_loss,
            "val_epoch_accuracy": mean_accuracy,
            "val_epoch_NMI": acc_values["NMI"],
            "val_epoch_MAP": acc_values["mean_average_precision"],
            "val_epoch_R_precision": acc_values["r_precision"],
            "val_epoch_P_at_1": acc_values["precision_at_1"],
            "val_epoch_P_at_4": acc_values["precision_at_4"],
            "val_epoch_P_at_10": acc_values["precision_at_10"]
        }
        print('Validation results:', validation_dict)
        return validation_dict

    def compute_embeddings(self, target_dataset):
        if self.in_images:
            tester = testers.BaseTester(dataloader_num_workers=1)
        elif C.torch_geometric:
            tester = TGTester(get_dataloader, dataloader_num_workers=1)
        else:
            tester = FaustTester(dataloader_num_workers=1)
        target_dataset.batch_channel = False
        with torch.no_grad():
            e, l = tester.get_all_embeddings(target_dataset, self.model)
        return e, l

    def save_checkpoint(self, epoch, training_history):
        if C.dataset_config['use_folds']:
            filename = os.path.join(self.logging_dir, f"checkpoint_{self.exp_number}_fd{C.dataset_config['fold_number']}.pth")
        else:
            filename = os.path.join(self.logging_dir, f"checkpoint_{self.exp_number}.pth")
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epoch': epoch,
            'steps_global': self.steps_global,
            'training_history': training_history,
        }, filename)
        print(f'Model checkpoint saved to {filename}')

    def load_checkpoint(self):
        if C.dataset_config['use_folds']:
            filename = os.path.join(self.logging_dir, f"checkpoint_{self.exp_number}_fd{C.dataset_config['fold_number']}.pth")
        else:
            filename = os.path.join(self.logging_dir, f"checkpoint_{self.exp_number}.pth")
        try:
            if os.path.exists(filename):
                checkpoint = torch.load(filename, map_location=self.device)
                self.model.load_state_dict(checkpoint['model_state_dict'])
                self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                epoch = checkpoint['epoch']
                self.steps_global = checkpoint.get('steps_global', 0)
                self.prev_steps = self.steps_global
                training_history = checkpoint['training_history']
                print(f'Model checkpoint loaded from {filename} and epoch  {epoch}')
            else:
                print(f'Checkpoint file {filename} does not exist')
                epoch = 0
                training_history = {}
        except Exception as e:
            print(f'Error loading checkpoint from {filename}: {e}')
            epoch = 0
            training_history = {}
        return epoch, training_history


def main():
    pass


if __name__ == "__main__":
    main()
