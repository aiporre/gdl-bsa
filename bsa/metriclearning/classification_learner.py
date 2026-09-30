import os
from typing import Any

import torch
import torch.nn as nn
import torch.optim as optim
from pytorch_metric_learning import testers
from sklearn.metrics import roc_auc_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from torch.utils.tensorboard import SummaryWriter
import torch.nn.utils as torch_utils
from tqdm import tqdm
import numpy as np
import sys
import pandas as pd
import matplotlib.pyplot as plt
from itertools import cycle
from torch.cuda.amp import autocast, GradScaler
from bsa.config import Config

C = Config()

from bsa.metriclearning.Testers import FaustTester, TGTester, ImageTester
from bsa.metriclearning.metric_learner import MetricLearnerBase
from bsa.utils_tg import get_dataloader
from bsa.metriclearning.utils import plot_embeddings, log_gradients, pca_projection, PCAprojection, fig2img, \
    ICAProjection, UMapProjection, AccuracyCalculator
from bsa.metriclearning.accuracies import KNNAccuracy
from bsa.metriclearning.distances import EuclideanDistance


class ClassificationLearner(MetricLearnerBase):
    def __init__(self, model, dataset, device, batch_size=16, iteration_steps=100, **kwargs):
        self.model = model
        self.dataset = dataset
        # self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        self.loss_fcn = nn.CrossEntropyLoss()

        self.iteration_steps = iteration_steps
        self.batch_size = batch_size

        # my optimizer
        init_lr = kwargs.get('init_lr', 0.001)
        self.weight_decay = kwargs.get('weight_decay', 0.005)
        self.optimizer = optim.AdamW(
            params=self.model.parameters(),
            lr=init_lr,
            weight_decay=self.weight_decay,
            eps=1e-07
        )
        self.optimizer.param_groups[0]["initial_lr"] = init_lr

        # evaluation stuff
        # self.accuracy_calculator = AccuracyCalculator(include=("precision_at_1",), k=1, device=device)

        # Training history and parameters
        self.training_history = {}
        self.best_loss = np.inf
        self.stale_counter = 0
        self.decay_rate = kwargs.get('decay_rate', 0.9)
        self.decay_steps = kwargs.get('decay_steps', 50)
        self.prev_steps = 0

        # Optional TensorBoard writer
        # self.writer = kwargs.get('writer', None)
        self.logging_dir = kwargs['logging_dir'] if 'logging_dir' in kwargs else '/path/to/logs'
        self.exp_number = kwargs['exp_number'] if 'exp_number' in kwargs else 0
        tensorboard_dir = os.path.join(self.logging_dir, 'runs', "exp_" + str(self.exp_number))
        if not os.path.exists(tensorboard_dir):
            os.makedirs(tensorboard_dir)
        self.writer = SummaryWriter(tensorboard_dir)

        # computing embeddings
        self.embeddings_layer_name = kwargs.get('embeddings_layer_name',
                                                'output_dense.4')  # Default layer name for embeddings

        # TODO: PCA is not configurable from confi.in
        self.pca_dim_reduction = PCAprojection(n_components=2)
        self.ica_dim_reduction = ICAProjection(n_components=2)
        self.umap_dim_reduction = UMapProjection(n_components=2)
        self.in_images = kwargs.get('in_images', False)  # Flag to indicate if the input is images

        # Additional attributes for consistency with MetricLearner
        self.steps_global = 0
        self.steps_budget = kwargs.get('steps_budget', -1)
        self.embeddings_plot_freq = kwargs.get('embeddings_plot_freq', 5)

        # Accuracy calculator for advanced metrics
        self.accuracy_calculator = AccuracyCalculator(
            include=("precision_at_1", "precision_at_4", "precision_at_10",
                     "NMI", "mean_average_precision", "r_precision"), device=torch.device("cpu"))

    def train(self, epochs):
        """Train the model for a specified number of epochs"""
        self.prev_steps = 0
        for epoch in range(epochs):
            print(f"Epoch {epoch + 1}/{epochs}")
            training_metrics = self.train_loop(epoch)
            print(f"Epoch {epoch + 1} Loss: {training_metrics['epoch_loss']:.4e}")

    def train_loop(self, epoch=0):
        """Training loop for one epoch"""
        self.model.train()
        step = 0
        loss_epoch = []
        correct_predictions = 0
        total_samples = 0

        # Create DataLoader
        loader = get_dataloader(self.dataset, batch_size=self.batch_size, num_workers=1)

        for batch_idx, (data, labels) in (
        pbar := tqdm(enumerate(loader), desc=f"Training epoch {epoch}", total=len(loader))):
            if not isinstance(data, list):
                data, labels = data.float().to(self.device), labels.long().to(self.device)
            elif C.torch_geometric:
                data, coods = data
                data = data.to(self.device)
                labels = labels.long().to(self.device)
            else:
                data = [d.to(self.device) for d in data]
                labels = labels.long().to(self.device)

            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(data)
            # Ensure output and labels have compatible shapes
            #if outputs.shape != labels.shape:
                # make labels one hot encoder
                # TODO: numer of labels is harcoerd !!! labesl
            #    labels = torch.nn.functional.one_hot(labels.to(torch.int64), num_classes=3).float()
            #    outputs = outputs.view(labels.shape)

            # Calculate loss and backpropagate
            loss_value = self.loss_fcn(outputs, labels)
            loss_value.backward()
            torch_utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            # Track metrics
            loss_epoch.append(loss_value.item())

            # Calculate accuracy
            probs = torch.softmax(outputs, dim=1)
            preds = probs.argmax(dim=1)
            true = labels.long() #.argmax(dim=1) if labels.dim() > 1 else labels.long()
            correct_predictions += (preds == true).sum().item()
            total_samples += labels.numel()

            # Update progress bar
            pbar.set_description(f"Loss {epoch}: {loss_value:.4e}")

            step += 1
            step_global = self.prev_steps + step
            self.writer.add_scalar('Loss/batch_training', loss_value, step_global)
            if step == 0 or step % 10 == 0:
                # log gradients
                log_gradients(self.model, self.writer, step_global)

            # if step >= self.iteration_steps:
            #     break
        # update prev_steps
        self.prev_steps += step
        # Calculate metrics
        epoch_loss = np.mean(loss_epoch) if loss_epoch else 0
        epoch_accuracy = correct_predictions / total_samples if total_samples > 0 else 0
        self.writer.add_scalar('Loss/training', epoch_loss, epoch)
        self.writer.add_scalar("Accuracy/training", epoch_accuracy, epoch)
        self.writer.add_scalar('Learning Rate', self.optimizer.param_groups[0]['lr'], epoch)

        return {
            "epoch_loss": epoch_loss,
            "epoch_accuracy": epoch_accuracy
        }

    def train_metrics(self, train_dataset, train_dict, epoch=0):
        embs, labels = self.compute_embeddings(train_dataset)

        acc_values = self.accuracy_calculator.get_accuracy(embs, labels, ref_includes_query=True)
        acc_value = acc_values["precision_at_1"]
        self.writer.add_scalar("Accuracy/training", acc_value, epoch)
        self.writer.add_scalar('P_at_1/training', acc_values["precision_at_1"], epoch)
        self.writer.add_scalar('P_at_4/training', acc_values["precision_at_4"], epoch)
        self.writer.add_scalar('P_at_10/training', acc_values["precision_at_10"], epoch)
        self.writer.add_scalar("NMI/training", acc_values["NMI"], epoch)
        self.writer.add_scalar("MAP/training", acc_values["mean_average_precision"], epoch)
        self.writer.add_scalar("R_precision/training", acc_values["r_precision"], epoch)
        # append to train dict
        train_dict['NMI'] = acc_values["NMI"]
        train_dict['MAP'] = acc_values["mean_average_precision"]
        train_dict['R_precision'] = acc_values["r_precision"]
        train_dict['P_at_1'] = acc_values["precision_at_1"]
        train_dict['P_at_4'] = acc_values["precision_at_4"]
        train_dict['P_at_10'] = acc_values["precision_at_10"]
        # compute the classification metrics
        train_dataloader = get_dataloader(train_dataset, batch_size=self.batch_size, num_workers=1)
        predictions, scores, true_labels = self.predict(train_dataloader, get_scores=True, get_labels=True)
        # compute ROC AUC
        print(
            "shape of true_labels, predictions, scores: ", true_labels.shape, predictions.shape, scores.shape
        )
        accuracy, f1, precision, recall, roc_auc = self.classification_metrics(predictions, scores, true_labels)
        # add to testing dict
        train_dict.update({
            "roc_auc": roc_auc,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1
        })
        # logging into writer
        self.writer.add_scalar("roc_auc/training", roc_auc, epoch)
        self.writer.add_scalar("accuracy_classification/training", accuracy, epoch)
        self.writer.add_scalar("precision/training", precision, epoch)
        self.writer.add_scalar("recall/training", recall, epoch)
        self.writer.add_scalar("f1_score/training", f1, epoch)

        return train_dict

    def testing_loop(self, test_dataset, ratio_ref=2, files=None):
        """Test the model on a test dataset"""
        embs, labels = self.compute_embeddings(test_dataset)

        train_embs = embs[:len(embs) // ratio_ref]
        train_labels = labels[:len(labels) // ratio_ref]
        test_embs = embs[len(embs) // ratio_ref:]
        test_labels = labels[len(labels) // ratio_ref:]
        # computing the accuracies.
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

        # now make predictions
        test_dataloader = get_dataloader(test_dataset, batch_size=self.batch_size, num_workers=1)
        predictions, scores, true_labels = self.predict(test_dataloader, get_scores=True, get_labels=True)
        # compute ROC AUC
        y_true, y_scores, y_preds = true_labels, scores, predictions
        accuracy, f1, precision, recall, roc_auc = self.classification_metrics(y_preds, y_scores, y_true)
        # add to testing dict
        testing_dict.update({
            "roc_auc": roc_auc,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1
        })
        print('Testing classification results: ', testing_dict)
        # write outputs files
        import json
        with open(os.path.join(self.logging_dir, f'test_results_{self.exp_number}.json'), 'w') as f:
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
        emb_df = pd.DataFrame(embedding_data)
        emb_df.to_csv(os.path.join(self.logging_dir, f"testing_{self.exp_number}_embeddings.csv"), index=False)
        # a parquet
        emb_df.to_parquet(os.path.join(self.logging_dir, f"testing_{self.exp_number}_embeddings.parquet"), index=False)
        return testing_dict, embs, labels

    def classification_metrics(self, y_preds, y_scores, y_true):
        labels_names = [i for i in range(C.descriptors["num_classes"])]
        if y_scores.shape[1] == 2:
            roc_auc = roc_auc_score(y_true, y_scores[:, 1])
        else:
            roc_auc = roc_auc_score(y_true, y_scores, multi_class="ovo", average="macro", labels=labels_names)
        # now acc, precision, recall, f1-score
        accuracy = accuracy_score(y_true, y_preds)
        precision = precision_score(y_true, y_preds, average="macro")
        recall = recall_score(y_true, y_preds, average="macro")
        f1 = f1_score(y_true, y_preds, average="macro")
        return accuracy, f1, precision, recall, roc_auc

    def visualize_embedding(self, train_dataset, val_dataset, epoch, embeddings_layer_name):
        """Visualize embeddings using PCA or t-SNE"""
        if self.in_images:
            tester = ImageTester(get_dataloader,  dataloader_num_workers=1, batch_size=self.batch_size, get_embeddings=True)
        elif C.torch_geometric:
            tester = TGTester(get_dataloader, dataloader_num_workers=1, batch_size=self.batch_size, get_embeddings=True)
        else:
            tester = FaustTester(dataloader_num_workers=1, batch_size=self.batch_size, get_embeddings=True)

        train_dataset.batch_channel = False
        val_dataset.batch_channel = False

        # addapt model to get embeddings
        if hasattr(self.model, 'config_embeddings'):
            hook = self.model.config_embeddings(embeddings_layer_name)
        else:
            raise ValueError(f"Model does not have a method to config embeddings for layer {embeddings_layer_name}")

        with torch.no_grad():
            train_embeddings, train_labels = tester.get_all_embeddings(train_dataset, self.model)
            val_embeddings, val_labels = tester.get_all_embeddings(val_dataset, self.model)
        self.model.hook.remove()  # Remove the hook after use
        self.model.hook = None
        # Log PCA projection to TensorBoard
        train_labels = train_labels[ :, 0] if len(train_labels.shape) > 1 else train_labels
        val_labels = val_labels[ :, 0] if len(val_labels.shape) > 1 else val_labels

        values = self._test(train_embeddings, val_embeddings,train_labels, val_labels, epoch)
        print(f"Embeddings visualized for epoch {epoch}")
        print('Validation results:', values)

        # z_train, yy_train = pca_projection(train_embeddings, train_labels)
        # fig = plot_embeddings(z_train, yy_train, step=epoch)
        # self.writer.add_figure("Embeddings/train", fig, global_step=epoch)
        # z_val, yy_val = pca_projection(val_embeddings, val_labels)
        # fig = plot_embeddings(z_val, yy_val, step=epoch)
        # self.writer.add_figure("Embeddings/validation", fig, global_step=epoch)
        return values

    def validation_loop(self, val_dataset, epoch=0, train_dataset=None):
        """Validate the model on a validation dataset"""
        self.model.eval()
        train_dataset = train_dataset if train_dataset is not None else self.dataset
        embeddings_layer_name = self.embeddings_layer_name  # 'output_dense.4'# TODO: make this configurable
        if epoch == 0 or epoch % 5 == 0:
            metrics = self.visualize_embedding(train_dataset, val_dataset, epoch, embeddings_layer_name)

        val_loader = get_dataloader(val_dataset, batch_size=self.batch_size, num_workers=1)

        val_loss = []
        val_probs = []
        val_trues = []
        val_preds = []
        correct_predictions = 0
        total_samples = 0
        step = 0

        with torch.no_grad():
            for batch_idx, (data, labels) in (
                    pbar := tqdm(enumerate(val_loader), desc="Validation",
                                 total=min(len(val_loader), self.iteration_steps))):
                if not isinstance(data, list):
                    data, labels = data.float().to(self.device), labels.long().to(self.device)
                elif C.torch_geometric:
                    data, coods = data
                    data = data.to(self.device)
                    # data = [d.to(self.device) for d in data]
                    labels = labels.long().to(self.device)
                else:
                    data = [d.to(self.device) for d in data]
                    labels = labels.long().to(self.device)

                # Forward pass
                outputs = self.model(data)

                # Ensure output and labels have compatible shapes
                #if outputs.shape != labels.shape:
                #    # make labels one hot encoder
                #    labels = torch.nn.functional.one_hot(labels.to(torch.int64), num_classes=3).float()
                #    outputs = outputs.view(labels.shape)

                # Calculate loss
                loss_value = self.loss_fcn(outputs, labels)
                val_loss.append(loss_value.item())

                # Calculate accuracy
                probs = torch.softmax(outputs, dim=1)
                val_probs.append(probs)

                predictions = probs.argmax(dim=1)
                val_preds.append(predictions)
                true = labels.argmax(dim=1) if labels.dim() > 1 else labels.long()
                val_trues.append(true)
                correct_predictions += (predictions == true).sum().item()
                
                #predictions = torch.sigmoid(outputs) >= 0.5
                #correct_predictions += (predictions == (labels >= 0.5)).sum().item()
                total_samples += labels.numel()

                # Update progress bar
                pbar.set_description(f"Validation loss: {loss_value:.4e}")

                step += 1
                if step >= self.iteration_steps:
                    break

        # Calculate metrics
        mean_loss = np.mean(val_loss) if len(val_loss) != 0 else 0
        mean_accuracy = correct_predictions / total_samples if total_samples > 0 else 0
        val_probs = torch.cat(val_probs, dim=0) if val_probs else torch.tensor([])
        val_trues = torch.cat(val_trues, dim=0) if val_trues else torch.tensor([])
        val_preds = torch.cat(val_preds, dim=0) if val_preds else torch.tensor([])
        if len(val_probs) != 0 and len(val_trues) != 0 and len(val_preds) != 0:
            y_scores = val_probs.cpu().numpy()
            y_true = val_trues.cpu().numpy()
            y_preds = val_preds.cpu().numpy()
            # compute ROC AUC if binary classification
            accuracy, f1, precision, recall, roc_auc = self.classification_metrics(y_preds, y_scores, y_true)
            # add to testing dict
            val_class_dict = {
                "roc_auc": roc_auc,
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall,
                "f1_score": f1
            }
        else:
            val_class_dict = {
                "roc_auc": None,
                "accuracy": None,
                "precision": None,
                "recall": None,
                "f1_score": None
            }


        # Print validation results
        sys.stdout.write(
            f" - Val.-Loss: {mean_loss:.4e} - "
            f"Val.-Accuracy: {mean_accuracy:.4f}"
        )

        # Log metrics if writer is available
        self.writer.add_scalar('Loss/validation', mean_loss, epoch)
        self.writer.add_scalar("Accuracy/validation", mean_accuracy, epoch)

        val_dict =  {"val_epoch_loss": mean_loss, "val_epoch_accuracy": mean_accuracy}
        # appand classification metrics
        val_dict.update(val_class_dict)
        # validation metrics
        print("Validation results : ", val_dict)
        return val_dict



    def predict(self, data_loader, get_scores=False, get_labels=False):
        """Make predictions on a dataset"""
        self.model.eval()
        predictions = []
        scores = []
        labels = []

        with torch.no_grad():
            for batch_idx, (data, y) in enumerate(data_loader):
                if not isinstance(data, list):
                    data, y = data.float().to(self.device), y.long().to(self.device)
                elif C.torch_geometric:
                    data, coods = data
                    data = data.to(self.device)
                    # data = [d.to(self.device) for d in data]
                    y = y.long().to(self.device)
                else:
                    data = [d.to(self.device) for d in data]
                    y = y.long().to(self.device)
                outputs = self.model(data)

                probs = torch.softmax(outputs, dim=1)
                if get_scores:
                    scores.append(probs.detach().cpu().numpy())
                if get_labels:
                    y = y.long().detach().cpu().numpy()
                    labels.append(y)
                preds = probs.argmax(dim=1)
                predictions.append(preds.cpu().numpy())

                # outputs = self.model(data)
                # pred = torch.sigmoid(outputs) >= 0.5
                # predictions.append(pred.cpu().numpy())
        if get_scores and not get_labels:
            return np.concatenate(predictions), np.concatenate(scores)
        elif get_labels and not get_scores:
            return np.concatenate(predictions), np.concatenate(labels)
        elif get_scores and get_labels:
            return np.concatenate(predictions), np.concatenate(scores), np.concatenate(labels, axis=0)
        else:
            return np.concatenate(predictions)

    def compute_embeddings(self, target_dataset):
        # if self.in_images:
        #     tester = testers.BaseTester(dataloader_num_workers=1)
        # else:
        #     tester = FaustTester(dataloader_num_workers=1)
        if self.in_images:
            # raise  NotImplementedError("Image input not supported in compute_embeddings")
            # tester = testers.BaseTester(dataloader_num_workers=1, batch_size=self.batch_size)
            tester = ImageTester(get_dataloader,  dataloader_num_workers=1, batch_size=self.batch_size, get_embeddings=True)
        elif C.torch_geometric:
            tester = TGTester(get_dataloader, dataloader_num_workers=1, batch_size=self.batch_size, get_embeddings=True)
        else:
            tester = FaustTester(dataloader_num_workers=1, get_embeddings=True)
        target_dataset.batch_channel = False

        # addapt model to get embeddings
        if hasattr(self.model, 'config_embeddings'):
            hook = self.model.config_embeddings(self.embeddings_layer_name)
        else:
            raise ValueError(f"Model does not have a method to config embeddings for layer {self.embeddings_layer_name}")

        with torch.no_grad():
            e, l = tester.get_all_embeddings(target_dataset, self.model)
        self.model.hook.remove()  # Remove the hook after use
        self.model.hook = None
        if len(l.shape)> 1:
            l = l.squeeze()
        return e, l

    def _test(self, train_embeddings, test_embeddings, train_labels, test_labels, epoch=0):
        """Test embeddings and compute accuracy metrics with visualizations"""
        print('shapes of train_embeddings, test_embeddings, train_labels, test_labels: ', train_embeddings.shape,
              test_embeddings.shape, train_labels.shape, test_labels.shape)
        print("Computing accuracy")
        accuracies, p, r = self.compute_PR_values(test_embeddings, test_labels, train_embeddings, train_labels)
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
        print('test_embedding stats before ICA: ', torch.mean(test_embeddings), torch.std(test_embeddings))
        print('train_embedding stats before ICA: ', torch.mean(train_embeddings), torch.std(train_embeddings))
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

        print("Test (self._test) set accuracy (Precision@1) = {}".format(accuracies["precision_at_1"]))

        self.writer.add_scalar('Accuracy/validation', accuracies['precision_at_1'], epoch)
        self.writer.add_scalar('P_at_1/validation', accuracies["precision_at_1"], epoch)
        self.writer.add_scalar('P_at_4/validation', accuracies["precision_at_4"], epoch)
        self.writer.add_scalar('P_at_10/validation', accuracies["precision_at_10"], epoch)
        self.writer.add_scalar("NMI/validation", accuracies["NMI"], epoch)
        self.writer.add_scalar("MAP/validation", accuracies["mean_average_precision"], epoch)
        self.writer.add_scalar("R_precision/validation", accuracies["r_precision"], epoch)
        return accuracies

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
        knn = KNNAccuracy(self.model, self.dataset, self.device, EuclideanDistance(), k=1)
        knn.embeddings = train_embeddings
        knn.labels = train_labels
        emb_query = torch.stack([e for e in test_embeddings]).to(self.device)
        y_query = torch.stack([y for y in test_labels]).to(self.device)
        p, r = knn.PR_curve(emb_query, y_query)
        p = [pp.detach().cpu().numpy() if isinstance(pp, torch.Tensor) else pp for pp in p]
        r = [rr.detach().cpu().numpy() if isinstance(rr, torch.Tensor) else rr for rr in r]
        return accuracies, p, r

    def fast_validation(self, val_dataset, amp=False):
        """Fast validation using 1-NN accuracy on the entire validation dataset"""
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
                # all_embeddings = []
                # all_labels = []
                # for data, labels in tqdm(val_loader, desc="Embedding Extraction"):
                #     if not isinstance(data, list):
                #         data, labels = data.float().to(self.device), labels.long().to(self.device)
                #     elif C.torch_geometric:
                #         data, coods = data
                #         data = data.to(self.device)
                #         labels = labels.long().to(self.device)
                #     else:
                #         data = [d.to(self.device) for d in data]
                #         labels = labels.long().to(self.device)
                #
                #     # Store embeddings and labels on CPU to save GPU memory
                #     em = self.model(data)
                #     all_embeddings.append(em.cpu())
                #     all_labels.append(labels.cpu())
                all_embeddings, all_labels = self.compute_embeddings(val_dataset)

                # all_embeddings = torch.cat(all_embeddings, dim=0).to(self.device)
                # all_labels = torch.cat(all_labels, dim=0).to(self.device)
                # convert to tensor and move to device
                all_embeddings = torch.from_numpy(all_embeddings).to(self.device)
                all_labels = torch.from_numpy(all_labels).to(self.device)

                total = all_labels.numel()

                # --- Stage 2: Compute 1-NN accuracy on the entire dataset ---
                print(f"\n Computing 1-NN accuracy for {total} samples...")

                # Option A: Faster, but memory-intensive (for reasonably sized validation sets)
                try:
                    dist_matrix = torch.cdist(all_embeddings, all_embeddings)
                    # Exclude self-comparisons by adding a large value to the diagonal
                    dist_matrix.fill_diagonal_(float('inf'))

                    # Find the index of the nearest neighbor for each sample
                    nn_indices = torch.argmin(dist_matrix, dim=1)

                    # Get the labels of the nearest neighbors
                    predicted_labels = all_labels[nn_indices]

                    correct = (predicted_labels == all_labels).sum().item()

                except torch.cuda.OutOfMemoryError:
                    # Option B: Slower, but memory-efficient (iterates in batches)
                    print("\n CUDA out of memory with full distance matrix. Switching to a slower, memory-efficient method.")
                    correct = 0

                    # Process in chunks to avoid creating a massive distance matrix
                    chunk_size = 256
                    for i in tqdm(range(0, total, chunk_size), desc="Memory-Efficient 1-NN"):
                        chunk_embeddings = all_embeddings[i:i + chunk_size]
                        chunk_labels = all_labels[i:i + chunk_size]

                        # Compute distance from the current chunk to all other embeddings
                        dist_matrix_chunk = torch.cdist(chunk_embeddings, all_embeddings)
                        dist_matrix_chunk.fill_diagonal_(float('inf'))

                        nn_indices = torch.argmin(dist_matrix_chunk, dim=1)
                        predicted_labels = all_labels[nn_indices]

                        correct += (predicted_labels == chunk_labels).sum().item()

                val_metric = correct / max(1, total)
                print(f"\n Validation 1-NN Accuracy (whole dataset): {val_metric:.4f} ({correct}/{total})")

        return val_metric

    def train_loop_steps(self,
                   eval_every_steps: int = 200,
                   report_hook=None,
                   grad_accum_steps: int = 1,
                   amp: bool = False,
                   debug_every_steps: int = 1000,
                   save_best_model_callback=None,
                   val_dataset=None):
        """
        Step-budgeted training loop for classification.
        - Counts 1 step per optimizer.step()
        - Reports to callback every `eval_every_steps`
        - Splits work across epochs implicitly via infinite loader
        """

        self.model.train()
        scaler = GradScaler(enabled=amp)

        # ---- budgets & counters ----
        max_steps = self.steps_budget

        train_loader = get_dataloader(dataset=self.dataset,
                                      batch_size=self.batch_size,
                                      num_workers=0 if C.torch_geometric else max(1, getattr(self, "num_workers", 4)),
                                      pin_memory=False if C.torch_geometric else True,)
        inf_loader = cycle(train_loader)
        loss_epoch = []
        loss_steps = []

        # continue from previous runs if fine-tuning
        global_step = int(getattr(self, "steps_global", 0))
        steps_on_dataset = len(train_loader)
        epoch = int(global_step // steps_on_dataset)
        best_loss = np.inf
        best_accuracy = 0

        # ---- main training loop ----
        if global_step >= max_steps:
            print(f"WARNING: Training already completed: {global_step} steps >= {max_steps} steps budget")
            val_metric = self.fast_validation(val_dataset, amp=amp) if val_dataset else 0
            best_accuracy = val_metric

        with tqdm(initial=global_step, total=max_steps, desc="Training steps") as pbar:
            while global_step < max_steps:
                # ---- gradient accumulation block ----
                self.optimizer.zero_grad(set_to_none=True)
                loss_accum = 0.0
                correct_predictions = 0
                total_samples = 0

                for _ in range(grad_accum_steps):
                    data, labels = next(inf_loader)

                    # send to device (handles list / torch_geometric / tensor)
                    if not isinstance(data, list):
                        data, labels = data.float().to(self.device), labels.float().to(self.device)
                    elif getattr(C, "torch_geometric", False):
                        data, _coords = data
                        data = data.to(self.device)
                        labels = labels.float().to(self.device)
                    else:
                        data = [d.to(self.device) for d in data]
                        labels = labels.float().to(self.device)

                    with autocast(enabled=amp):
                        outputs = self.model(data)

                        # Ensure output and labels have compatible shapes
                        if outputs.shape != labels.shape:
                            labels = torch.nn.functional.one_hot(labels.to(torch.int64), num_classes=3).float()
                            outputs = outputs.view(labels.shape)

                        loss_value = self.loss_fcn(outputs, labels)

                        # Calculate accuracy
                        predictions = torch.sigmoid(outputs) >= 0.5
                        correct_predictions += (predictions == (labels >= 0.5)).sum().item()
                        total_samples += labels.numel()

                    scaler.scale(loss_value / grad_accum_steps).backward()
                    loss_accum += float(loss_value.detach().float())

                # ---- end of gradient accumulation block ----

                # one optimizer step = one counted "step"
                torch_utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                scaler.step(self.optimizer)
                scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                global_step += 1
                self.steps_global = global_step
                loss_epoch.append(loss_accum)
                loss_steps.append(loss_accum)

                accuracy = correct_predictions / total_samples if total_samples > 0 else 0

                pbar.set_description(f"step {global_step}/{max_steps}: loss={loss_accum:.4e} acc={accuracy:.4f} best_loss={best_loss:.4e} best_acc={best_accuracy:.4f}")
                pbar.update(1)

                # ---------- lightweight console/tensorboard logging ----------
                if (global_step % 10) == 0 or global_step == 1:
                    self.writer.add_scalar('Loss/batch_training', loss_accum, global_step)

                if (global_step % eval_every_steps) == 0 or global_step >= max_steps:
                    # cheap validation metric on a small, fixed val set
                    val_metric = self.fast_validation(val_dataset, amp=amp) if val_dataset else 0
                    if val_metric > best_accuracy:
                        best_accuracy = val_metric
                        _epoch_computed = global_step // steps_on_dataset
                        if save_best_model_callback is not None:
                            save_best_model_callback(self.model, _epoch_computed)

                    # send to callback
                    if report_hook is not None:
                        report_hook(global_step, float(val_metric))

                    # log scalars
                    self.writer.add_scalar('Val/proxy_metric', float(val_metric), global_step)
                    self.writer.add_scalar('Learning Rate', float(self.optimizer.param_groups[0]["lr"]), global_step)
                    # put model to train
                    self.model.train()

                # taking the epoch from the global step and steps on dataset
                if global_step % steps_on_dataset == 0 or global_step >= max_steps:
                    print(f"--- Finished epoch {epoch} ---")
                    loss_avg_epoch = float(np.mean(loss_epoch)) if len(loss_epoch) > 0 else 0.0
                    if best_loss > loss_avg_epoch:
                        best_loss = loss_avg_epoch
                    self.writer.add_scalar('Loss/training', loss_avg_epoch, epoch)
                    epoch += 1
                    loss_epoch = []

                # final stop if budget met
                if global_step >= max_steps:
                    print(f"Reached the maximum number of training steps: {max_steps}. Stopping training.")
                    break

        training_avg_loss = float(np.mean(loss_steps)) if len(loss_steps) > 0 else 0.0
        return {
            "epoch_loss": training_avg_loss,
            "epoch_accuracy": 0.0,
            "epoch": epoch,
            'steps': global_step,
            "best_loss": best_loss,
            "best_accuracy": best_accuracy,
        }

    def save_checkpoint(self, epoch, training_history):
        """Save training checkpoint with epoch and global steps info"""
        if C.dataset_config.get('use_folds', False):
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
        """Load training checkpoint and restore training state"""
        if C.dataset_config.get('use_folds', False):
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

    def save_model(self, path):
        """Save model to disk"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'training_history': self.training_history,
        }, path)

    def load_model(self, path):
        """Load model from disk"""
        checkpoint = torch.load(path)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.training_history = checkpoint['training_history']
