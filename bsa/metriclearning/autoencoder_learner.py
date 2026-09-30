import os

import torch
import torch.nn as nn
import torch.optim as optim
from pytorch_metric_learning import testers
from torch.utils.tensorboard import SummaryWriter
import torch.nn.utils as torch_utils
from tqdm import tqdm
import numpy as np
import sys

from bsa.metriclearning.Testers import FaustTester, TGTester
from bsa.metriclearning.metric_learner import MetricLearnerBase
from bsa.utils_tg import get_dataloader
from bsa.metriclearning.utils import plot_embeddings, log_gradients, pca_projection
from bsa.config import Config

C = Config()


class AutoencoderLearner(MetricLearnerBase):
    def __init__(self, model, dataset, device, batch_size=16, iteration_steps=100, **kwargs):
        self.model = model
        self.dataset = dataset
        self.device = device
        self.loss_fcn = nn.MSELoss()  # Default loss for reconstruction
        self.iteration_steps = iteration_steps
        self.batch_size = batch_size

        # Optimizer
        init_lr = kwargs.get('init_lr')
        self.weight_decay = kwargs.get('weight_decay')
        self.optimizer = optim.AdamW(
            params=self.model.parameters(),
            lr=init_lr,
            weight_decay=self.weight_decay,
            eps=1e-07
        )
        self.optimizer.param_groups[0]["initial_lr"] = init_lr

        # Training history and parameters
        self.training_history = {}
        self.best_loss = np.inf
        self.stale_counter = 0
        self.decay_rate = kwargs.get('decay_rate')
        self.decay_steps = kwargs.get('decay_steps')
        self.prev_steps = 0

        # TensorBoard writer
        self.logging_dir = kwargs['logging_dir'] if 'logging_dir' in kwargs else '/path/to/logs'
        self.exp_number = kwargs['exp_number'] if 'exp_number' in kwargs else 0
        tensorboard_dir = os.path.join(self.logging_dir, 'runs', "exp_" + str(self.exp_number))
        if not os.path.exists(tensorboard_dir):
            os.makedirs(tensorboard_dir)
        self.writer = SummaryWriter(tensorboard_dir)
        self.embeddings_layer_name = kwargs.get('embeddings_layer_name')
        self.in_images = kwargs.get('in_images', False)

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
        total_mse = 0
        total_samples = 0

        # Create DataLoader
        loader = get_dataloader(self.dataset, batch_size=self.batch_size, num_workers=1)

        for batch_idx, (data, _) in (
        pbar := tqdm(enumerate(loader), desc=f"Training epoch {epoch}", total=len(loader))):
            if not isinstance(data, list):
                data = data.float().to(self.device)
            elif C.torch_geometric:
                data, coords = data
                data = data.to(self.device)
            else:
                data = (d.to(self.device) for d in data)

            # Forward pass
            self.optimizer.zero_grad()
            reconstructed = self.model(data)

            # Calculate loss - autoencoder compares output to input
            loss_value = self.loss_fcn(reconstructed, data)

            # Backward pass
            loss_value.backward()
            torch_utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            # Track metrics
            loss_epoch.append(loss_value.item())
            mse_error = torch.nn.functional.mse_loss(reconstructed, data, reduction='sum').item()
            total_mse += mse_error
            total_samples += data.numel() if not isinstance(data, list) else sum(d.numel() for d in data)

            # Update progress bar
            pbar.set_description(f"Loss {epoch}: {loss_value:.4e}")

            step += 1
            step_global = self.prev_steps + step
            self.writer.add_scalar('Loss/batch_training', loss_value, step_global)
            if step == 0 or step % 10 == 0:
                # log gradients
                log_gradients(self.model, self.writer, step_global)

        # update prev_steps
        self.prev_steps += step

        # Calculate metrics
        epoch_loss = np.mean(loss_epoch) if loss_epoch else 0
        reconstruction_error = total_mse / total_samples if total_samples > 0 else 0
        self.writer.add_scalar('Loss/training', epoch_loss, epoch)
        self.writer.add_scalar("Accuracy/training", reconstruction_error, epoch)  # Keep same label name
        self.writer.add_scalar('Learning Rate', self.optimizer.param_groups[0]['lr'], epoch)

        return {
            "epoch_loss": epoch_loss,
            "epoch_accuracy": reconstruction_error  # Use same key as ClassificationLearner
        }

    def train_metrics(self, train_dataset, train_dict, epoch=0):
        return train_dict

    def visualize_embedding(self, train_dataset, val_dataset, epoch, embeddings_layer_name):
        """Visualize latent space embeddings using PCA or t-SNE"""
        if self.in_images:
            tester = testers.BaseTester(dataloader_num_workers=1, batch_size=self.batch_size)
        elif C.torch_geometric:
            tester = TGTester(get_dataloader, dataloader_num_workers=1, batch_size=self.batch_size)
        else:
            tester = FaustTester(dataloader_num_workers=1, batch_size=self.batch_size)

        train_dataset.batch_channel = False
        val_dataset.batch_channel = False

        # Configure model to get embeddings
        if hasattr(self.model, 'config_embeddings'):
            hook = self.model.config_embeddings(embeddings_layer_name)
        else:
            raise ValueError(f"Model does not have a method to config embeddings for layer {layer_name}")

        with torch.no_grad():
            train_embeddings, train_labels = tester.get_all_embeddings(train_dataset, self.model)
            val_embeddings, val_labels = tester.get_all_embeddings(val_dataset, self.model)
        self.model.hook.remove()  # Remove the hook after use
        self.model.hook = None

        # Log PCA projection to TensorBoard
        z_train, yy_train = pca_projection(train_embeddings, train_labels)
        fig = plot_embeddings(z_train, yy_train, step=epoch)
        self.writer.add_figure("Embeddings/train", fig, global_step=epoch)
        z_val, yy_val = pca_projection(val_embeddings, val_labels)
        fig = plot_embeddings(z_val, yy_val, step=epoch)
        self.writer.add_figure("Embeddings/validation", fig, global_step=epoch)

    def visualize_reconstructions(self, val_dataset, epoch, num_samples=5):
        """Visualize original and reconstructed samples"""
        self.model.eval()
        val_loader = get_dataloader(val_dataset, batch_size=num_samples, num_workers=1)

        # Get one batch of data
        data, _ = next(iter(val_loader))
        if not isinstance(data, list):
            data = data.float().to(self.device)
        elif C.torch_geometric:
            data, _ = data
            data = data.to(self.device)
        else:
            data = (d.to(self.device) for d in data)

        # Generate reconstructions
        with torch.no_grad():
            reconstructed = self.model(data)

        # Create figure with original and reconstructed samples
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, num_samples, figsize=(15, 5))
        if self.in_images:
            for i in range(num_samples):
                # Original
                axes[0, i].imshow(data[i].cpu().permute(1, 2, 0).numpy())
                axes[0, i].set_title("Original")
                axes[0, i].axis("off")
                # Reconstructed
                axes[1, i].imshow(reconstructed[i].cpu().permute(1, 2, 0).numpy())
                axes[1, i].set_title("Reconstructed")
                axes[1, i].axis("off")
        else:
            # For non-image data, you might need a different visualization
            pass

        self.writer.add_figure("Reconstructions", fig, global_step=epoch)

    def validation_loop(self, val_dataset, epoch=0, train_dataset=None):
        """Validate the model on a validation dataset"""
        self.model.eval()
        train_dataset = train_dataset if train_dataset is not None else self.dataset
        embeddings_layer_name = 'encoder'  # Default latent space layer
        if epoch == 0 or epoch % 5 == 0:
            self.visualize_embedding(train_dataset, val_dataset, epoch, embeddings_layer_name)
            self.visualize_reconstructions(val_dataset, epoch)

        val_loader = get_dataloader(val_dataset, batch_size=self.batch_size, num_workers=1)

        val_loss = []
        total_mse = 0
        total_samples = 0
        step = 0

        with torch.no_grad():
            for batch_idx, (data, _) in (
                    pbar := tqdm(enumerate(val_loader), desc="Validation",
                                 total=min(len(val_loader), self.iteration_steps))):
                if not isinstance(data, list):
                    data = data.float().to(self.device)
                elif C.torch_geometric:
                    data, coords = data
                    data = data.to(self.device)
                else:
                    data = (d.to(self.device) for d in data)

                # Forward pass
                reconstructed = self.model(data)

                # Calculate loss
                loss_value = self.loss_fcn(reconstructed, data)
                val_loss.append(loss_value.item())

                # Calculate reconstruction error
                mse_error = torch.nn.functional.mse_loss(reconstructed, data, reduction='sum').item()
                total_mse += mse_error
                total_samples += data.numel() if not isinstance(data, list) else sum(d.numel() for d in data)

                # Update progress bar
                pbar.set_description(f"Validation loss: {loss_value:.4e}")

                step += 1
                if step >= self.iteration_steps:
                    break

        # Calculate metrics
        mean_loss = np.mean(val_loss) if len(val_loss) != 0 else 0
        reconstruction_error = total_mse / total_samples if total_samples > 0 else 0

        # Print validation results
        sys.stdout.write(
            f" - Val.-Loss: {mean_loss:.4e} - "
            f"Val.-ReconError: {reconstruction_error:.4f}"
        )

        # Log metrics using same labels as ClassificationLearner
        self.writer.add_scalar('Loss/validation', mean_loss, epoch)
        self.writer.add_scalar("Accuracy/validation", reconstruction_error, epoch)

        return {"val_epoch_loss": mean_loss, "val_epoch_accuracy": reconstruction_error}

    def reconstruct(self, data_loader):
        """Generate reconstructions for a dataset"""
        self.model.eval()
        reconstructions = []

        with torch.no_grad():
            for batch_idx, (data, _) in enumerate(data_loader):
                if not isinstance(data, list):
                    data = data.float().to(self.device)
                else:
                    data = (d.to(self.device) for d in data)

                outputs = self.model(data)
                reconstructions.append(outputs.cpu().numpy())

        return np.vstack(reconstructions)

    def encode(self, data_loader):
        """Encode data to latent space"""
        if not hasattr(self.model, 'encode'):
            raise NotImplementedError("Model does not have an encode method")

        self.model.eval()
        encodings = []

        with torch.no_grad():
            for batch_idx, (data, _) in enumerate(data_loader):
                if not isinstance(data, list):
                    data = data.float().to(self.device)
                else:
                    data = (d.to(self.device) for d in data)

                latent = self.model.encode(data)
                encodings.append(latent.cpu().numpy())

        return np.vstack(encodings)

    def compute_embeddings(self, target_dataset):
        if self.in_images:
            tester = testers.BaseTester(dataloader_num_workers=1, batch_size=self.batch_size)
        elif C.torch_geometric:
            tester = TGTester(get_dataloader, dataloader_num_workers=1, batch_size=self.batch_size)
        else:
            tester = FaustTester(dataloader_num_workers=1, batch_size=self.batch_size)

        target_dataset.batch_channel = False

        # addapt model to get embeddings
        if hasattr(self.model, 'config_embeddings'):
            hook = self.model.config_embeddings(embeddings_layer_name)
        else:
            raise ValueError(f"Model does not have a method to config embeddings for layer {embeddings_layer_name}")
        with torch.no_grad():
            e, l = tester.get_all_embeddings(target_dataset, self.model)
        self.model.hook.remove()  # Remove the hook after use
        self.model.hook = None
        return e, l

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
