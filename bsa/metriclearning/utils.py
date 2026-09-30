from pytorch_metric_learning.distances import LpDistance as LpDistancePML, CosineSimilarity as CosineSimilarityPML
from pytorch_metric_learning.utils.accuracy_calculator import AccuracyCalculator as AC, try_getting_not_lone_labels, \
    nan_accuracy, precision_at_k
from pytorch_metric_learning.utils.inference import CustomKNN

from bsa.config import Config

C = Config()

import numpy as np
from matplotlib import pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset
from bsa.metriclearning.distances import CosineDistance, EuclideanDistance
from pytorch_metric_learning import losses, reducers, miners
from bsa.losses.softtriplet_and_NLL import TripletAndNLLLoss
from bsa.losses.triplet_margin_and_NLL import TripletMarginAndNLLLoss


def reduce_dataset(val_dataset, N):
    class ReducedDataset(Dataset):
        def __init__(self, dataset, N):
            self.dd = dataset
            self.N = N

        def __len__(self):
            return self.N

        def __getitem__(self, idx):
            return self.dd[idx]

        def __iter__(self):
            for i in range(self.N):
                yield self.dd[i]

    return ReducedDataset(val_dataset, N)


class PCAprojection:
    def __init__(self, n_components=2):
        self.n_components = n_components
        self._pca = None
        self._scaler = StandardScaler()

    def fit(self, x, y):
        pca = PCA(n_components=self.n_components)
        # copy x, and y to numpy
        xx = x.detach().cpu().numpy()
        yy = y.detach().cpu().numpy()
        # remove nan rows
        mask = ~np.isnan(xx).any(axis=1)
        xx = xx[mask]
        yy = yy[mask]

        z = self._scaler.fit_transform(xx)
        mask = ~np.isnan(z).any(axis=1)
        z = z[mask]
        yy = yy[mask]
        try:
            pca.fit(z)
            z = pca.transform(z)
        except Exception as e:
            print('erro while PCA fitting: ', e)
            print('tryining with xx')
            pca.fit(xx)
            z = pca.transform(xx)
        self._pca = pca
        return z, yy

    def transform(self, x, y=None):
        if self._pca is None:
            raise ValueError("PCAprojection not fitted yet. Call 'fit' with training data before using 'transform'.")
        xx = x.detach().cpu().numpy()
        yy = None if y is None else y.detach().cpu().numpy()
        x_scaled = self._scaler.transform(xx)
        z = self._pca.transform(x_scaled)
        return z, yy


class UMapProjection:
    def __init__(self, n_components=2):
        self.n_components = n_components
        self._umap = None
        self._scaler = StandardScaler()

    def fit(self, x, y):
        # fit umap
        from umap import UMAP
        reducer = UMAP(n_components=self.n_components)
        # copy x, and y to numpy
        xx = x.detach().cpu().numpy()
        yy = y.detach().cpu().numpy()
        # remove nan rows
        mask = ~np.isnan(xx).any(axis=1)
        xx = xx[mask]
        yy = yy[mask]
        z = self._scaler.fit_transform(xx)
        mask = ~np.isnan(z).any(axis=1)
        z = z[mask]
        yy = yy[mask]
        try:
            reducer.fit(z)
            z = reducer.transform(z)
        except Exception as e:
            print('erro while umap fitting: ', e)
            print('tryining with xx')
            reducer.fit(xx)
            z = reducer.transform(xx)
        self._umap = reducer
        return z, yy
    def transform(self, x, y=None):
        if self._umap is None:
            raise ValueError("UMapProjection not fitted yet. Call 'fit' with training data before using 'transform'.")
        xx = x.detach().cpu().numpy()
        yy = None if y is None else y.detach().cpu().numpy()
        x_scaled = self._scaler.transform(xx)
        z = self._umap.transform(x_scaled)
        return z, yy

class ICAProjection:
    def __init__(self, n_components=2):
        self.n_components = n_components
        self._ica = None
        self._scaler = StandardScaler()

    def fit(self, x, y):
        from sklearn.decomposition import FastICA
        ica = FastICA(n_components=self.n_components, random_state=0)
        # copy x, and y to numpy
        xx = x.detach().cpu().numpy()
        yy = y.detach().cpu().numpy()
        # remove nan rows
        mask = ~np.isnan(xx).any(axis=1)
        xx = xx[mask]
        yy = yy[mask]
        x_scaled = self._scaler.fit_transform(xx)
        mask = ~np.isnan(x_scaled).any(axis=1)
        x_scaled = x_scaled[mask]
        yy = yy[mask]
        try:
            ica.fit(x_scaled)
            z = ica.transform(x_scaled)
        except Exception as e:
            print('error while ica fitting: ', e)
            print('tryining with xx')
            ica.fit(xx)
            z = ica.transform(xx)
        self._ica = ica
        return z, yy

    def transform(self, x, y=None):
        if self._ica is None:
            raise ValueError("ICAProjection not fitted yet. Call 'fit' with training data before using 'transform'.")
        xx = x.detach().cpu().numpy()
        yy= None if y is None else y.detach().cpu().numpy()
        x_scaled = self._scaler.transform(xx)
        z = self._ica.transform(x_scaled)
        return z, yy


def plot_embeddings(z, labels, step):
    """
    Plot 2D embeddings with logarithmic scaling for point sizes.

    z: numpy array of shape (N, 2) - 2D embeddings labels: numpy array of shape (N,) - class labels
    step: int step of training, or so.

    """

    n_samples = len(z)
    n_classes = len(np.unique(labels))

    # Logarithmic scaling for point size
    # point_size ranges from ~50 (small datasets) to ~0.1 (large datasets)
    point_size = max(0.1, 100 / np.log10(n_samples + 10))

    # Adaptive alpha
    alpha = max(0.3, min(0.9, 1000 / n_samples))

    # Adaptive figure size
    figsize = min(14, max(8, 8 + np.log10(n_samples)))

    # Create figure
    fig, ax = plt.subplots(figsize=(figsize, figsize))

    # Extract coordinates
    xx, yy = z[:, 0], z[:, 1]

    # Choose colormap
    if n_classes <= 10:
        cmap = 'tab10'
    elif n_classes <= 20:
        cmap = 'tab20'
    else:
        cmap = 'hsv'  # Continuous colormap for many classes

    # Create scatter plot
    scatter = ax.scatter(xx, yy, c=labels, cmap=cmap,
                         s=point_size, alpha=alpha,
                         edgecolors='none')  # Remove edges for dense plots

    # Adaptive legend/colorbar
    if n_classes <= 15 and n_samples < 10000:
        legend = ax.legend(*scatter.legend_elements(),
                           title="Classes",
                           loc='center left',
                           bbox_to_anchor=(1, 0.5),
                           markerscale=max(1, 10 / point_size))
    else:
        plt.colorbar(scatter, ax=ax, label='Class', shrink=0.8)

    # Title and labels
    ax.set_title(f'Embeddings at Step {step}\n'
                 f'({n_samples:,} samples, {n_classes} classes)',
                 fontsize=12, pad=10)
    ax.set_xlabel('Dimension 1', fontsize=10)
    ax.set_ylabel('Dimension 2', fontsize=10)
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)

    # Equal aspect ratio for embeddings
    ax.set_aspect('equal', adjustable='box')

    #plt.tight_layout()

    return fig

def fig2img(fig):
    # get the image array form fig matplotlib figure
    fig.canvas.draw()
    try:
        img = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    except AttributeError as e:
        # attempt to upgrade to numpy 2.2
        print("numpy compatibility error: ", e)
        img = np.frombuffer(fig.canvas.tostring_argb(), dtype=np.uint8)
        img = img.reshape(fig.canvas.get_width_height()[::-1] + (4,))
        # Remove alpha channel (first channel in ARGB format)
        # ARGB format: [Alpha, Red, Green, Blue]
        img = img[:, :, 1:]  # Keep only RGB (channels 1, 2, 3)

    img = img.reshape(fig.canvas.get_width_height()[::-1] + (3,))
    # transpose the image CWH
    img = img.transpose((2, 0, 1))
    return img


def log_gradients(model, writer, step_global):
    for name, param in model.named_parameters():
        if param.requires_grad and param.grad is not None:
            writer.add_histogram(f'gradients/{name}', param.grad, step_global)
            writer.add_scalar(f'gradients/{name}_mean', param.grad.mean(), step_global)
            writer.add_scalar(f'gradients/{name}_std', param.grad.std(), step_global)
            writer.add_scalar(f'gradients/{name}_max', param.grad.max(), step_global)
            writer.add_scalar(f'gradients/{name}_min', param.grad.min(), step_global)


def get_distance_function(distance_type, *args, **kwargs):
    # filter arguments for distance functions
    valid_args = ['p', 'normalize_embeddings', 'collect_stats', 'is_inverted', 'power']
    distance_args = {k: v for k, v in kwargs.items() if k in valid_args}
    if distance_type.lower() == 'euclidean':
        return EuclideanDistance(**distance_args)
    elif distance_type.lower() == 'cosine':
        return CosineDistance(**distance_args)
    else:
        raise ValueError(f"Unknown distance type: {distance_type}. Supported types are 'euclidean' and 'cosine'.")


def get_loss_fcn(loss_type, distance_fcn, **kwargs):
    loss_args = C.training.get('loss_args')
    if loss_type.lower() == 'soft_triplet':
        num_classes = C.descriptors['num_classes']
        embedding_size = C.descriptors['embeddings_dim']  # last layer size

        assert isinstance(embedding_size, int), "Embedding cannot be found in the layers_conf, it is not an integer."
        loss = losses.SoftTripleLoss(num_classes,
                                     embedding_size,
                                     centers_per_class=loss_args['centers_per_class'],
                                     la=loss_args['la'],
                                     gamma=loss_args['gamma'],
                                     margin=loss_args['margin'],
                                     )
        return loss
    elif loss_type.lower() == 'triplet':
        MARGIN = loss_args['margin']
        threshold = loss_args['threshold']
        reducer = reducers.ThresholdReducer(low=threshold)
        loss = losses.TripletMarginLoss(margin=MARGIN, distance=distance_fcn, reducer=reducer)
        return loss
    elif loss_type.lower() == 'contrastive':
        MARGIN = loss_args['margin']
        threshold = loss_args['threshold']
        reducer = reducers.ThresholdReducer(low=threshold)
        loss = losses.ContrastiveLoss(margin=MARGIN, distance=distance_fcn, reducer=reducer)
        return loss
    elif loss_type.lower() == 'nce':
        temperature = loss_args.get('temperature', 0.07)
        loss = losses.NTXentLoss(temperature=temperature, distance=distance_fcn)
        return loss
    elif loss_type.lower() == "proxyncaloss":
        temperature_inverse = loss_args.get('ProxyNCAScale', 1.0)
        loss = losses.ProxyNCALoss(num_classes=C.descriptors['num_classes'], embedding_size=C.descriptors['embeddings_dim'], softmax_scale=temperature_inverse, distance=distance_fcn)
        return loss
    elif loss_type.lower() == "triplet_margin_and_nll":
        MARGIN = loss_args['margin']
        threshold = loss_args['threshold']
        reducer = reducers.ThresholdReducer(low=threshold)
        loss = TripletMarginAndNLLLoss(margin=MARGIN, distance=distance_fcn, reducer=reducer)
        return loss
    elif loss_type.lower() == "softtriplet_and_nll":
        num_classes = C.descriptors['num_classes']
        embedding_size = C.descriptors['embeddings_dim']  # last layer size

        assert isinstance(embedding_size, int), "Embedding cannot be found in the layers_conf, it is not an integer."
        loss = TripletAndNLLLoss(num_classes,
                                 embedding_size,
                                 centers_per_class=loss_args['centers_per_class'],
                                 la=loss_args['la'],
                                 gamma=loss_args['gamma'],
                                 margin=loss_args['margin'],
                                 )
        return loss
    else:
        raise ValueError(f"Unknown loss type: {loss_type}. Supported types are 'triplet', 'contrastive', and 'nce'.")


def get_miner(miner_type, distance_fcn, **kwargs):
    miner_args = C.training['miner_args']
    if miner_type.lower() == 'triplet':
        MARGIN = miner_args['margin']
        type_margin = miner_args.get('type_margin', 'semihard')
        kminer_args = {}
        return miners.TripletMarginMiner(
            margin=MARGIN, distance=distance_fcn, type_of_triplets=type_margin, **kminer_args)
    else:
        raise ValueError(f"Unknown miner type: {miner_type}. Supported types are 'triplet'.")


def pca_projection(X, y, n_components=2):
    """ compute the PCA projection of the data X and return the projected data and labels """
    from bsa.metriclearning.utils import PCAprojection
    pca = PCAprojection(n_components=n_components)
    z, yy = pca.fit(X, y)
    return z, yy


class AccuracyCalculatorV2(AC):
    def __init__(self, *args, **kwargs):
        distance_fcn = kwargs.pop('distance_name', 'L2')
        if isinstance(distance_fcn, str):
            if distance_fcn == 'L2':
                distance_fcn = LpDistancePML(p=2, normalize_embeddings=False, power=2)
            elif distance_fcn == 'cosine':
                distance_fcn = CosineSimilarityPML()
            else:
                raise ValueError(f"Unknown distance function: {distance_fcn}. Supported are 'L2' and 'cosine'.")
        knn_fcn = CustomKNN(distance_fcn)
        kwargs['knn_func'] = knn_fcn
        super().__init__(*args, **kwargs)
        self.avg_of_avgs = False

    def calculate_precision_at_4(
            self, knn_labels, query_labels, not_lone_query_mask, label_counts, **kwargs
    ):
        knn_labels, query_labels = try_getting_not_lone_labels(
            knn_labels, query_labels, not_lone_query_mask
        )
        if knn_labels is None:
            return nan_accuracy(label_counts[0], self.return_per_class)
        return precision_at_k(
            knn_labels,
            query_labels[:, None],
            4,  # k=2
            self.avg_of_avgs,
            self.return_per_class,
            self.label_comparison_fn,
        )

    def calculate_precision_at_10(
            self, knn_labels, query_labels, not_lone_query_mask, label_counts, **kwargs
    ):
        knn_labels, query_labels = try_getting_not_lone_labels(
            knn_labels, query_labels, not_lone_query_mask
        )
        if knn_labels is None:
            return nan_accuracy(label_counts[0], self.return_per_class)
        return precision_at_k(
            knn_labels,
            query_labels[:, None],
            10,  # k=4
            self.avg_of_avgs,
            self.return_per_class,
            self.label_comparison_fn,
        )


class AccuracyCalculator(AC):
    # def __init__(self, *args, **kwargs):
    #     distance_fcn = kwargs.pop('distance_name', 'L2')
    #     if isinstance(distance_fcn, str):
    #         if distance_fcn == 'L2':
    #             distance_fcn = LpDistancePML(p=2)
    #         elif distance_fcn == 'cosine':
    #             distance_fcn = CosineSimilarityPML()
    #         else:
    #             raise ValueError(f"Unknown distance function: {distance_fcn}. Supported are 'L2' and 'cosine'.")
    #     knn_fcn = CustomKNN(distance_fcn)
    #     kwargs['knn_func'] = knn_fcn
    #     super().__init__(*args, **kwargs)
    #     self.avg_of_avgs = True

    def calculate_precision_at_4(
            self, knn_labels, query_labels, not_lone_query_mask, label_counts, **kwargs
    ):
        knn_labels, query_labels = try_getting_not_lone_labels(
            knn_labels, query_labels, not_lone_query_mask
        )
        if knn_labels is None:
            return nan_accuracy(label_counts[0], self.return_per_class)
        return precision_at_k(
            knn_labels,
            query_labels[:, None],
            4,  # k=2
            self.avg_of_avgs,
            self.return_per_class,
            self.label_comparison_fn,
        )

    def calculate_precision_at_10(
            self, knn_labels, query_labels, not_lone_query_mask, label_counts, **kwargs
    ):
        knn_labels, query_labels = try_getting_not_lone_labels(
            knn_labels, query_labels, not_lone_query_mask
        )
        if knn_labels is None:
            return nan_accuracy(label_counts[0], self.return_per_class)
        return precision_at_k(
            knn_labels,
            query_labels[:, None],
            10,  # k=4
            self.avg_of_avgs,
            self.return_per_class,
            self.label_comparison_fn,
        )
