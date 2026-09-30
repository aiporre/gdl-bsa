import os
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from bsa.metriclearning.utils import reduce_dataset
from umap import UMAP

from bsa.models.geodesic.geocnn import CovarianceLayer
from bsa.config import Config

C = Config()


def compute_covariances(signal):
    # signal is PxN
    print(signal.shape)
    # compute the mean along vertices N
    mean = np.mean(signal, axis=1)
    # compute the PxP integration along the vertices N
    cov = np.dot(signal - mean[:, None], (signal - mean[:, None]).T)
    # concatenate the cov P*P vector
    cov = cov.flatten()
    print('the shape of the covariance matrix:', cov.shape)
    return cov


def embedding_evaluation(imcnn,
                         test_dataset,
                         file_name,
                         metric_learner,
                         processes,
                         device,
                         pytorch_model=False,
                         curve_label="IM-CNN",
                         plot_title="Embedding Evaluation",
                         plot=True,
                         load_csv=False,
                         in_images=False,
                         embs=None,
                         labels=None,
                         ):
    # TODO move this to the Trainer Class
    """
    Evaluate the embedding quality of the model on the test dataset.

    Parameters
    ----------
    imcnn: keras.Model
        The trained IM-CNN model.
    test_dataset: tf.data.Dataset
        The test dataset.
    file_name: str
        The file name under which to store the plot and the data (without file format ending!)
    processes: int
        The amount of concurrent processes.
    pytorch_model: bool
        Whether a pytorch model is given.
    curve_label: str
        The name displayed in the plot legend.
    plot_title: str
        The title of the plot.
    plot: bool
        Whether to plot immediately.
    """
    mesh_number = 0
    shape_descriptors = []
    # labels = []
    # test_dataset = test_dataset if len(test_dataset) < 100 else reduce_dataset(test_dataset, 100)
    print('computing embeddings: ', test_dataset, 'size of test data', len(test_dataset))
    if embs is None or labels is None:
        embeddings, labels = metric_learner.compute_embeddings(test_dataset)
    else:
        embeddings, labels = embs, labels
    # convert to numpy
    if torch.is_tensor(embeddings):
        embeddings = embeddings.cpu().numpy()
    if torch.is_tensor(labels):
        labels = labels.cpu().numpy()
    # save shape descriptors and labels in a binary file
    np.save(f"{file_name}_embs.npy", embeddings)
    np.save(f"{file_name}_labels.npy", labels)

    print(embeddings.shape)
    embeddings = StandardScaler().fit_transform(embeddings)
    print(embeddings.shape)
    # compute pca 2D
    pca = PCA(n_components=2)
    pca.fit(embeddings)
    embeddings_pca = pca.transform(embeddings)
    # compute umap 2D
    umap = UMAP(n_components=2)
    umap.fit(embeddings)
    embeddings_umap = umap.transform(embeddings)
    # # compute tsne 2D
    # tsne = TSNE(n_components=2)
    # tsne.fit(embeddings)
    # embeddings_tsne = tsne.fit_transform(embeddings)
    # save the embeddings into csv files
    np.savetxt(f"{file_name}_pca.csv", embeddings_pca, delimiter=",")
    np.savetxt(f"{file_name}_umap.csv", embeddings_umap, delimiter=",")
    # np.savetxt(f"{file_name}_tsne.csv", embeddings_tsne, delimiter=",")
    np.savetxt(f"{file_name}_cov.csv", embeddings, delimiter=",")

    #
    # ###########
    # # Plotting
    # ###########
    if plot:
        plt.figure()
        plt.scatter(embeddings_pca[:, 0], embeddings_pca[:, 1], c=labels, label="PCA")
        plt.title("pca embeddings")
        plt.savefig(f"{file_name}_pca.png")
        plt.show()

        # plt.figure()
        # plt.scatter(embeddings_tsne[:, 0], embeddings_tsne[:, 1], label="TSNE")
        # plt.title("tsne embeddings")
        # plt.savefig(f"{file_name}_tsne.png")
        # plt.show()

        plt.figure()
        plt.scatter(embeddings_umap[:, 0], embeddings_umap[:, 1], c=labels, label="UMAP")
        plt.title("umap embeddings")
        plt.savefig(f"{file_name}_umap.png")
        plt.show()

    # train a simple classifier on the embeddings
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.svm import SVC
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

    X_train, X_test, y_train, y_test = train_test_split(embeddings, labels, test_size=0.2, random_state=42)

    # Logistic Regression
    clf_lr = LogisticRegression(max_iter=1000).fit(X_train, y_train)
    y_pred_lr = clf_lr.predict(X_test)
    accuracy_lr = accuracy_score(y_test, y_pred_lr)
    report_lr = classification_report(y_test, y_pred_lr)
    cm_lr = confusion_matrix(y_test, y_pred_lr)

    # MLP Classifier (2 hidden layers)
    clf_mlp = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=1000, random_state=42).fit(X_train, y_train)
    y_pred_mlp = clf_mlp.predict(X_test)
    accuracy_mlp = accuracy_score(y_test, y_pred_mlp)
    report_mlp = classification_report(y_test, y_pred_mlp)
    cm_mlp = confusion_matrix(y_test, y_pred_mlp)

    # SVM Classifier
    clf_svm = SVC().fit(X_train, y_train)
    y_pred_svm = clf_svm.predict(X_test)
    accuracy_svm = accuracy_score(y_test, y_pred_svm)
    report_svm = classification_report(y_test, y_pred_svm)
    cm_svm = confusion_matrix(y_test, y_pred_svm)

    # Print and save results
    with open(f"{file_name}_classification_report.txt", "w") as f:
        f.write(f"Logistic Regression Accuracy: {accuracy_lr}\n")
        f.write("Logistic Regression Classification Report:\n")
        f.write(report_lr)
        f.write("Logistic Regression Confusion Matrix:\n")
        f.write(np.array2string(cm_lr))
        f.write("\n\n")

        f.write(f"MLP Accuracy: {accuracy_mlp}\n")
        f.write("MLP Classification Report:\n")
        f.write(report_mlp)
        f.write("MLP Confusion Matrix:\n")
        f.write(np.array2string(cm_mlp))
        f.write("\n\n")

        f.write(f"SVM Accuracy: {accuracy_svm}\n")
        f.write("SVM Classification Report:\n")
        f.write(report_svm)
        f.write("SVM Confusion Matrix:\n")
        f.write(np.array2string(cm_svm))


