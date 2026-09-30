import torch
from pytorch_metric_learning.losses import SoftTripleLoss


class TripletAndNLLLoss(SoftTripleLoss):
    def __init__(
            self,
            num_classes,
            embedding_size,
            centers_per_class=10,
            la=20,
            gamma=0.1,
            margin=0.01,
            **kwargs
    ):
        super().__init__(
            num_classes,
            embedding_size,
            centers_per_class,
            la,
            gamma,
            margin,
            **kwargs
        )
        self.nll_loss = torch.nn.NLLLoss()

    def compute_loss(self, embeddings, labels, indices_tuple=None, ref_emb=None, ref_labels=None):
        loss_triplet_dict = super().compute_loss(embeddings, labels,
                                                 indices_tuple=indices_tuple,
                                                 ref_emb=ref_emb,
                                                 ref_labels=ref_labels)
        loss_nll = self.nll_loss(embeddings, labels)
        loss_dict = {
            "loss": {
                "losses": loss_triplet_dict['loss']['losses'] + loss_nll,
                "indices": loss_triplet_dict['loss']['indices'],
                "reduction_type": "element",
            }
        }
        self.add_weight_regularization_to_loss_dict(loss_dict, self.fc.t())
        return loss_dict
