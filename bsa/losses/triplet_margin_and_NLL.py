from pytorch_metric_learning.losses import TripletMarginLoss
import torch


class TripletMarginAndNLLLoss(TripletMarginLoss):
    def __init__(
            self,
            margin=0.05,
            swap=False,
            smooth_loss=False,
            triplets_per_anchor="all",
            **kwargs
    ):
        super().__init__(
            margin=margin,
            swap=swap,
            smooth_loss=smooth_loss,
            triplets_per_anchor=triplets_per_anchor,
            **kwargs
        )
        self.nll_loss = torch.nn.NLLLoss()
        
    def compute_loss(self, embeddings, labels, indices_tuple, ref_emb, ref_labels):
        loss_triplet_dict = super().compute_loss( embeddings, labels, indices_tuple, ref_emb, ref_labels)
        loss_nll = self.nll_loss(embeddings, labels)
        loss_dict = {
            "loss": {
                "losses": loss_triplet_dict['loss']['losses'] + loss_nll,
                "indices": loss_triplet_dict['loss']['indices'],
                "reduction_type": "triplet",
            }
        }
        # super().add_weight_regularization_to_loss_dict(loss_dict, self.fc.t())
        return loss_dict
        
