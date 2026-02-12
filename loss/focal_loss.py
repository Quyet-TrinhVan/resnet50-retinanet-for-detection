import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, reduction="sum"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits, targets):
        """
        logits: [N, num_classes]
        targets: [N, num_classes] (one-hot)
        """

        # Sigmoid
        probs = torch.sigmoid(logits)

        ce_loss = F.binary_cross_entropy_with_logits(
            logits,
            targets,
            reduction="none"
        )

        p_t = probs * targets + (1 - probs) * (1 - targets)

        alpha_factor = self.alpha * targets + \
                       (1 - self.alpha) * (1 - targets)

        modulating_factor = (1.0 - p_t) ** self.gamma

        loss = alpha_factor * modulating_factor * ce_loss

        if self.reduction == "sum":
            return loss.sum()
        elif self.reduction == "mean":
            return loss.mean()
        else:
            return loss

if __name__ == "__main__":
    loss_fn = FocalLoss()

    logits = torch.randn(10, 12)
    targets = torch.zeros(10, 12)

    # giả sử anchor 0 thuộc class 3
    targets[0, 3] = 1

    loss = loss_fn(logits, targets)
    print("Loss:", loss.item())
