import torch
import torch.nn as nn


class SmoothL1Loss(nn.Module):
    def __init__(self, beta=1.0 / 9, reduction="sum"):
        super().__init__()
        self.beta = beta
        self.reduction = reduction

    def forward(self, preds, targets):
        """
        preds: [N,4]
        targets: [N,4]
        """

        diff = torch.abs(preds - targets)

        loss = torch.where(
            diff < self.beta,
            0.5 * diff ** 2 / self.beta,
            diff - 0.5 * self.beta
        )

        if self.reduction == "sum":
            return loss.sum()
        elif self.reduction == "mean":
            return loss.mean()
        else:
            return loss

if __name__ == "__main__":
    loss_fn = SmoothL1Loss()

    preds = torch.randn(5, 4)
    targets = torch.randn(5, 4)

    loss = loss_fn(preds, targets)
    print("Loss:", loss.item())
