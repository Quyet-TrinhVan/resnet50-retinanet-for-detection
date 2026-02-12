import torch
from config.config import SAVE_PATH

class EarlyStopping:
    def __init__(
        self,
        patience=5,
        min_delta=0.0,
        save_path=SAVE_PATH
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.save_path = save_path

        self.best_loss = float("inf")
        self.counter = 0
        self.early_stop = False

    def __call__(self, val_loss, model):

        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0

            torch.save(model.state_dict(), self.save_path)
            print(f"Validation improved. Model saved to {self.save_path}")

        else:
            self.counter += 1
            print(f"No improvement. Counter: {self.counter}/{self.patience}")

            if self.counter >= self.patience:
                print("Early stopping triggered.")
                self.early_stop = True
