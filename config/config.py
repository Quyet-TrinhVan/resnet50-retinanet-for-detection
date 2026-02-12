import torch
import os

os.makedirs("checkpoints", exist_ok=True)
CHECKPOINT_DIR="checkpoints"

SAVE_PATH=f"{CHECKPOINT_DIR}/best_model.pth"

TRAIN_IMAGE_DIR="dataset/train/images"
TRAIN_LABEL_DIR="dataset/train/labels"
VAL_IMAGE_DIR="dataset/val/images"
VAL_LABEL_DIR="dataset/val/labels"

FIGURE_DIR="figures"

DEVICE=torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMAGE_SIZE=512
NUM_CLASSES=12
NUM_EPOCHS=30
BATCH_SIZE=8
NUM_WORKERS=4
LR=1e-4
WEIGHT_DECAY=1e-4
PATIENCE=7
MIN_DELTA=0.001