import os
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.retinanet import RetinaNet
from dataloader.dataloader import DetectionDataset, collate_fn
from dataloader.transform import build_transform


# =========================
# Train One Epoch
# =========================
def train_one_epoch(model, loader, optimizer, scaler, device):
    model.train()

    total_loss = 0.0
    total_cls = 0.0
    total_reg = 0.0

    pbar = tqdm(loader)

    for images, targets in pbar:

        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
            losses = model(images, targets)
            loss = losses["loss_total"]

        optimizer.zero_grad()

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        total_cls += losses["loss_cls"].item()
        total_reg += losses["loss_reg"].item()

        pbar.set_description(
            f"Loss: {loss.item():.4f} | "
            f"Cls: {losses['loss_cls'].item():.4f} | "
            f"Reg: {losses['loss_reg'].item():.4f}"
        )

    return (
        total_loss / len(loader),
        total_cls / len(loader),
        total_reg / len(loader),
    )


# =========================
# Main Training
# =========================
def main():

    # -------- Device --------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # -------- Model --------
    model = RetinaNet(num_classes=12).to(device)

    # -------- Dataset --------
    train_dataset = DetectionDataset(
        images_dir="dataset/train/images",
        labels_dir="dataset/train/labels",
        transforms=build_transform(train=True, size=512)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=8,
        shuffle=True,
        num_workers=4,
        collate_fn=collate_fn
    )

    # -------- Optimizer --------
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4,
        weight_decay=1e-4
    )

    # -------- Scheduler --------
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=10,
        gamma=0.1
    )

    # -------- AMP --------
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    # -------- Training Loop --------
    num_epochs = 30

    os.makedirs("checkpoints", exist_ok=True)

    for epoch in range(num_epochs):

        loss, cls_loss, reg_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            device
        )

        scheduler.step()

        print(
            f"Epoch [{epoch+1}/{num_epochs}] "
            f"Total: {loss:.4f} | "
            f"Cls: {cls_loss:.4f} | "
            f"Reg: {reg_loss:.4f}"
        )

        torch.save(
            {
                "epoch": epoch + 1,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict()
            },
            f"checkpoints/retinanet_epoch_{epoch+1}.pth"
        )


if __name__ == "__main__":
    main()
