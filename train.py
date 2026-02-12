import os
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import numpy as np
from collections import defaultdict

from models.retinanet import RetinaNet
from dataloader.dataloader import DetectionDataset, collate_fn
from dataloader.transform import build_transform

from utils.early_stopping import EarlyStopping
from config.config import (SAVE_PATH, TRAIN_IMAGE_DIR, TRAIN_LABEL_DIR, VAL_IMAGE_DIR, VAL_LABEL_DIR, DEVICE, 
                           NUM_EPOCHS, CHECKPOINT_DIR, NUM_CLASSES, BATCH_SIZE, NUM_WORKERS,
                           LR, WEIGHT_DECAY, PATIENCE, MIN_DELTA, FIGURE_DIR, IMAGE_SIZE)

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
# Validation
# =========================
@torch.no_grad()
def validate_one_epoch(model, loader, device):
    model.eval()

    total_loss = 0.0

    for images, targets in loader:

        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        losses = model(images, targets)
        total_loss += losses["loss_total"].item()

    return total_loss / len(loader)


# =========================
# Compute Average Precision
# =========================
def compute_ap(recalls, precisions):
    """Tính Average Precision từ recall và precision"""
    # Thêm sentinel values
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    
    # Tính precision envelope
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])
    
    # Tính area under curve
    i = np.where(mrec[1:] != mrec[:-1])[0]
    ap = np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1])
    
    return ap


# =========================
# Compute IoU
# =========================
def compute_iou(box1, box2):
    """Tính IoU giữa 2 boxes [x1,y1,x2,y2]"""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0


# =========================
# Compute mAP
# =========================
@torch.no_grad()
def compute_map(model, loader, device, num_classes, iou_threshold=0.5, score_threshold=0.05):
    """Tính mAP và precision-recall cho tất cả classes"""
    model.eval()
    
    # Lưu trữ predictions và ground truths
    all_detections = defaultdict(list)  # {class_id: [(score, matched)]}
    all_ground_truths = defaultdict(int)  # {class_id: count}
    
    for images, targets in tqdm(loader, desc="Computing mAP"):
        images = [img.to(device) for img in images]
        
        # Inference
        results = model.inference(images, score_thresh=score_threshold, nms_thresh=0.5)
        
        # Process mỗi image trong batch
        for img_idx, (preds, target) in enumerate(zip(results, targets)):
            gt_boxes = target["boxes"].cpu().numpy()
            gt_labels = target["labels"].cpu().numpy()
            
            # Count ground truths
            for label in gt_labels:
                all_ground_truths[int(label)] += 1
            
            # Track which GT boxes đã được match
            matched_gts = set()
            
            # Process predictions
            for pred in preds:
                pred_box = pred["box"].cpu().numpy()
                pred_score = pred["score"].cpu().item()
                pred_label = pred["label"]
                
                # Tìm best matching GT box
                best_iou = 0
                best_gt_idx = -1
                
                for gt_idx, (gt_box, gt_label) in enumerate(zip(gt_boxes, gt_labels)):
                    if gt_label != pred_label:
                        continue
                    
                    iou = compute_iou(pred_box, gt_box)
                    if iou > best_iou:
                        best_iou = iou
                        best_gt_idx = gt_idx
                
                # Check if matched
                matched = False
                if best_iou >= iou_threshold and best_gt_idx not in matched_gts:
                    matched = True
                    matched_gts.add(best_gt_idx)
                
                all_detections[pred_label].append((pred_score, matched))
    
    # Tính AP cho mỗi class
    aps = {}
    pr_curves = {}  # Lưu precision-recall curves
    
    for class_id in range(num_classes):
        if class_id not in all_detections or all_ground_truths[class_id] == 0:
            aps[class_id] = 0.0
            pr_curves[class_id] = (np.array([0]), np.array([0]))
            continue
        
        # Sort predictions by score (descending)
        detections = sorted(all_detections[class_id], key=lambda x: x[0], reverse=True)
        
        tp = np.zeros(len(detections))
        fp = np.zeros(len(detections))
        
        for i, (score, matched) in enumerate(detections):
            if matched:
                tp[i] = 1
            else:
                fp[i] = 1
        
        # Tính cumulative TP và FP
        tp_cumsum = np.cumsum(tp)
        fp_cumsum = np.cumsum(fp)
        
        # Tính recall và precision
        recalls = tp_cumsum / all_ground_truths[class_id]
        precisions = tp_cumsum / (tp_cumsum + fp_cumsum)
        
        # Tính AP
        ap = compute_ap(recalls, precisions)
        aps[class_id] = ap
        pr_curves[class_id] = (recalls, precisions)
    
    # Tính mAP
    mean_ap = np.mean([ap for ap in aps.values() if ap > 0])
    
    return mean_ap, aps, pr_curves


# =========================
# Plot Detection Samples
# =========================
@torch.no_grad()
def plot_detection_samples(model, dataset, device, num_samples=6, save_dir=FIGURE_DIR, class_names=None):
    """Vẽ sample detections với bounding boxes"""
    model.eval()
    
    if class_names is None:
        class_names = [f"Class {i}" for i in range(NUM_CLASSES)]
    
    # Random sample indices
    indices = np.random.choice(len(dataset), min(num_samples, len(dataset)), replace=False)
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    for idx, sample_idx in enumerate(indices):
        if idx >= num_samples:
            break
            
        image, target = dataset[sample_idx]
        
        # Inference
        images = [image.to(device)]
        results = model.inference(images, score_thresh=0.3, nms_thresh=0.5, max_detections=50)
        preds = results[0]
        
        # Convert image to numpy for plotting
        img_np = image.permute(1, 2, 0).cpu().numpy()
        # Denormalize if needed
        img_np = np.clip(img_np, 0, 1)
        
        ax = axes[idx]
        ax.imshow(img_np)
        
        # Plot predictions (màu xanh)
        for pred in preds:
            box = pred["box"].cpu().numpy()
            score = pred["score"].cpu().item()
            label = pred["label"]
            
            x1, y1, x2, y2 = box
            rect = patches.Rectangle((x1, y1), x2-x1, y2-y1,
                                     linewidth=2, edgecolor='lime', facecolor='none')
            ax.add_patch(rect)
            
            label_text = f"{class_names[label]}: {score:.2f}"
            ax.text(x1, y1-5, label_text, color='lime', fontsize=8,
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='black', alpha=0.7))
        
        # Plot ground truths (màu đỏ)
        gt_boxes = target["boxes"].cpu().numpy()
        gt_labels = target["labels"].cpu().numpy()
        
        for box, label in zip(gt_boxes, gt_labels):
            x1, y1, x2, y2 = box
            rect = patches.Rectangle((x1, y1), x2-x1, y2-y1,
                                     linewidth=2, edgecolor='red', facecolor='none', linestyle='--')
            ax.add_patch(rect)
        
        ax.set_title(f"Sample {sample_idx}\nGreen: Predictions | Red: GT", fontsize=10)
        ax.axis('off')
    
    # Hide unused subplots
    for idx in range(len(indices), len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'detection_samples.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Đã lưu figure: {os.path.join(save_dir, 'detection_samples.png')}")


# =========================
# Plot Training History
# =========================
def plot_training_history(history, save_dir=FIGURE_DIR):
    """
    Vẽ các figure để visualize quá trình training
    
    Args:
        history: Dictionary chứa các metrics
        save_dir: Thư mục để lưu figures
    """
    os.makedirs(save_dir, exist_ok=True)
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Figure 1: Training và Validation Loss
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history['train_loss'], 'b-o', label='Training Loss', linewidth=2, markersize=6)
    plt.plot(epochs, history['val_loss'], 'r-s', label='Validation Loss', linewidth=2, markersize=6)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('Training and Validation Loss', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    
    # Figure 2: Classification và Regression Loss
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history['cls_loss'], 'g-^', label='Classification Loss', linewidth=2, markersize=6)
    plt.plot(epochs, history['reg_loss'], 'm-d', label='Regression Loss', linewidth=2, markersize=6)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('Classification and Regression Loss', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_losses.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Đã lưu figure: {os.path.join(save_dir, 'training_losses.png')}")
    
    # Figure 3: Learning Rate
    if 'learning_rate' in history:
        plt.figure(figsize=(10, 5))
        plt.plot(epochs, history['learning_rate'], 'c-o', linewidth=2, markersize=6)
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Learning Rate', fontsize=12)
        plt.title('Learning Rate Schedule', fontsize=14, fontweight='bold')
        plt.yscale('log')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'learning_rate.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Đã lưu figure: {os.path.join(save_dir, 'learning_rate.png')}")
    
    # Figure 4: Loss Components Stacked
    plt.figure(figsize=(10, 6))
    plt.stackplot(epochs, history['cls_loss'], history['reg_loss'], 
                  labels=['Classification Loss', 'Regression Loss'],
                  alpha=0.6, colors=['#2ecc71', '#e74c3c'])
    plt.plot(epochs, history['train_loss'], 'b-', label='Total Training Loss', linewidth=2.5)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('Loss Components Over Time', fontsize=14, fontweight='bold')
    plt.legend(loc='upper right', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'loss_components.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Đã lưu figure: {os.path.join(save_dir, 'loss_components.png')}")
    
    # Figure 5: Training Summary
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Subplot 1: Train vs Val Loss
    axes[0, 0].plot(epochs, history['train_loss'], 'b-o', label='Training Loss', linewidth=2, markersize=5)
    axes[0, 0].plot(epochs, history['val_loss'], 'r-s', label='Validation Loss', linewidth=2, markersize=5)
    axes[0, 0].set_xlabel('Epoch', fontsize=11)
    axes[0, 0].set_ylabel('Loss', fontsize=11)
    axes[0, 0].set_title('Training vs Validation Loss', fontsize=12, fontweight='bold')
    axes[0, 0].legend(fontsize=9)
    axes[0, 0].grid(True, alpha=0.3)
    
    # Subplot 2: Classification Loss
    axes[0, 1].plot(epochs, history['cls_loss'], 'g-^', linewidth=2, markersize=5)
    axes[0, 1].set_xlabel('Epoch', fontsize=11)
    axes[0, 1].set_ylabel('Classification Loss', fontsize=11)
    axes[0, 1].set_title('Classification Loss', fontsize=12, fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Subplot 3: Regression Loss
    axes[1, 0].plot(epochs, history['reg_loss'], 'm-d', linewidth=2, markersize=5)
    axes[1, 0].set_xlabel('Epoch', fontsize=11)
    axes[1, 0].set_ylabel('Regression Loss', fontsize=11)
    axes[1, 0].set_title('Regression Loss', fontsize=12, fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Subplot 4: Learning Rate
    if 'learning_rate' in history:
        axes[1, 1].plot(epochs, history['learning_rate'], 'c-o', linewidth=2, markersize=5)
        axes[1, 1].set_xlabel('Epoch', fontsize=11)
        axes[1, 1].set_ylabel('Learning Rate', fontsize=11)
        axes[1, 1].set_title('Learning Rate Schedule', fontsize=12, fontweight='bold')
        axes[1, 1].set_yscale('log')
        axes[1, 1].grid(True, alpha=0.3)
    else:
        # Best epoch marker
        best_epoch = history['val_loss'].index(min(history['val_loss'])) + 1
        axes[1, 1].axvline(x=best_epoch, color='r', linestyle='--', linewidth=2, label=f'Best Epoch: {best_epoch}')
        axes[1, 1].plot(epochs, history['val_loss'], 'r-s', linewidth=2, markersize=5)
        axes[1, 1].set_xlabel('Epoch', fontsize=11)
        axes[1, 1].set_ylabel('Validation Loss', fontsize=11)
        axes[1, 1].set_title(f'Best Model at Epoch {best_epoch}', fontsize=12, fontweight='bold')
        axes[1, 1].legend(fontsize=9)
        axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_summary.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Đã lưu figure: {os.path.join(save_dir, 'training_summary.png')}")
    
    # Figure 6: mAP over Epochs
    if 'mAP' in history and len(history['mAP']) > 0:
        plt.figure(figsize=(10, 6))
        map_epochs = range(1, len(history['mAP']) + 1)
        plt.plot(map_epochs, history['mAP'], 'o-', color='#3498db', linewidth=2.5, markersize=8)
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('mAP@0.5', fontsize=12)
        plt.title('Mean Average Precision (mAP@0.5) over Epochs', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        
        # Mark best mAP
        best_map = max(history['mAP'])
        best_map_epoch = history['mAP'].index(best_map) + 1
        plt.axhline(y=best_map, color='r', linestyle='--', alpha=0.5, label=f'Best mAP: {best_map:.4f}')
        plt.scatter([best_map_epoch], [best_map], color='red', s=200, zorder=5, marker='*')
        plt.legend(fontsize=10)
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'mAP_curve.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Đã lưu figure: {os.path.join(save_dir, 'mAP_curve.png')}")
    
    # Figure 7: Precision-Recall Curves
    if 'pr_curves' in history and history['pr_curves'] is not None:
        pr_curves = history['pr_curves']
        
        plt.figure(figsize=(12, 8))
        cmap = plt.get_cmap('tab20')
        colors = cmap(np.linspace(0, 1, NUM_CLASSES))
        
        for class_id in range(NUM_CLASSES):
            if class_id in pr_curves:
                recalls, precisions = pr_curves[class_id]
                if len(recalls) > 1:
                    plt.plot(recalls, precisions, linewidth=2, 
                            label=f'Class {class_id}', color=colors[class_id])
        
        plt.xlabel('Recall', fontsize=12)
        plt.ylabel('Precision', fontsize=12)
        plt.title('Precision-Recall Curves for All Classes', fontsize=14, fontweight='bold')
        plt.legend(loc='best', fontsize=8, ncol=2)
        plt.grid(True, alpha=0.3)
        plt.xlim([0, 1])
        plt.ylim([0, 1])
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'precision_recall_curves.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Đã lưu figure: {os.path.join(save_dir, 'precision_recall_curves.png')}")
    
    print(f"\n{'='*50}")
    print(f"Tổng kết Training:")
    print(f"  • Số epochs: {len(epochs)}")
    print(f"  • Best validation loss: {min(history['val_loss']):.4f} (Epoch {history['val_loss'].index(min(history['val_loss'])) + 1})")
    if 'mAP' in history and len(history['mAP']) > 0:
        print(f"  • Best mAP@0.5: {max(history['mAP']):.4f} (Epoch {history['mAP'].index(max(history['mAP'])) + 1})")
    print(f"  • Final training loss: {history['train_loss'][-1]:.4f}")
    print(f"  • Final validation loss: {history['val_loss'][-1]:.4f}")
    print(f"{'='*50}\n")


# =========================
# Main
# =========================
def main():

    device = DEVICE
    print("Using device:", device)

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    model = RetinaNet(num_classes=NUM_CLASSES).to(device)

    # -------- Dataset --------
    train_dataset = DetectionDataset(
        images_dir=TRAIN_IMAGE_DIR,
        labels_dir=TRAIN_LABEL_DIR,
        transforms=build_transform(train=True, size=IMAGE_SIZE)
    )

    val_dataset = DetectionDataset(
        images_dir=VAL_IMAGE_DIR,
        labels_dir=VAL_LABEL_DIR,
        transforms=build_transform(train=False, size=IMAGE_SIZE)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn
    )

    # -------- Optimizer --------
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=10,
        gamma=0.1
    )

    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    early_stopping = EarlyStopping(
        patience=PATIENCE,
        min_delta=MIN_DELTA,
        save_path=SAVE_PATH
    )

    num_epochs = NUM_EPOCHS

    # -------- History để lưu metrics --------
    history = {
        'train_loss': [],
        'val_loss': [],
        'cls_loss': [],
        'reg_loss': [],
        'learning_rate': [],
        'mAP': [],
        'pr_curves': None
    }

    # -------- Training Loop --------
    print("\n" + "="*50)
    print("Bắt đầu Training...")
    print("="*50 + "\n")
    
    for epoch in range(num_epochs):

        train_loss, cls_loss, reg_loss = train_one_epoch(
            model, train_loader, optimizer, scaler, device
        )

        val_loss = validate_one_epoch(model, val_loader, device)
        
        # Tính mAP mỗi 5 epochs hoặc epoch cuối
        mAP = None
        if (epoch + 1) % 5 == 0 or (epoch + 1) == num_epochs:
            print("  → Đang tính mAP...")
            mAP, aps, pr_curves = compute_map(model, val_loader, device, NUM_CLASSES)
            history['mAP'].append(mAP)
            history['pr_curves'] = pr_curves  # Lưu PR curves của epoch cuối
            print(f"  → mAP@0.5: {mAP:.4f}")

        # Lưu metrics vào history
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['cls_loss'].append(cls_loss)
        history['reg_loss'].append(reg_loss)
        history['learning_rate'].append(optimizer.param_groups[0]['lr'])

        scheduler.step()

        print(
            f"\nEpoch [{epoch+1}/{num_epochs}] "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"LR: {optimizer.param_groups[0]['lr']:.6f}"
            + (f" | mAP: {mAP:.4f}" if mAP is not None else "") +
            "\n"
        )

        early_stopping(val_loss, model)

        if early_stopping.early_stop:
            print("\nEarly stopping triggered!")
            break
    
    # -------- Vẽ figures sau khi training xong --------
    print("\n" + "="*50)
    print("Đang tạo visualization figures...")
    print("="*50 + "\n")
    
    # Load best model để evaluate
    if os.path.exists(SAVE_PATH):
        print(f"Loading best model từ {SAVE_PATH}...")
        model.load_state_dict(torch.load(SAVE_PATH, map_location=device))
    
    # Tính mAP và PR curves cho best model
    print("Tính mAP cuối cùng cho best model...")
    final_mAP, final_aps, final_pr_curves = compute_map(model, val_loader, device, NUM_CLASSES)
    history['pr_curves'] = final_pr_curves
    
    print(f"\n{'='*50}")
    print(f"Final mAP@0.5: {final_mAP:.4f}")
    print("AP per class:")
    for class_id, ap in final_aps.items():
        print(f"  Class {class_id}: {ap:.4f}")
    print(f"{'='*50}\n")
    
    # Plot training curves
    plot_training_history(history, save_dir=FIGURE_DIR)
    
    # Plot detection samples
    print("Đang vẽ detection samples...")
    plot_detection_samples(model, val_dataset, device, num_samples=6, save_dir=FIGURE_DIR)


if __name__ == "__main__":
    main()