import os
import torch
from PIL import Image
from torch.utils.data import Dataset


class DetectionDataset(Dataset):
    def __init__(self, images_dir, labels_dir, transforms=None):
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.transforms = transforms

        self.image_files = sorted([
            f for f in os.listdir(images_dir)
            if f.endswith((".jpg", ".png", ".jpeg"))
        ])

    def __len__(self):
        return len(self.image_files)

    def load_image(self, index):
        path = os.path.join(self.images_dir, self.image_files[index])
        return Image.open(path).convert("RGB")

    def load_labels(self, index, w, h):
        label_path = os.path.join(
            self.labels_dir,
            self.image_files[index].rsplit(".", 1)[0] + ".txt"
        )

        boxes = []
        labels = []

        if os.path.exists(label_path):
            with open(label_path, "r") as f:
                lines = f.readlines()

            for line in lines:
                cls, xc, yc, bw, bh = map(float, line.strip().split())

                x1 = (xc - bw / 2) * w
                y1 = (yc - bh / 2) * h
                x2 = (xc + bw / 2) * w
                y2 = (yc + bh / 2) * h

                boxes.append([x1, y1, x2, y2])
                labels.append(int(cls))

        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)

        return boxes, labels

    def __getitem__(self, index):
        image = self.load_image(index)
        w, h = image.size

        boxes, labels = self.load_labels(index, w, h)

        if self.transforms:
            image, boxes, labels = self.transforms(image, boxes, labels)

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([index])
        }

        return image, target


def collate_fn(batch):
    images = []
    targets = []

    for img, tgt in batch:
        images.append(img)
        targets.append(tgt)

    return images, targets
