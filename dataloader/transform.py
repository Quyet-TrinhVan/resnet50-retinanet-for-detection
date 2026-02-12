import random
import torch
import torchvision.transforms.functional as F
from config.config import IMAGE_SIZE


# =========================
# Compose
# =========================
class Compose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, image, boxes, labels):
        for t in self.transforms:
            image, boxes, labels = t(image, boxes, labels)
        return image, boxes, labels


# =========================
# Resize
# =========================
class Resize:
    def __init__(self, size=IMAGE_SIZE):
        self.size = size

    def __call__(self, image, boxes, labels):
        w, h = image.size
        image = F.resize(image, (self.size, self.size))

        scale_x = self.size / w
        scale_y = self.size / h

        if boxes.numel() > 0:
            boxes[:, [0, 2]] *= scale_x
            boxes[:, [1, 3]] *= scale_y

        return image, boxes, labels


# =========================
# Horizontal Flip
# =========================
class RandomHorizontalFlip:
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, image, boxes, labels):
        if random.random() < self.p:
            image = F.hflip(image)
            w, _ = image.size

            if boxes.numel() > 0:
                x1 = boxes[:, 0].clone()
                x2 = boxes[:, 2].clone()

                boxes[:, 0] = w - x2
                boxes[:, 2] = w - x1

        return image, boxes, labels


# =========================
# Color Jitter nhẹ
# =========================
class ColorJitter:
    def __call__(self, image, boxes, labels):
        image = F.adjust_brightness(image, 1 + (random.random() - 0.5) * 0.1)
        image = F.adjust_contrast(image, 1 + (random.random() - 0.5) * 0.1)
        image = F.adjust_saturation(image, 1 + (random.random() - 0.5) * 0.1)
        return image, boxes, labels


# =========================
# ToTensor + Normalize
# =========================
class ToTensorNormalize:
    def __init__(self):
        self.mean = [0.485, 0.456, 0.406]
        self.std = [0.229, 0.224, 0.225]

    def __call__(self, image, boxes, labels):
        image = F.to_tensor(image)
        image = F.normalize(image, self.mean, self.std)
        return image, boxes, labels


# =========================
# Build transform
# =========================
def build_transform(train=True, size=IMAGE_SIZE):
    if train:
        return Compose([
            Resize(size),
            RandomHorizontalFlip(0.5),
            ColorJitter(),
            ToTensorNormalize(),
        ])
    else:
        return Compose([
            Resize(size),
            ToTensorNormalize(),
        ])
