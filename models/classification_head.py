import torch
import torch.nn as nn
import math


class ClassificationHead(nn.Module):
    def __init__(self, in_channels, num_anchors, num_classes, prior_prob=0.01):
        super().__init__()

        self.num_classes = num_classes
        self.num_anchors = num_anchors

        layers = []

        # 4 conv layers
        for _ in range(4):
            layers.append(
                nn.Conv2d(in_channels, in_channels,
                          kernel_size=3, padding=1)
            )
            layers.append(nn.ReLU())

        self.conv = nn.Sequential(*layers)

        # Output conv
        self.cls_logits = nn.Conv2d(
            in_channels,
            num_anchors * num_classes,
            kernel_size=3,
            padding=1
        )

        self._init_weights(prior_prob)

    def _init_weights(self, prior_prob):
        # Conv layers
        for modules in [self.conv, self.cls_logits]:
            for layer in modules.modules():
                if isinstance(layer, nn.Conv2d):
                    nn.init.normal_(layer.weight, std=0.01)
                    nn.init.constant_(layer.bias, 0)

        # Bias init trick (quan trọng!)
        bias_value = -math.log((1 - prior_prob) / prior_prob)
        nn.init.constant_(self.cls_logits.bias, bias_value)

    def forward(self, features):
        outputs = []

        for feature in features.values():  # P3 → P7
            x = self.conv(feature)
            logits = self.cls_logits(x)
            outputs.append(logits)

        return outputs


if __name__ == "__main__":
    from models.resnet50 import ResNetBackbone
    from models.fpn import FPN

    backbone = ResNetBackbone(pretrained=False)
    fpn = FPN([512, 1024, 2048], 256)

    cls_head = ClassificationHead(
        in_channels=256,
        num_anchors=9,
        num_classes=12
    )

    x = torch.randn(2, 3, 512, 512)
    features = backbone(x)
    pyramid = fpn(features)

    outputs = cls_head(pyramid)

    for out in outputs:
        print(out.shape)
