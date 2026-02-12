import torch
import torch.nn as nn


class RegressionHead(nn.Module):
    def __init__(self, in_channels, num_anchors):
        super().__init__()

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
        self.bbox_pred = nn.Conv2d(
            in_channels,
            num_anchors * 4,
            kernel_size=3,
            padding=1
        )

        self._init_weights()

    def _init_weights(self):
        for modules in [self.conv, self.bbox_pred]:
            for layer in modules.modules():
                if isinstance(layer, nn.Conv2d):
                    nn.init.normal_(layer.weight, std=0.01)
                    nn.init.constant_(layer.bias, 0)

    def forward(self, features):
        outputs = []

        for feature in features.values():  # P3 → P7
            x = self.conv(feature)
            bbox = self.bbox_pred(x)
            outputs.append(bbox)

        return outputs


if __name__ == "__main__":
    from models.resnet50 import ResNetBackbone
    from models.fpn import FPN

    backbone = ResNetBackbone(pretrained=False)
    fpn = FPN([512, 1024, 2048], 256)

    reg_head = RegressionHead(
        in_channels=256,
        num_anchors=9
    )

    x = torch.randn(2, 3, 512, 512)
    features = backbone(x)
    pyramid = fpn(features)

    outputs = reg_head(pyramid)

    for out in outputs:
        print(out.shape)
