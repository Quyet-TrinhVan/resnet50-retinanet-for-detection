import torch
import torch.nn as nn
import torch.nn.functional as F


class FPN(nn.Module):
    def __init__(self, in_channels_list, out_channels=256):
        super().__init__()

        # 1x1 lateral conv
        self.lateral_convs = nn.ModuleList()
        for in_channels in in_channels_list:
            self.lateral_convs.append(
                nn.Conv2d(in_channels, out_channels, kernel_size=1)
            )

        # 3x3 smoothing conv
        self.output_convs = nn.ModuleList()
        for _ in in_channels_list:
            self.output_convs.append(
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
            )

        # Extra layers for P6 and P7
        self.p6 = nn.Conv2d(in_channels_list[-1], out_channels,
                            kernel_size=3, stride=2, padding=1)
        self.p7 = nn.Conv2d(out_channels, out_channels,
                            kernel_size=3, stride=2, padding=1)

    def forward(self, features):
        c3, c4, c5 = features["C3"], features["C4"], features["C5"]

        # Lateral connections
        p5 = self.lateral_convs[2](c5)
        p4 = self.lateral_convs[1](c4) + F.interpolate(
            p5, scale_factor=2, mode="nearest"
        )
        p3 = self.lateral_convs[0](c3) + F.interpolate(
            p4, scale_factor=2, mode="nearest"
        )

        # Smooth
        p5 = self.output_convs[2](p5)
        p4 = self.output_convs[1](p4)
        p3 = self.output_convs[0](p3)

        # P6 & P7
        p6 = self.p6(c5)
        p7 = self.p7(F.relu(p6))

        return {
            "P3": p3,
            "P4": p4,
            "P5": p5,
            "P6": p6,
            "P7": p7
        }


if __name__ == "__main__":
    from models.resnet50 import ResNetBackbone

    backbone = ResNetBackbone(pretrained=False)
    fpn = FPN([512, 1024, 2048], 256)

    x = torch.randn(2, 3, 512, 512)
    features = backbone(x)
    pyramid = fpn(features)

    for k, v in pyramid.items():
        print(k, v.shape)
