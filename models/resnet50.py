import torch
import torch.nn as nn
import torchvision


class ResNetBackbone(nn.Module):
    def __init__(self, pretrained=True, freeze_layers=True):
        super().__init__()

        resnet = torchvision.models.resnet50(
            weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1
            if pretrained else None
        )

        # Stem
        self.stem = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool
        )

        # Feature stages
        self.layer1 = resnet.layer1  # C2
        self.layer2 = resnet.layer2  # C3
        self.layer3 = resnet.layer3  # C4
        self.layer4 = resnet.layer4  # C5

        if freeze_layers:
            self._freeze_early_layers()

    def _freeze_early_layers(self):
        for param in self.stem.parameters():
            param.requires_grad = False
        for param in self.layer1.parameters():
            param.requires_grad = False

    def forward(self, x):
        x = self.stem(x)

        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)

        return {
            "C3": c3,
            "C4": c4,
            "C5": c5
        }

if __name__ == "__main__":
    model = ResNetBackbone(pretrained=True)
    x = torch.randn(2, 3, 512, 512)
    outputs = model(x)

    for k, v in outputs.items():
        print(k, v.shape)
