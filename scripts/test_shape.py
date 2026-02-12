import torch
from models.resnet50 import ResNetBackbone
from models.fpn import FPN
from utils.anchor_generator import AnchorGenerator

backbone = ResNetBackbone(pretrained=False)
fpn = FPN([512, 1024, 2048], 256)
anchor_gen = AnchorGenerator()  # default 9 anchors/location

x = torch.randn(2, 3, 512, 512)
features = backbone(x)
pyramid = fpn(features)

anchors_per_level, anchors_all = anchor_gen.generate(pyramid)

print("num_anchors per location:", anchor_gen.num_anchors)
for k, v in anchors_per_level.items():
    print(k, v.shape)
print("ALL:", anchors_all.shape)
