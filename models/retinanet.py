import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import nms


from models.resnet50 import ResNetBackbone
from models.fpn import FPN
from models.classification_head import ClassificationHead
from models.regression_head import RegressionHead

from utils.anchor_generator import AnchorGenerator
from utils.box_coder import BoxCoder
from utils.matcher import Matcher, box_iou

from loss.focal_loss import FocalLoss
from loss.smooth_l1_loss import SmoothL1Loss


class RetinaNet(nn.Module):
    def __init__(
        self,
        num_classes: int,
        num_anchors: int = 9,
        fpn_out_channels: int = 256,
        pretrained_backbone: bool = True,
        freeze_backbone_early: bool = True,
        anchor_ratios=(0.75, 1.0, 1.5),
        anchor_scales=(1.0, 2 ** (1 / 3), 2 ** (2 / 3)),
        matcher_high: float = 0.5,
        matcher_low: float = 0.4,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
        smoothl1_beta: float = 1.0 / 9,
    ):
        super().__init__()

        # Backbone + FPN
        self.backbone = ResNetBackbone(pretrained=pretrained_backbone, freeze_layers=freeze_backbone_early)
        self.fpn = FPN(in_channels_list=[512, 1024, 2048], out_channels=fpn_out_channels)

        # Heads
        self.cls_head = ClassificationHead(
            in_channels=fpn_out_channels,
            num_anchors=num_anchors,
            num_classes=num_classes
        )
        self.reg_head = RegressionHead(
            in_channels=fpn_out_channels,
            num_anchors=num_anchors
        )

        # Anchors + coder + matcher
        self.anchor_gen = AnchorGenerator(ratios=anchor_ratios, scales=anchor_scales)
        assert self.anchor_gen.num_anchors == num_anchors, (
            f"num_anchors mismatch: head={num_anchors} vs anchor_gen={self.anchor_gen.num_anchors}"
        )

        self.box_coder = BoxCoder(weights=(1.0, 1.0, 1.0, 1.0))
        self.matcher = Matcher(high_threshold=matcher_high, low_threshold=matcher_low)

        # Losses
        self.focal_loss = FocalLoss(alpha=focal_alpha, gamma=focal_gamma, reduction="sum")
        self.reg_loss = SmoothL1Loss(beta=smoothl1_beta, reduction="sum")

        self.num_classes = num_classes
        self.num_anchors = num_anchors

    @staticmethod
    def _permute_and_flatten(logits: torch.Tensor, A: int, C: int):
        """
        logits: [B, A*C, H, W] -> [B, H*W*A, C]
        """
        B, _, H, W = logits.shape
        logits = logits.view(B, A, C, H, W)
        logits = logits.permute(0, 3, 4, 1, 2).contiguous()  # [B,H,W,A,C]
        logits = logits.view(B, H * W * A, C)
        return logits

    @staticmethod
    def _permute_and_flatten_reg(deltas: torch.Tensor, A: int):
        """
        deltas: [B, A*4, H, W] -> [B, H*W*A, 4]
        """
        B, _, H, W = deltas.shape
        deltas = deltas.view(B, A, 4, H, W)
        deltas = deltas.permute(0, 3, 4, 1, 2).contiguous()  # [B,H,W,A,4]
        deltas = deltas.view(B, H * W * A, 4)
        return deltas

    def forward(self, images, targets=None):
        """
        images: list[Tensor] each [3,H,W]
        targets: list[dict] each {"boxes": Tensor[N,4], "labels": Tensor[N]}
        If targets is not None -> return losses dict
        Else -> return raw outputs for inference (logits, deltas, anchors)
        """
        # stack to tensor
        x = torch.stack(images, dim=0)  # [B,3,H,W]

        feats = self.backbone(x)
        pyramid = self.fpn(feats)  # dict P3..P7

        cls_outputs = self.cls_head(pyramid)  # list of [B, A*K, H, W]
        reg_outputs = self.reg_head(pyramid)  # list of [B, A*4, H, W]

        # Flatten all pyramid levels
        cls_flat = []
        reg_flat = []
        for cls_l, reg_l in zip(cls_outputs, reg_outputs):
            cls_flat.append(self._permute_and_flatten(cls_l, self.num_anchors, self.num_classes))
            reg_flat.append(self._permute_and_flatten_reg(reg_l, self.num_anchors))

        cls_logits = torch.cat(cls_flat, dim=1)  # [B, total_anchors, K]
        reg_deltas = torch.cat(reg_flat, dim=1)  # [B, total_anchors, 4]

        # Generate anchors (same for whole batch if image sizes identical)
        _, anchors_all = self.anchor_gen.generate(pyramid)  # [total_anchors,4]

        if targets is None:
            return {
                "cls_logits": cls_logits,
                "reg_deltas": reg_deltas,
                "anchors": anchors_all
            }

        # ============ LOSS ============
        total_cls_loss = 0.0
        total_reg_loss = 0.0
        total_pos = 0

        B = cls_logits.shape[0]

        for b in range(B):
            gt_boxes = targets[b]["boxes"]
            gt_labels = targets[b]["labels"]

            matched_gt_idx, anchor_labels = self.matcher.match(anchors_all, gt_boxes)
            # anchor_labels: 1 pos, 0 neg, -1 ignore

            valid_mask = anchor_labels != -1
            pos_mask = anchor_labels == 1

            num_pos = int(pos_mask.sum().item())
            total_pos += num_pos

            # ---- classification targets (one-hot) ----
            # targets shape: [total_anchors, K]
            cls_t = torch.zeros((anchors_all.shape[0], self.num_classes),
                                device=cls_logits.device, dtype=cls_logits.dtype)

            if gt_boxes.numel() > 0 and num_pos > 0:
                pos_gt = matched_gt_idx[pos_mask]  # indices into gt
                pos_cls = gt_labels[pos_gt].long()  # [num_pos]
                # one-hot
                cls_t[pos_mask, pos_cls] = 1.0

            # compute focal loss only on valid anchors (pos + neg)
            cls_loss = self.focal_loss(
                cls_logits[b][valid_mask],
                cls_t[valid_mask]
            )
            total_cls_loss += cls_loss

            # ---- regression targets only for positive ----
            if num_pos > 0:
                matched_boxes = gt_boxes[matched_gt_idx[pos_mask]]
                reg_t = self.box_coder.encode(anchors_all[pos_mask], matched_boxes)  # [num_pos,4]

                reg_loss = self.reg_loss(
                    reg_deltas[b][pos_mask],
                    reg_t
                )
                total_reg_loss += reg_loss

        # Normalize by #positive anchors (RetinaNet style)
        normalizer = max(total_pos, 1)

        losses = {
            "loss_cls": total_cls_loss / normalizer,
            "loss_reg": total_reg_loss / normalizer,
            "loss_total": (total_cls_loss + total_reg_loss) / normalizer
        }
        return losses

@torch.no_grad()
def inference(self,
              images,
              score_thresh=0.05,
              nms_thresh=0.5,
              max_detections=100):

    self.eval()

    outputs = self.forward(images, targets=None)

    cls_logits = outputs["cls_logits"]  # [B, N, K]
    reg_deltas = outputs["reg_deltas"]  # [B, N, 4]
    anchors = outputs["anchors"]        # [N, 4]

    results = []

    B = cls_logits.shape[0]

    for b in range(B):

        scores = torch.sigmoid(cls_logits[b])  # [N, K]
        deltas = reg_deltas[b]

        # decode boxes
        boxes = self.box_coder.decode(anchors, deltas)  # [N,4]

        image_results = []

        for cls_id in range(self.num_classes):

            cls_scores = scores[:, cls_id]

            keep = cls_scores > score_thresh
            if keep.sum() == 0:
                continue

            cls_scores = cls_scores[keep]
            cls_boxes = boxes[keep]

            keep_idx = nms(cls_boxes, cls_scores, nms_thresh)

            cls_boxes = cls_boxes[keep_idx]
            cls_scores = cls_scores[keep_idx]

            for i in range(len(cls_boxes)):
                image_results.append({
                    "box": cls_boxes[i],
                    "score": cls_scores[i],
                    "label": cls_id
                })

        # sort by score
        image_results = sorted(image_results,
                               key=lambda x: x["score"],
                               reverse=True)

        image_results = image_results[:max_detections]

        results.append(image_results)

    return results
