import torch


def box_iou(boxes1, boxes2):
    """
    Compute IoU between two sets of boxes.
    boxes1: [N,4]
    boxes2: [M,4]
    return: [N,M]
    """

    area1 = (boxes1[:, 2] - boxes1[:, 0]) * \
            (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * \
            (boxes2[:, 3] - boxes2[:, 1])

    lt = torch.max(boxes1[:, None, :2], boxes2[:, :2])
    rb = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])

    wh = (rb - lt).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]

    union = area1[:, None] + area2 - inter
    iou = inter / union

    return iou


class Matcher:
    """
    Assign positive, negative, ignore labels to anchors.
    """

    def __init__(self,
                 high_threshold=0.5,
                 low_threshold=0.4):
        self.high_threshold = high_threshold
        self.low_threshold = low_threshold

    def match(self, anchors, gt_boxes):
        """
        anchors: [N,4]
        gt_boxes: [M,4]

        return:
            matched_gt_indices: [N]
            labels: [N]  (1=pos, 0=neg, -1=ignore)
        """

        if gt_boxes.numel() == 0:
            # no GT → all negative
            labels = torch.zeros(
                anchors.shape[0],
                dtype=torch.int64,
                device=anchors.device
            )
            matched_gt_indices = torch.full(
                (anchors.shape[0],),
                -1,
                dtype=torch.int64,
                device=anchors.device
            )
            return matched_gt_indices, labels

        ious = box_iou(anchors, gt_boxes)  # [N,M]

        max_iou, matched_gt_indices = ious.max(dim=1)

        labels = torch.full(
            (anchors.shape[0],),
            -1,
            dtype=torch.int64,
            device=anchors.device
        )

        # Negative
        labels[max_iou < self.low_threshold] = 0

        # Positive
        labels[max_iou >= self.high_threshold] = 1

        return matched_gt_indices, labels


if __name__ == "__main__":
    anchors = torch.tensor([
        [0,0,50,50],
        [10,10,60,60],
        [200,200,250,250]
    ], dtype=torch.float32)

    gt_boxes = torch.tensor([
        [12,12,55,55]
    ], dtype=torch.float32)

    matcher = Matcher()

    matched_idx, labels = matcher.match(anchors, gt_boxes)

    print("Matched indices:", matched_idx)
    print("Labels:", labels)
