import torch


class BoxCoder:
    """
    Encode and decode boxes for RetinaNet-style regression.
    """

    def __init__(self, weights=(1.0, 1.0, 1.0, 1.0)):
        self.weights = weights

    # ============================
    # Helper: xyxy → cxcywh
    # ============================
    def _to_xywh(self, boxes):
        x1, y1, x2, y2 = boxes.unbind(dim=1)
        w = x2 - x1
        h = y2 - y1
        cx = x1 + 0.5 * w
        cy = y1 + 0.5 * h
        return cx, cy, w, h

    # ============================
    # Encode (GT vs Anchor)
    # ============================
    def encode(self, anchors, gt_boxes):
        """
        anchors: [N,4] xyxy
        gt_boxes: [N,4] xyxy (matched)
        return: deltas [N,4]
        """

        ax, ay, aw, ah = self._to_xywh(anchors)
        gx, gy, gw, gh = self._to_xywh(gt_boxes)

        wx, wy, ww, wh = self.weights

        tx = wx * (gx - ax) / aw
        ty = wy * (gy - ay) / ah
        tw = ww * torch.log(gw / aw)
        th = wh * torch.log(gh / ah)

        deltas = torch.stack((tx, ty, tw, th), dim=1)
        return deltas

    # ============================
    # Decode (Prediction vs Anchor)
    # ============================
    def decode(self, anchors, deltas):
        """
        anchors: [N,4] xyxy
        deltas:  [N,4]
        return: predicted boxes [N,4] xyxy
        """

        ax, ay, aw, ah = self._to_xywh(anchors)
        wx, wy, ww, wh = self.weights

        dx = deltas[:, 0] / wx
        dy = deltas[:, 1] / wy
        dw = deltas[:, 2] / ww
        dh = deltas[:, 3] / wh

        px = dx * aw + ax
        py = dy * ah + ay
        pw = torch.exp(dw) * aw
        ph = torch.exp(dh) * ah

        x1 = px - 0.5 * pw
        y1 = py - 0.5 * ph
        x2 = px + 0.5 * pw
        y2 = py + 0.5 * ph

        boxes = torch.stack((x1, y1, x2, y2), dim=1)
        return boxes


if __name__ == "__main__":
    coder = BoxCoder()

    anchors = torch.tensor([
        [10, 10, 50, 50]
    ], dtype=torch.float32)

    gt_boxes = torch.tensor([
        [12, 14, 55, 60]
    ], dtype=torch.float32)

    deltas = coder.encode(anchors, gt_boxes)
    decoded = coder.decode(anchors, deltas)

    print("GT:", gt_boxes)
    print("Decoded:", decoded)
