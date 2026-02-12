import math
import torch


class AnchorGenerator:
    """
    RetinaNet-style anchor generator for FPN levels P3-P7.

    - base_sizes: per level base size (pixels), e.g. [32, 64, 128, 256, 512]
    - strides:    per level stride (pixels), e.g. [8, 16, 32, 64, 128]
    - ratios:     aspect ratios (h/w), common: [0.5, 1.0, 2.0]
    - scales:     scale factors per level, common: [1.0, 2**(1/3), 2**(2/3)]
    """
    def __init__(
        self,
        base_sizes=(32, 64, 128, 256, 512),
        strides=(8, 16, 32, 64, 128),
        ratios=(0.5, 1.0, 2.0),             # ratios = (0.75, 1.0, 1.5)
        scales=(1.0, 2 ** (1 / 3), 2 ** (2 / 3)),
    ):
        assert len(base_sizes) == len(strides) == 5, "Expect 5 FPN levels (P3-P7)."
        self.base_sizes = base_sizes
        self.strides = strides
        self.ratios = ratios
        self.scales = scales

        self.num_anchors = len(ratios) * len(scales)

    @torch.no_grad()
    def _base_anchors(self, base_size: float, device, dtype):
        """
        Create anchors centered at (0,0) for one level.
        Return shape: [A, 4] in xyxy.
        """
        anchors = []
        for r in self.ratios:
            # ratio r is (h/w)
            for s in self.scales:
                size = base_size * s
                w = size / math.sqrt(r)
                h = size * math.sqrt(r)
                x1 = -w / 2
                y1 = -h / 2
                x2 =  w / 2
                y2 =  h / 2
                anchors.append([x1, y1, x2, y2])

        return torch.tensor(anchors, device=device, dtype=dtype)  # [A,4]

    @torch.no_grad()
    def _grid_anchors(self, feat_h: int, feat_w: int, stride: int, base_anchors: torch.Tensor):
        """
        Shift base anchors over all locations of a feature map.
        Return shape: [feat_h*feat_w*A, 4]
        """
        device = base_anchors.device
        dtype = base_anchors.dtype

        # centers at ( (x+0.5)*stride, (y+0.5)*stride )
        shifts_x = (torch.arange(feat_w, device=device, dtype=dtype) + 0.5) * stride
        shifts_y = (torch.arange(feat_h, device=device, dtype=dtype) + 0.5) * stride

        shift_y, shift_x = torch.meshgrid(shifts_y, shifts_x, indexing="ij")
        shifts = torch.stack((shift_x, shift_y, shift_x, shift_y), dim=-1)  # [H,W,4]
        shifts = shifts.reshape(-1, 4)  # [H*W,4]

        A = base_anchors.shape[0]
        K = shifts.shape[0]

        anchors = base_anchors.reshape(1, A, 4) + shifts.reshape(K, 1, 4)  # [K,A,4]
        anchors = anchors.reshape(K * A, 4)  # [K*A,4]
        return anchors

    @torch.no_grad()
    def generate(self, pyramid_feats: dict):
        """
        pyramid_feats: dict from FPN: {"P3":..., "P4":..., "P5":..., "P6":..., "P7":...}
        Return:
            anchors_per_level: dict level -> Tensor[N_i,4]
            anchors_all:        Tensor[sum(N_i),4]
        """
        # pick device/dtype from any feature map
        any_feat = next(iter(pyramid_feats.values()))
        device = any_feat.device
        dtype = any_feat.dtype

        levels = ["P3", "P4", "P5", "P6", "P7"]
        anchors_per_level = {}
        all_anchors = []

        for i, lvl in enumerate(levels):
            feat = pyramid_feats[lvl]
            _, _, H, W = feat.shape

            base = self._base_anchors(self.base_sizes[i], device=device, dtype=dtype)  # [A,4]
            anchors = self._grid_anchors(H, W, self.strides[i], base)  # [H*W*A,4]

            anchors_per_level[lvl] = anchors
            all_anchors.append(anchors)

        anchors_all = torch.cat(all_anchors, dim=0)
        return anchors_per_level, anchors_all
