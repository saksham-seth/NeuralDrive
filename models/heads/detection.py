import torch
import torch.nn as nn
import torch.nn.functional as F


class FCOSHead(nn.Module):
    """
    FCOS detection head. Runs on each of the three FPN levels (P3, P4, P5).

    For every spatial position in the feature map, it predicts:
      cls  : which class (if any) is centered near here? [num_classes scores]
      reg  : how far away are the 4 edges of that object? [l, t, r, b]
      ctr  : how close am I to the center of that object? [0 to 1]

    The tower (shared conv layers) runs first, then three separate output heads
    branch off from it. All FPN levels share the same tower weights but each has
    its own learned scale parameter for the regression output.
    """

    def __init__(self, in_channels=256, num_classes=8, num_tower_convs=3):
        super().__init__()
        self.num_classes = num_classes

        # Shared tower: a stack of conv->norm->relu layers.
        # Both the cls head and the reg head branch off from this same tower.
        tower_layers = []
        for _ in range(num_tower_convs):
            tower_layers += [
                nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
                nn.GroupNorm(32, in_channels),
                nn.ReLU(inplace=True),
            ]
        self.tower = nn.Sequential(*tower_layers)

        # Three output heads (1x1 convolutions = per-position linear transforms)
        self.cls_head = nn.Conv2d(in_channels, num_classes,  kernel_size=1)
        self.reg_head = nn.Conv2d(in_channels, 4,            kernel_size=1)
        self.ctr_head = nn.Conv2d(in_channels, 1,            kernel_size=1)

        # One learnable scale per FPN level for regression.
        # The distances (l,t,r,b) are in different ranges at different levels
        # (big objects = big distances = P5, small objects = P3).
        # These scales let the raw output stay in a sensible range regardless.
        self.reg_scales = nn.ParameterList([
            nn.Parameter(torch.tensor(1.0)) for _ in range(3)
        ])

        self._init_weights()

    def _init_weights(self):
        # Standard FCOS initialization.
        # The classification head output bias is set so that early in training,
        # the model predicts "background" for almost everything. This prevents
        # the gradient from being dominated by the flood of background locations.
        import math
        prior_prob = 0.01
        bias_value = -math.log((1 - prior_prob) / prior_prob)
        nn.init.constant_(self.cls_head.bias, bias_value)

        for module in [self.tower, self.reg_head, self.ctr_head]:
            for layer in module.modules():
                if isinstance(layer, nn.Conv2d):
                    nn.init.normal_(layer.weight, std=0.01)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)

    def forward_single_level(self, feat, scale):
        """Run one FPN level through the tower and heads."""
        shared = self.tower(feat)

        cls_out = self.cls_head(shared)
        # cls_out: [B, num_classes, H, W]  -- raw logits, apply sigmoid for probs

        reg_out = self.reg_head(shared)
        # Apply exp(reg_out) * scale to guarantee l,t,r,b > 0
        reg_out = torch.exp(reg_out) * scale
        # reg_out: [B, 4, H, W]  -- (l, t, r, b) distances in image pixels

        ctr_out = self.ctr_head(shared)
        # ctr_out: [B, 1, H, W]  -- raw logits, apply sigmoid for score

        return cls_out, reg_out, ctr_out

    def forward(self, p3, p4, p5):
        cls_outs, reg_outs, ctr_outs = [], [], []

        for feat, scale in zip([p3, p4, p5], self.reg_scales):
            cls_out, reg_out, ctr_out = self.forward_single_level(feat, scale)
            cls_outs.append(cls_out)
            reg_outs.append(reg_out)
            ctr_outs.append(ctr_out)

        return cls_outs, reg_outs, ctr_outs
        # cls_outs: list of 3 tensors [B, num_classes, H_i, W_i]
        # reg_outs: list of 3 tensors [B, 4, H_i, W_i]
        # ctr_outs: list of 3 tensors [B, 1, H_i, W_i]