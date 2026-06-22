import torch.nn as nn
import torch.nn.functional as F


class SegmentationHead(nn.Module):

    def __init__(self, in_channels=256, num_classes=19):
        super().__init__()

        # Two conv layers that process the combined p3+p4+p5 features.
        # Each conv layer: convolve -> normalize -> activate.
        # GroupNorm(32, 256): divide 256 channels into 32 groups of 8.
        # GroupNorm(16, 128): divide 128 channels into 16 groups of 8.
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 256, kernel_size=3, padding=1),
            nn.GroupNorm(32, 256),
            nn.ReLU(inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.GroupNorm(16, 128),
            nn.ReLU(inplace=True),
        )

        # Final layer: 128 channels -> num_classes channels.
        # 1x1 conv means it looks at each position independently (no neighbors).
        # This outputs the raw score for each class at each pixel.
        self.final = nn.Conv2d(128, num_classes, kernel_size=1)

    def forward(self, p3, p4, p5, output_size):
        # p3: [B, 256, H/8, W/8]   -- highest resolution, fine detail
        # p4: [B, 256, H/16, W/16] -- medium
        # p5: [B, 256, H/32, W/32] -- lowest resolution, global context
        # output_size: (H, W) of the original input image

        # Upsample p4 and p5 to match p3's spatial size, then sum all three.
        # This gives every spatial position access to info from all zoom levels.
        p4_up = F.interpolate(p4, size=p3.shape[-2:], mode='bilinear', align_corners=False)
        p5_up = F.interpolate(p5, size=p3.shape[-2:], mode='bilinear', align_corners=False)
        x = p3 + p4_up + p5_up
        # x: [B, 256, H/8, W/8]

        # Process with two conv layers
        x = self.conv1(x)   # [B, 256, H/8, W/8]
        x = self.conv2(x)   # [B, 128, H/8, W/8]

        # Upsample back to the original input resolution
        x = F.interpolate(x, size=output_size, mode='bilinear', align_corners=False)
        # x: [B, 128, H, W]

        # Output one score per class per pixel
        x = self.final(x)
        # x: [B, 19, H, W]  <-- 19 class scores at every pixel

        return x