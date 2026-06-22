import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


class FPN(nn.Module):
    """
    Feature Pyramid Network.

    EfficientNet gives us three feature maps at different resolutions.
    Their channel counts are different (48, 136, 384) and they have
    no connection to each other.

    FPN does two things:
    1. Converts all three to the same channel count (256) via 1x1 convolutions.
       A 1x1 conv is just a learned channel mixer - it doesn't look at neighbors,
       just mixes the channels at each individual position.
    2. Adds the deepest (most semantically rich) features down to the shallower
       levels. This way, the high-res level gets context from the low-res level.
    """

    def __init__(self, in_channels_list, out_channels=256):
        super().__init__()

        c3_in, c4_in, c5_in = in_channels_list

        # Lateral connections: convert each level to 256 channels
        # "Lateral" because they connect horizontally in the network diagram
        self.lat_c3 = nn.Conv2d(c3_in, out_channels, kernel_size=1)
        self.lat_c4 = nn.Conv2d(c4_in, out_channels, kernel_size=1)
        self.lat_c5 = nn.Conv2d(c5_in, out_channels, kernel_size=1)

        # Output convolutions: after adding features from above, smooth things out
        # 3x3 conv reduces grid artifacts that appear when you upsample
        self.out_p3 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.out_p4 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.out_p5 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, c3, c4, c5):
        # Step 1: Convert all to 256 channels
        p3 = self.lat_c3(c3)   # [B, 48, 32, 64]  -> [B, 256, 32, 64]
        p4 = self.lat_c4(c4)   # [B, 136, 16, 32] -> [B, 256, 16, 32]
        p5 = self.lat_c5(c5)   # [B, 384, 8, 16]  -> [B, 256, 8, 16]

        # Step 2: Top-down pathway - flow information from deep to shallow
        # Upsample p5 to match p4's size, then add them element-wise
        p4 = p4 + F.interpolate(p5, size=p4.shape[-2:], mode='nearest')
        # Now upsample the enriched p4 to match p3's size, then add
        p3 = p3 + F.interpolate(p4, size=p3.shape[-2:], mode='nearest')

        # Step 3: Smooth each level with a 3x3 conv
        p3 = self.out_p3(p3)
        p4 = self.out_p4(p4)
        p5 = self.out_p5(p5)

        return p3, p4, p5
        # All outputs: 256 channels, at strides 8, 16, 32 respectively


class Backbone(nn.Module):
    """
    The full feature extractor: EfficientNet-B3 + FPN + Dropout.

    Why EfficientNet-B3 specifically?
    - B0 is too lightweight, gives weaker features for complex driving scenes
    - B5+ is too heavy, too slow for our demo on M3 Mac
    - B3 hits the sweet spot: good features, runs inference in under 1 second per frame
    - Already trained on 1.2 million ImageNet images, so it already "knows" how to see
    """

    def __init__(self, dropout_p=0.1):
        super().__init__()

        # Load EfficientNet-B3 pretrained on ImageNet
        # features_only=True: don't give us the final class prediction,
        #   give us the intermediate feature maps instead
        # out_indices=[2, 3, 4]: we want the feature maps at strides 8, 16, 32
        self.efficientnet = timm.create_model(
            'efficientnet_b3',
            pretrained=True,
            features_only=True,
            out_indices=[2, 3, 4]
        )

        # Get the channel counts from the backbone
        # For EfficientNet-B3, this will be [48, 136, 384]
        in_channels = self.efficientnet.feature_info.channels()

        # Build the FPN on top
        self.fpn = FPN(in_channels_list=in_channels, out_channels=256)

        # Dropout: randomly zeroes out entire channels (not individual pixels)
        # p=0.1 means 10% of channels are zeroed each forward pass
        # During normal training: PyTorch automatically disables this in eval mode
        # For uncertainty estimation later: we force train mode to keep dropout active,
        #   run the same image 20 times, and measure how much outputs vary
        self.dropout = nn.Dropout2d(p=dropout_p)

        # Freeze the EfficientNet BatchNorm layers
        # EfficientNet has BatchNorm which behaves differently in train vs eval.
        # With batch size 4-8, BatchNorm gives noisy statistics.
        # Fix: lock the BN layers to eval mode (use stored running statistics)
        # The EfficientNet weights still get updated by gradient descent,
        # only the BN statistics are frozen.
        self._freeze_batchnorm()

    def _freeze_batchnorm(self):
        for module in self.efficientnet.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()

    def train(self, mode=True):
        # Override train() so that when you call model.train(),
        # the EfficientNet BN layers stay frozen regardless
        super().train(mode)
        self._freeze_batchnorm()
        return self

    def forward(self, x):
        # x: [batch_size, 3, H, W] - a batch of normalized RGB images

        # Get three feature maps from EfficientNet
        c3, c4, c5 = self.efficientnet(x)
        # c3: [B, 48, H/8, W/8]
        # c4: [B, 136, H/16, W/16]
        # c5: [B, 384, H/32, W/32]

        # Combine with FPN
        p3, p4, p5 = self.fpn(c3, c4, c5)
        # p3: [B, 256, H/8, W/8]
        # p4: [B, 256, H/16, W/16]
        # p5: [B, 256, H/32, W/32]

        # Apply spatial dropout to FPN outputs
        p3 = self.dropout(p3)
        p4 = self.dropout(p4)
        p5 = self.dropout(p5)

        return p3, p4, p5