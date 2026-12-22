import numpy as np
from PIL import Image

import torch


class DepthModule:
    """
    Wrapper around MiDaS-small for monocular depth estimation.

    MiDaS is already pretrained and frozen. We never fine-tune it.
    We just call it every frame and use its output for BEV projection.

    Why MiDaS instead of training our own depth head?
    - MiDaS is trained on a massive mix of indoor + outdoor + driving datasets.
    - It generalises to any camera without needing calibration.
    - Training monocular depth from scratch requires either stereo pairs or
      LiDAR ground truth, neither of which we have access to.
    - Using it is the same kind of decision as using a pretrained backbone.
    """

    def __init__(self, device, model_type="MiDaS_small"):
        self.device = device

        # MiDaS-small loads its backbone through torch.hub from a second
        # repository without passing trust_repo, so on a first run torch.hub asks
        # on stdin whether to trust it: a prompt for a person, a crash (EOFError)
        # on a server. Fetch it here, trusted explicitly.
        torch.hub.list("rwightman/gen-efficientnet-pytorch", trust_repo=True)

        # Load model from torch hub (uses cached version after first download)
        self.model = torch.hub.load(
            "intel-isl/MiDaS", model_type, trust_repo=True
        )
        self.model.eval()
        self.model.to(device)

        # MiDaS has its own input transform (resize + normalize to specific stats)
        midas_transforms = torch.hub.load(
            "intel-isl/MiDaS", "transforms", trust_repo=True
        )
        self.transform = midas_transforms.small_transform

        print(f"DepthModule ready on {device}  (model: {model_type})")

    @torch.no_grad()
    def predict(self, rgb_frame):
        """
        Run depth estimation on one frame.

        rgb_frame : numpy array (H, W, 3) uint8 in RGB order
        Returns   : numpy array (H, W) float32
                    values in [0.0, 1.0], 1.0 = closest, 0.0 = farthest
        """
        original_h, original_w = rgb_frame.shape[:2]

        # MiDaS transform resizes and normalises the input internally
        input_tensor = self.transform(rgb_frame)
        if input_tensor.dim() == 3:
            input_tensor = input_tensor.unsqueeze(0)
        input_tensor = input_tensor.to(self.device)

        # Raw output: inverse depth, shape varies based on internal resize
        raw = self.model(input_tensor)
        raw = raw.squeeze().cpu().numpy().astype(np.float32)

        # Normalise to [0, 1]
        d_min = raw.min()
        d_max = raw.max()
        if d_max > d_min:
            depth = (raw - d_min) / (d_max - d_min)
        else:
            depth = np.zeros_like(raw)

        # Resize back to the original frame size so depth aligns pixel-for-pixel
        # with the camera image and the segmentation map.
        if depth.shape != (original_h, original_w):
            depth_img = Image.fromarray((depth * 255).astype(np.uint8))
            depth_img = depth_img.resize(
                (original_w, original_h), Image.BILINEAR
            )
            depth = np.array(depth_img, dtype=np.float32) / 255.0

        return depth   # (H, W), float32, 1.0=near 0.0=far