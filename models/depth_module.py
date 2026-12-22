import cv2
import numpy as np

import torch


class DepthModule:
    """
    MiDaS-small, frozen: relative inverse depth from one picture.

    It has no metric scale, so it is only shown (the depth view) and used to find
    the outline of the camera car's own hood (models/geometry.hood_outline).
    Distances come from the road plane.
    """

    def __init__(self, device, model_type="MiDaS_small"):
        self.device = device

        # MiDaS-small loads its backbone through torch.hub from a second
        # repository without passing trust_repo, so on a first run torch.hub asks
        # on stdin whether to trust it: a prompt for a person, a crash (EOFError)
        # on a server. Fetch it here, trusted explicitly.
        torch.hub.list("rwightman/gen-efficientnet-pytorch", trust_repo=True)
        self.model = torch.hub.load("intel-isl/MiDaS", model_type, trust_repo=True)
        self.model.eval()
        self.model.to(device)
        self.transform = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True).small_transform

        print(f"DepthModule ready on {device}  (model: {model_type})")

    @torch.no_grad()
    def predict(self, rgb_frame):
        """(H, W, 3) uint8 RGB -> (H, W) float32 inverse depth, larger = nearer, in the
        network's own units, which wander a little from frame to frame."""
        h, w = rgb_frame.shape[:2]
        batch = self.transform(rgb_frame)
        if batch.dim() == 3:
            batch = batch.unsqueeze(0)
        raw = self.model(batch.to(self.device)).squeeze().cpu().numpy().astype(np.float32)
        return cv2.resize(raw, (w, h), interpolation=cv2.INTER_LINEAR)
