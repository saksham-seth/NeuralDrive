import os
import sys
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from PIL import Image
import torch

from models.depth_module import DepthModule


def colorize_depth(depth):
    """
    Turn a (H, W) float32 depth map into an RGB image using a simple
    blue-to-red colour scale: blue = far, red = close.
    """
    d = (depth * 255).astype(np.uint8)
    # Use PIL's built-in colour map approximation
    rgb = np.zeros((*d.shape, 3), dtype=np.uint8)
    rgb[:, :, 0] = d           # red channel  = close
    rgb[:, :, 2] = 255 - d     # blue channel = far
    return rgb


def test():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}")

    module = DepthModule(device=device)

    # Create a synthetic test image (random RGB, just to check shapes + no crash)
    dummy_frame = np.random.randint(0, 255, (256, 512, 3), dtype=np.uint8)
    depth = module.predict(dummy_frame)

    print(f"Input  shape: {dummy_frame.shape}")
    print(f"Output shape: {depth.shape}")
    print(f"Depth range : [{depth.min():.4f}, {depth.max():.4f}]")

    assert depth.shape == (256, 512), \
        f"Depth shape mismatch: expected (256, 512), got {depth.shape}"
    assert depth.min() >= 0.0 and depth.max() <= 1.0, \
        "Depth values out of [0, 1] range"

    # If you have a real image to test with, swap the path here
    # real_img = np.array(Image.open("path/to/image.jpg").convert("RGB"))
    # real_depth = module.predict(real_img)
    # Image.fromarray(colorize_depth(real_depth)).save("debug_outputs/depth_test.png")

    os.makedirs("debug_outputs", exist_ok=True)
    Image.fromarray(colorize_depth(depth)).save("debug_outputs/depth_test.png")
    print("Saved test output to debug_outputs/depth_test.png")
    print("Step 5 passed.")


if __name__ == "__main__":
    test()