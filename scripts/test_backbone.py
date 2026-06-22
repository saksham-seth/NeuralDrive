import os
import sys

# This makes Python able to find our project modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from models import Backbone


def test():
    # Pick the right device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using MPS (Apple Silicon GPU)")
    else:
        device = torch.device("cpu")
        print("Using CPU (MPS not available)")

    print("\nLoading backbone (this downloads EfficientNet weights the first time)...")
    model = Backbone(dropout_p=0.1)
    model = model.to(device)

    # Simulate a batch of 2 images at 256x512
    # The values here are meaningless, we just want to test shapes
    dummy_input = torch.randn(2, 3, 256, 512).to(device)

    print("Running forward pass...")
    with torch.no_grad():
        p3, p4, p5 = model(dummy_input)

    print("\n--- Output shapes ---")
    print(f"Input:  {list(dummy_input.shape)}  (batch=2, channels=3, H=256, W=512)")
    print(f"P3:     {list(p3.shape)}     (stride 8  -> spatial is 1/8 of input)")
    print(f"P4:     {list(p4.shape)}     (stride 16 -> spatial is 1/16 of input)")
    print(f"P5:     {list(p5.shape)}       (stride 32 -> spatial is 1/32 of input)")

    # Verify expected shapes
    assert p3.shape == (2, 256, 32, 64), f"P3 shape wrong: {p3.shape}"
    assert p4.shape == (2, 256, 16, 32), f"P4 shape wrong: {p4.shape}"
    assert p5.shape == (2, 256, 8, 16),  f"P5 shape wrong: {p5.shape}"

    # Quick test: dropout should change output in train mode
    model.train()
    out1_p3, _, _ = model(dummy_input)
    out2_p3, _, _ = model(dummy_input)
    # These should be slightly different because dropout is random
    are_different = not torch.allclose(out1_p3, out2_p3)
    print(f"\nDropout check (two runs differ in train mode): {are_different}")
    # Should print True. If False, dropout isn't working.

    # In eval mode, outputs should be identical (dropout disabled)
    model.eval()
    with torch.no_grad():
        out1_p3, _, _ = model(dummy_input)
        out2_p3, _, _ = model(dummy_input)
    are_same = torch.allclose(out1_p3, out2_p3)
    print(f"Eval mode check  (two runs same in eval mode):   {are_same}")
    # Should print True.

    print("\nBackbone works.")


if __name__ == "__main__":
    test()