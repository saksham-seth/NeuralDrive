import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from data import CityscapesDataset, TrainTransform, ValTransform
from data.class_info import CLASS_COLORS, CLASS_NAMES, IGNORE_INDEX


# --- UPDATE THIS PATH ---
# Point this to the folder that contains leftImg8bit/ and gtFine/
CITYSCAPES_ROOT = "data/cityscapes"


def label_tensor_to_color_image(label_tensor):
    """
    Converts a label tensor (H, W) with class IDs into a color RGB image.
    Each class gets its official Cityscapes color. Ignore pixels (255) stay black.
    """
    label = label_tensor.numpy()
    colored = np.zeros((label.shape[0], label.shape[1], 3), dtype=np.uint8)
    for class_id, color in enumerate(CLASS_COLORS):
        colored[label == class_id] = color
    # Pixels with value 255 stay black (the default np.zeros fill)
    return Image.fromarray(colored)


def unnormalize_image(img_tensor):
    """
    Reverse the ImageNet normalization so we can display the image.
    """
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    img = img_tensor * std + mean
    img = (img.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
    return Image.fromarray(img)


def run():
    if not os.path.exists(CITYSCAPES_ROOT):
        print(f"ERROR: Cityscapes not found at '{CITYSCAPES_ROOT}'")
        print("Update CITYSCAPES_ROOT at the top of this script.")
        return

    os.makedirs("debug_outputs", exist_ok=True)

    # --- Test training dataset ---
    train_ds = CityscapesDataset(
        root=CITYSCAPES_ROOT,
        split='train',
        transform=TrainTransform(crop_size=(256, 512))
    )
    val_ds = CityscapesDataset(
        root=CITYSCAPES_ROOT,
        split='val',
        transform=ValTransform(size=(256, 512))
    )

    # --- Inspect 3 training samples ---
    print("\n--- Inspecting 3 training samples ---")
    for i in range(3):
        img, label = train_ds[i]

        print(f"\nSample {i}:")
        print(f"  Image tensor shape : {list(img.shape)}   (channels, height, width)")
        print(f"  Label tensor shape : {list(label.shape)} (height, width)")
        print(f"  Image value range  : [{img.min():.2f}, {img.max():.2f}]")

        unique_classes = sorted(label.unique().tolist())
        # Filter out 255 for readability
        valid_classes = [c for c in unique_classes if c != IGNORE_INDEX]
        print(f"  Classes present    : {[CLASS_NAMES[c] for c in valid_classes]}")

        # Save side-by-side: original image | colored label
        img_vis   = unnormalize_image(img)
        label_vis = label_tensor_to_color_image(label)
        combined  = Image.new('RGB', (img_vis.width * 2, img_vis.height))
        combined.paste(img_vis,   (0, 0))
        combined.paste(label_vis, (img_vis.width, 0))
        save_path = f"debug_outputs/sample_{i}.png"
        combined.save(save_path)
        print(f"  Saved to           : {save_path}")

    # --- Test DataLoader (batching) ---
    print("\n--- Testing DataLoader ---")
    loader = DataLoader(
        train_ds,
        batch_size=4,
        shuffle=True,
        num_workers=0   # Use 0 first; increase to 2-4 after confirming it works
    )
    batch_imgs, batch_labels = next(iter(loader))
    print(f"Batch images shape : {list(batch_imgs.shape)}   (batch, channels, H, W)")
    print(f"Batch labels shape : {list(batch_labels.shape)} (batch, H, W)")

    # Sanity check: label values should only be 0-18 or 255
    max_label = batch_labels[batch_labels != IGNORE_INDEX].max().item()
    min_label = batch_labels[batch_labels != IGNORE_INDEX].min().item()
    print(f"Label value range (excl. 255): [{int(min_label)}, {int(max_label)}]")
    assert max_label <= 18, "ERROR: label has value > 18. Check class mapping."
    assert min_label >= 0,  "ERROR: label has negative value. Check class mapping."

    print("\nStep 2 passed. Check debug_outputs/ to visually verify the labels.")


if __name__ == "__main__":
    run()