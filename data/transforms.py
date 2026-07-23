import random
import numpy as np
from PIL import Image
import torch
import torchvision.transforms.functional as TF
import torchvision.transforms as T


# -------------------------------------------------------
# Original transforms from Step 3 (unchanged)
# -------------------------------------------------------

class TrainTransform:
    def __init__(self, crop_size=(256, 512)):
        self.crop_height, self.crop_width = crop_size
        self.color_jitter = T.ColorJitter(brightness=0.3, contrast=0.3,
                                           saturation=0.3, hue=0.1)
        self.normalize = T.Normalize(mean=[0.485, 0.456, 0.406],
                                      std=[0.229, 0.224, 0.225])

    def __call__(self, img, label):
        scale  = random.uniform(0.5, 2.0)
        new_w  = int(img.width  * scale)
        new_h  = int(img.height * scale)
        img    = TF.resize(img,   (new_h, new_w), TF.InterpolationMode.BILINEAR)
        label  = TF.resize(label, (new_h, new_w), TF.InterpolationMode.NEAREST)

        pad_b  = max(0, self.crop_height - new_h)
        pad_r  = max(0, self.crop_width  - new_w)
        if pad_b > 0 or pad_r > 0:
            img   = TF.pad(img,   (0, 0, pad_r, pad_b), fill=0)
            label = TF.pad(label, (0, 0, pad_r, pad_b), fill=255)

        top  = random.randint(0, img.height - self.crop_height)
        left = random.randint(0, img.width  - self.crop_width)
        img   = TF.crop(img,   top, left, self.crop_height, self.crop_width)
        label = TF.crop(label, top, left, self.crop_height, self.crop_width)

        if random.random() > 0.5:
            img   = TF.hflip(img)
            label = TF.hflip(label)

        img   = self.color_jitter(img)
        img   = TF.to_tensor(img)
        img   = self.normalize(img)
        label = torch.from_numpy(np.array(label, dtype=np.int64))
        return img, label


class ValTransform:
    def __init__(self, size=(256, 512)):
        self.size      = size
        self.normalize = T.Normalize(mean=[0.485, 0.456, 0.406],
                                      std=[0.229, 0.224, 0.225])

    def __call__(self, img, label):
        img   = TF.resize(img,   self.size, TF.InterpolationMode.BILINEAR)
        label = TF.resize(label, self.size, TF.InterpolationMode.NEAREST)
        img   = TF.to_tensor(img)
        img   = self.normalize(img)
        label = torch.from_numpy(np.array(label, dtype=np.int64))
        return img, label


# -------------------------------------------------------
# New transforms with bounding box support (Step 4)
# -------------------------------------------------------

def _transform_boxes(boxes, scale, crop_top, crop_left, crop_h, crop_w,
                     flipped, img_w_after_scale):
    """
    Apply the same geometric operations to bounding boxes that were applied
    to the image. Returns the adjusted boxes and a boolean mask for which
    boxes survived (not clipped to nothing).

    boxes     : numpy [N, 4] float32 (x1, y1, x2, y2) in ORIGINAL image space
    scale     : the random scale factor applied to the image
    crop_top  : top-left corner of the crop in scaled image coordinates
    crop_left : top-left corner of the crop in scaled image coordinates
    crop_h    : height of the crop
    crop_w    : width of the crop
    flipped   : whether the image was horizontally flipped
    img_w_after_scale: width of the scaled image (needed for flip)
    """
    if len(boxes) == 0:
        return boxes, np.zeros(0, dtype=bool)

    b = boxes.copy()

    # Step 1: Scale coordinates
    b = b * scale

    # Step 2: Shift by crop offset
    b[:, 0] -= crop_left   # x1
    b[:, 1] -= crop_top    # y1
    b[:, 2] -= crop_left   # x2
    b[:, 3] -= crop_top    # y2

    # Step 3: Clip to crop boundaries
    b[:, 0] = np.clip(b[:, 0], 0, crop_w)
    b[:, 1] = np.clip(b[:, 1], 0, crop_h)
    b[:, 2] = np.clip(b[:, 2], 0, crop_w)
    b[:, 3] = np.clip(b[:, 3], 0, crop_h)

    # Step 4: Flip x coordinates if the image was flipped
    if flipped:
        x1_new     = crop_w - b[:, 2]
        x2_new     = crop_w - b[:, 0]
        b[:, 0]    = x1_new
        b[:, 2]    = x2_new

    # Remove boxes that became empty or tiny after clipping
    widths  = b[:, 2] - b[:, 0]
    heights = b[:, 3] - b[:, 1]
    keep    = (widths >= 4) & (heights >= 4)

    return b[keep].astype(np.float32), keep


class TrainTransformDet:
    """
    Same augmentations as TrainTransform but also transforms bounding boxes.
    Used in Step 4 for joint segmentation + detection training.
    """

    def __init__(self, crop_size=(256, 512)):
        self.crop_height, self.crop_width = crop_size
        self.color_jitter = T.ColorJitter(brightness=0.3, contrast=0.3,
                                           saturation=0.3, hue=0.1)
        self.normalize = T.Normalize(mean=[0.485, 0.456, 0.406],
                                      std=[0.229, 0.224, 0.225])

    def __call__(self, img, label, boxes, det_classes):
        # --- Scale ---
        scale  = random.uniform(0.5, 2.0)
        new_w  = int(img.width  * scale)
        new_h  = int(img.height * scale)
        img    = TF.resize(img,   (new_h, new_w), TF.InterpolationMode.BILINEAR)
        label  = TF.resize(label, (new_h, new_w), TF.InterpolationMode.NEAREST)

        # --- Pad ---
        pad_b = max(0, self.crop_height - new_h)
        pad_r = max(0, self.crop_width  - new_w)
        if pad_b > 0 or pad_r > 0:
            img   = TF.pad(img,   (0, 0, pad_r, pad_b), fill=0)
            label = TF.pad(label, (0, 0, pad_r, pad_b), fill=255)
            new_h += pad_b
            new_w += pad_r

        # --- Random crop ---
        top  = random.randint(0, new_h - self.crop_height)
        left = random.randint(0, new_w  - self.crop_width)
        img   = TF.crop(img,   top, left, self.crop_height, self.crop_width)
        label = TF.crop(label, top, left, self.crop_height, self.crop_width)

        # --- Random flip ---
        flipped = random.random() > 0.5
        if flipped:
            img   = TF.hflip(img)
            label = TF.hflip(label)

        # --- Transform boxes with the same operations ---
        boxes, keep = _transform_boxes(
            boxes, scale, top, left,
            self.crop_height, self.crop_width,
            flipped, new_w
        )
        det_classes = det_classes[keep]

        # --- Image only: colour jitter + normalize ---
        img   = self.color_jitter(img)
        img   = TF.to_tensor(img)
        img   = self.normalize(img)
        label = torch.from_numpy(np.array(label, dtype=np.int64))

        boxes       = torch.from_numpy(boxes)
        det_classes = torch.from_numpy(det_classes)

        return img, label, boxes, det_classes


class ValTransformDet:
    """Resize only, no random augmentation. Also scales boxes proportionally."""

    def __init__(self, size=(256, 512)):
        self.h, self.w = size
        self.normalize = T.Normalize(mean=[0.485, 0.456, 0.406],
                                      std=[0.229, 0.224, 0.225])

    def __call__(self, img, label, boxes, det_classes):
        orig_w, orig_h = img.size   # PIL gives (width, height)
        scale_x = self.w / orig_w
        scale_y = self.h / orig_h

        img   = TF.resize(img,   (self.h, self.w), TF.InterpolationMode.BILINEAR)
        label = TF.resize(label, (self.h, self.w), TF.InterpolationMode.NEAREST)
        img   = TF.to_tensor(img)
        img   = self.normalize(img)
        label = torch.from_numpy(np.array(label, dtype=np.int64))

        if len(boxes) > 0:
            b        = boxes.copy().astype(np.float32)
            b[:, 0] *= scale_x
            b[:, 2] *= scale_x
            b[:, 1] *= scale_y
            b[:, 3] *= scale_y
            boxes = torch.from_numpy(b)
        else:
            boxes = torch.zeros((0, 4), dtype=torch.float32)

        det_classes = torch.from_numpy(det_classes)
        return img, label, boxes, det_classes