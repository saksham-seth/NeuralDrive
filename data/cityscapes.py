import os
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from data.class_info import (
    LABEL_TO_TRAINID, IGNORE_INDEX,
    LABEL_TO_DET_CLASS
)


class CityscapesDataset(Dataset):

    def __init__(self, root, split='train', transform=None, with_detections=False):
        """
        root            : folder containing leftImg8bit/ and gtFine/
        split           : 'train' or 'val'
        transform       : callable (img, label) -> (tensor, tensor)
                          or if with_detections=True:
                          callable (img, label, boxes, classes) -> (tensor, tensor, tensor, tensor)
        with_detections : if True, also load bounding boxes from instance masks
        """
        self.root            = root
        self.split           = split
        self.transform       = transform
        self.with_detections = with_detections
        self.samples         = self._find_all_pairs()
        print(f"Cityscapes {split}: {len(self.samples)} images  "
              f"(detections={'on' if with_detections else 'off'})")

    def _find_all_pairs(self):
        pairs    = []
        img_root = os.path.join(self.root, 'leftImg8bit', self.split)

        if not os.path.exists(img_root):
            raise FileNotFoundError(
                f"Could not find: {img_root}\n"
                f"Make sure 'root' points to the folder containing leftImg8bit/ and gtFine/"
            )

        for city in sorted(os.listdir(img_root)):
            city_dir = os.path.join(img_root, city)
            if not os.path.isdir(city_dir):
                continue
            for fname in sorted(os.listdir(city_dir)):
                if not fname.endswith('_leftImg8bit.png'):
                    continue
                img_path   = os.path.join(city_dir, fname)
                label_name = fname.replace('_leftImg8bit.png', '_gtFine_labelIds.png')
                label_path = os.path.join(self.root, 'gtFine', self.split, city, label_name)
                if os.path.exists(label_path):
                    pairs.append((img_path, label_path))
        return pairs

    def _convert_raw_to_trainids(self, label_array):
        result = np.full_like(label_array, IGNORE_INDEX, dtype=np.uint8)
        for raw_id, train_id in LABEL_TO_TRAINID.items():
            result[label_array == raw_id] = train_id
        return result

    def _load_boxes(self, label_path):
        """
        Load bounding boxes from the Cityscapes instance segmentation file.

        The instance file stores pixel values as:
          - non-instance classes: just the raw label_id
          - instance classes: label_id * 1000 + instance_index

        So instance_id 26003 = car (label 26), third car in the image.
        We decode label_id = inst_id // 1000, then find the bounding box
        of each unique instance by looking at where its pixels are.
        """
        inst_path  = label_path.replace('_gtFine_labelIds.png', '_gtFine_instanceIds.png')
        inst_array = np.array(Image.open(inst_path), dtype=np.int32)

        boxes   = []
        classes = []

        for inst_id in np.unique(inst_array):
            if inst_id < 1000:
                continue  # not an instance annotation

            label_id = inst_id // 1000
            if label_id not in LABEL_TO_DET_CLASS:
                continue  # class not in our 8 detection categories

            # Find rows and columns that contain this instance
            mask = (inst_array == inst_id)
            rows = np.where(mask.any(axis=1))[0]
            cols = np.where(mask.any(axis=0))[0]
            x1, x2 = int(cols[0]),  int(cols[-1])
            y1, y2 = int(rows[0]),  int(rows[-1])

            # Skip tiny boxes (likely annotation noise)
            if (x2 - x1) < 8 or (y2 - y1) < 8:
                continue

            boxes.append([x1, y1, x2, y2])
            classes.append(LABEL_TO_DET_CLASS[label_id])

        if len(boxes) == 0:
            return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64)

        return np.array(boxes, dtype=np.float32), np.array(classes, dtype=np.int64)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label_path = self.samples[idx]

        img       = Image.open(img_path).convert('RGB')
        label_raw = Image.open(label_path)
        label_arr = self._convert_raw_to_trainids(np.array(label_raw, dtype=np.int32))
        label     = Image.fromarray(label_arr)

        if self.with_detections:
            boxes, det_classes = self._load_boxes(label_path)
            # boxes: numpy [N, 4] float32, in original image pixel coords
            # det_classes: numpy [N] int64
            if self.transform is not None:
                img, label, boxes, det_classes = self.transform(
                    img, label, boxes, det_classes
                )
            return img, label, boxes, det_classes

        # Original behaviour (no detection)
        if self.transform is not None:
            img, label = self.transform(img, label)
        return img, label