# Maps raw Cityscapes label IDs to training IDs (0-18)
# 255 means "ignore this pixel during training"
LABEL_TO_TRAINID = {
    0: 255,   # unlabeled
    1: 255,   # egoVehicle
    2: 255,   # rectificationBorder
    3: 255,   # out of roi
    4: 255,   # static
    5: 255,   # dynamic
    6: 255,   # ground
    7: 0,     # road
    8: 1,     # sidewalk
    9: 255,   # parking
    10: 255,  # railTrack
    11: 2,    # building
    12: 3,    # wall
    13: 4,    # fence
    14: 255,  # guardRail
    15: 255,  # bridge
    16: 255,  # tunnel
    17: 5,    # pole
    18: 255,  # poleGroup
    19: 6,    # trafficLight
    20: 7,    # trafficSign
    21: 8,    # vegetation
    22: 9,    # terrain
    23: 10,   # sky
    24: 11,   # person
    25: 12,   # rider
    26: 13,   # car
    27: 14,   # truck
    28: 15,   # bus
    29: 255,  # caravan
    30: 255,  # trailer
    31: 16,   # train
    32: 17,   # motorcycle
    33: 18,   # bicycle
    -1: 255,  # licensePlate
}

CLASS_NAMES = [
    'road', 'sidewalk', 'building', 'wall', 'fence', 'pole',
    'traffic light', 'traffic sign', 'vegetation', 'terrain', 'sky',
    'person', 'rider', 'car', 'truck', 'bus', 'train', 'motorcycle', 'bicycle',
]

CLASS_COLORS = [
    (128, 64, 128), (244, 35, 232), (70, 70, 70), (102, 102, 156),
    (190, 153, 153), (153, 153, 153), (250, 170, 30), (220, 220, 0),
    (107, 142, 35), (152, 251, 152), (70, 130, 180), (220, 20, 60),
    (255, 0, 0), (0, 0, 142), (0, 0, 70), (0, 60, 100),
    (0, 80, 100), (0, 0, 230), (119, 11, 32),
]

NUM_CLASSES = 19
IGNORE_INDEX = 255

# ------------------------------------------------------------------
# Detection-specific info (added in Step 4)
# ------------------------------------------------------------------
# Only 8 of the 19 classes have instance-level bounding box annotations
# in Cityscapes. These are the classes we detect with bounding boxes.

DET_CLASS_NAMES = [
    'person', 'rider', 'car', 'truck', 'bus', 'train', 'motorcycle', 'bicycle'
]
NUM_DET_CLASSES = 8

# Maps raw Cityscapes label_id -> detection class ID (0-7)
# These are the raw IDs (before trainId mapping), from the instanceIds file.
# label_id = instance_id // 1000  (how Cityscapes encodes instances)
LABEL_TO_DET_CLASS = {
    24: 0,   # person
    25: 1,   # rider
    26: 2,   # car
    27: 3,   # truck
    28: 4,   # bus
    31: 5,   # train
    32: 6,   # motorcycle
    33: 7,   # bicycle
}

# Colors for drawing detection boxes in the demo (one per class)
DET_COLORS = [
    (220, 20, 60),   # person    - crimson
    (255, 0, 0),     # rider     - red
    (0, 0, 142),     # car       - dark blue
    (0, 0, 70),      # truck     - very dark blue
    (0, 60, 100),    # bus       - navy
    (0, 80, 100),    # train     - dark teal
    (0, 0, 230),     # motorcycle- bright blue
    (119, 11, 32),   # bicycle   - dark red
]

# Scale ranges used to assign objects to FPN levels in FCOS.
# A small object (max edge distance <= 64px) goes to P3.
# A medium object goes to P4. A large object goes to P5.
DET_SCALE_RANGES = [
    (0,   64),          # P3 - stride 8
    (64,  128),         # P4 - stride 16
    (128, float('inf')) # P5 - stride 32
]
DET_STRIDES = [8, 16, 32]