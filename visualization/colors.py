import numpy as np

# ------------------------------------------------------------------
# Segmentation: one RGB color per Cityscapes class (0-18)
# ------------------------------------------------------------------
SEG_COLORS = np.array([
    [128,  64, 128],   #  0 road
    [244,  35, 232],   #  1 sidewalk
    [ 70,  70,  70],   #  2 building
    [102, 102, 156],   #  3 wall
    [190, 153, 153],   #  4 fence
    [153, 153, 153],   #  5 pole
    [250, 170,  30],   #  6 traffic light
    [220, 220,   0],   #  7 traffic sign
    [107, 142,  35],   #  8 vegetation
    [152, 251, 152],   #  9 terrain
    [ 70, 130, 180],   # 10 sky
    [220,  20,  60],   # 11 person
    [255,   0,   0],   # 12 rider
    [  0,   0, 142],   # 13 car
    [  0,   0,  70],   # 14 truck
    [  0,  60, 100],   # 15 bus
    [  0,  80, 100],   # 16 train
    [  0,   0, 230],   # 17 motorcycle
    [119,  11,  32],   # 18 bicycle
], dtype=np.uint8)

# ------------------------------------------------------------------
# Detection boxes: one RGB color per detection class (0-7)
# ------------------------------------------------------------------
DET_BOX_COLORS = [
    (220,  20,  60),   # 0 person
    (255,   0,   0),   # 1 rider
    ( 50, 180, 255),   # 2 car     - bright blue (easy to see)
    (  0, 140, 255),   # 3 truck
    (  0, 100, 200),   # 4 bus
    (  0, 150, 150),   # 5 train
    (180,  50, 255),   # 6 motorcycle
    (255, 150,  50),   # 7 bicycle
]

# ------------------------------------------------------------------
# Trajectory arcs: K=5 colors for the 5 hypotheses
# Bright/neon to stand out on the dark BEV canvas
# ------------------------------------------------------------------
TRAJ_COLORS = [
    (  0, 255, 180),   # cyan-green  (most likely path)
    ( 80, 220, 255),   # sky blue
    (255, 220,   0),   # amber
    (255, 100, 160),   # pink
    (180, 100, 255),   # purple
]

# ------------------------------------------------------------------
# Forward-collision warning levels (inference/fcw.py) and their colors
# ------------------------------------------------------------------
FCW_COLORS = {
    'clear':   ( 50, 220,  50),   # green
    'caution': (255, 165,   0),   # orange
    'warning': (255,  50,  50),   # red
}
RANGE_LABEL_COLOR = (225, 225, 225)  # ranges of objects the warning is not about

# BEV background (dark blue-gray)
BEV_BG_COLOR = (15, 18, 28)