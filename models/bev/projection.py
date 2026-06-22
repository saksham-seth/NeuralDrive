import numpy as np
from data.class_info import CLASS_COLORS

# The set of segmentation class IDs we actually want to show on BEV.
# We skip sky, buildings, fences, poles because:
# - depth is unreliable for those (thin vertical structures, infinite sky)
# - they are not useful for path planning anyway
BEV_SEMANTIC_FILTER = {
    0,   # road
    1,   # sidewalk
    9,   # terrain (grass verges)
    11,  # person
    12,  # rider
    13,  # car
    14,  # truck
    15,  # bus
    16,  # train
    17,  # motorcycle
    18,  # bicycle
}


class BEVProjector:
    """
    Projects a front-camera view into a top-down bird's eye view grid.

    The grid is fixed in the ego vehicle's frame:
    - Ego vehicle sits near the bottom center.
    - Forward direction goes up (increasing row index = closer to ego).
    - Lateral direction: left = left, right = right.

    Grid dimensions:
    - 400 rows x 320 columns
    - 0.25 metres per cell
    - Covers: 100m forward, 10m behind ego, 40m each side
    """

    def __init__(self):
        # Grid size in pixels
        self.grid_h = 400
        self.grid_w = 320

        # How many metres each BEV pixel represents
        self.resolution = 0.25   # m/px

        # Depth range to consider (metres, approximate because MiDaS is relative)
        self.z_near = 1.5    # skip anything closer than 1.5m (own bonnet)
        self.z_far  = 60.0   # skip anything further than 60m (too uncertain)

        # Lateral range
        self.x_half = self.grid_w * self.resolution / 2   # = 40m

        # Where the ego vehicle appears in the BEV grid
        self.ego_row = int(self.grid_h * 0.85)   # near the bottom
        self.ego_col = self.grid_w // 2           # horizontally centered

        # MiDaS outputs values in [0, 1] (relative inverse depth).
        # We multiply by this to get approximate metric depth.
        # The scale is not perfectly accurate but the relative layout is correct.
        self.depth_scale_m = 60.0

    def get_default_intrinsics(self, img_h, img_w):
        """
        Estimated camera intrinsics for a typical wide-angle dashcam.

        fx and fy define the focal length in pixels. A rough rule of thumb
        for a 90-degree horizontal field of view is fx = image_width / 2.
        We use 1.1 * width which approximates an ~85-degree FoV.

        If you want to use real Cityscapes intrinsics at 256x512 resolution:
        fx = 565.6, fy = 566.3, cx = 274.2, cy = 128.3
        (Original Cityscapes intrinsics scaled from 2048x1024 by factor 0.25)
        """
        return {
            'fx': img_w * 1.1,
            'fy': img_w * 1.1,
            'cx': img_w / 2.0,
            'cy': img_h / 2.0,
        }

    def project(self, depth_map, seg_map, intrinsics=None):
        """
        Project pixels from camera view to BEV grid.

        depth_map  : (H, W) float32, values in [0, 1]. 1 = near, 0 = far.
        seg_map    : (H, W) int64, segmentation class IDs (0-18, or 255).
        intrinsics : dict with fx, fy, cx, cy. Uses default if None.

        Returns
        -------
        bev_grid : (grid_h, grid_w) uint8
            Each cell contains a segmentation class ID, or 255 if empty.
        """
        H, W = depth_map.shape
        if intrinsics is None:
            intrinsics = self.get_default_intrinsics(H, W)

        fx = intrinsics['fx']
        fy = intrinsics['fy']
        cx = intrinsics['cx']
        cy = intrinsics['cy']

        # Pixel coordinate grids: uu[v, u] = u, vv[v, u] = v
        uu, vv = np.meshgrid(
            np.arange(W, dtype=np.float32),
            np.arange(H, dtype=np.float32)
        )

        # Approximate metric depth
        Z = depth_map * self.depth_scale_m    # [H, W] in metres

        # Backproject pixel to camera-frame 3D position
        # X: lateral distance (positive = right)
        # Z: forward distance (positive = ahead)
        X = (uu - cx) * Z / (fx + 1e-7)

        # --- Filters ---

        # 1. Semantic filter: only paint classes that are useful on BEV
        sem_mask = np.isin(seg_map, list(BEV_SEMANTIC_FILTER))

        # 2. Depth range filter
        depth_mask = (Z > self.z_near) & (Z < self.z_far)

        # 3. Skip the top third of the image (sky, trees, signs)
        # BEV is only useful for things near ground level
        sky_mask = (vv > H * 0.33)

        valid = sem_mask & depth_mask & sky_mask

        # --- Discretise to BEV grid ---
        # Forward (Z) maps to rows: further Z = higher in the grid (smaller row number)
        bev_row = (self.ego_row - Z[valid] / self.resolution).astype(np.int32)

        # Lateral (X) maps to cols: right X = right col
        bev_col = (self.ego_col + X[valid] / self.resolution).astype(np.int32)

        # Only keep cells that fall inside the grid
        in_bounds = (
            (bev_row >= 0) & (bev_row < self.grid_h) &
            (bev_col >= 0) & (bev_col < self.grid_w)
        )
        bev_row = bev_row[in_bounds]
        bev_col = bev_col[in_bounds]
        labels  = seg_map[valid][in_bounds].astype(np.uint8)
        depths  = Z[valid][in_bounds]

        # Paint far-to-near: near objects go on top of far ones
        order   = np.argsort(depths)[::-1]   # descending depth
        bev_row = bev_row[order]
        bev_col = bev_col[order]
        labels  = labels[order]

        # Initialise grid to 255 (empty)
        bev_grid = np.full((self.grid_h, self.grid_w), 255, dtype=np.uint8)
        bev_grid[bev_row, bev_col] = labels

        return bev_grid

    def pixel_to_world(self, u, v, depth_val, img_h=256, img_w=512, intrinsics=None):
        """
        Convert one image pixel at a given depth to approximate world coords.

        Used to place detected objects at real (X, Z) positions for:
        - Painting them on BEV as rectangles (cleaner than scatter pixels)
        - Trajectory prediction in world space

        Returns (world_x, world_z, bev_row, bev_col).
        world_x: lateral metres (right = positive)
        world_z: forward metres
        """
        if intrinsics is None:
            intrinsics = self.get_default_intrinsics(img_h, img_w)

        Z = float(depth_val) * self.depth_scale_m
        X = (float(u) - intrinsics['cx']) * Z / (intrinsics['fx'] + 1e-7)

        bev_row = int(self.ego_row - Z / self.resolution)
        bev_col = int(self.ego_col + X / self.resolution)
        bev_row = max(0, min(self.grid_h - 1, bev_row))
        bev_col = max(0, min(self.grid_w - 1, bev_col))

        return X, Z, bev_row, bev_col

    def to_rgb(self, bev_grid):
        """
        Render the semantic BEV grid to an RGB image for display.
        Empty cells (255) become very dark gray (not pure black, so you can
        tell them apart from the road which is a slightly lighter gray).
        """
        rgb = np.full((self.grid_h, self.grid_w, 3), 15, dtype=np.uint8)

        for class_id, color in enumerate(CLASS_COLORS):
            rgb[bev_grid == class_id] = color

        # Mark ego vehicle position with a white rectangle
        er, ec = self.ego_row, self.ego_col
        rgb[er-6:er+2, ec-4:ec+4] = (255, 255, 255)

        return rgb