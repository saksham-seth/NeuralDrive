import torch
import torch.nn as nn
import torch.nn.functional as F

from data.class_info import DET_STRIDES, DET_SCALE_RANGES, NUM_DET_CLASSES


# -------------------------------------------------------
# Segmentation loss (unchanged from Step 3)
# -------------------------------------------------------

def seg_loss(pred_logits, targets):
    return F.cross_entropy(pred_logits, targets, ignore_index=255)


# -------------------------------------------------------
# Detection losses (new in Step 4)
# -------------------------------------------------------

def focal_loss(pred_logits, targets, alpha=0.25, gamma=2.0):
    """
    A modification of standard cross-entropy that downweights easy examples.

    The problem with plain cross-entropy for detection: almost every spatial
    location is background. The model quickly learns to always predict background
    because that is right 99% of the time. The foreground (actual objects) gets
    drowned out.

    Focal loss adds (1 - p_t)^gamma as a weight. When the model is already very
    confident and correct (p_t near 1), this weight is nearly 0 -- the loss
    ignores easy examples. When the model is wrong (p_t near 0), the weight is
    near 1 -- the loss pays full attention to hard examples.

    pred_logits : [B, C, H, W] raw scores (not sigmoid'd)
    targets     : [B, C, H, W] binary float (0.0 or 1.0)
    """
    bce    = F.binary_cross_entropy_with_logits(pred_logits, targets, reduction='none')
    probs  = pred_logits.sigmoid()
    p_t    = targets * probs + (1 - targets) * (1 - probs)  # prob of correct class
    weight = (1 - p_t) ** gamma
    alpha_t = targets * alpha + (1 - targets) * (1 - alpha)
    loss   = alpha_t * weight * bce

    # Normalize by number of positive locations so the loss scale doesn't
    # blow up when there are many objects in the image.
    num_pos = targets.sum().clamp(min=1)
    return loss.sum() / num_pos


def giou_loss(pred_boxes, target_boxes):
    """
    Generalized IoU loss. Better than L1 for box regression because it
    accounts for the overlap AND the distance when boxes don't overlap.

    pred_boxes   : [N, 4] float (x1, y1, x2, y2)
    target_boxes : [N, 4] float (x1, y1, x2, y2)
    """
    # Intersection
    ix1    = torch.max(pred_boxes[:, 0], target_boxes[:, 0])
    iy1    = torch.max(pred_boxes[:, 1], target_boxes[:, 1])
    ix2    = torch.min(pred_boxes[:, 2], target_boxes[:, 2])
    iy2    = torch.min(pred_boxes[:, 3], target_boxes[:, 3])
    inter  = (ix2 - ix1).clamp(0) * (iy2 - iy1).clamp(0)

    # Union
    pred_area = (pred_boxes[:, 2] - pred_boxes[:, 0]).clamp(0) * \
                (pred_boxes[:, 3] - pred_boxes[:, 1]).clamp(0)
    targ_area = (target_boxes[:, 2] - target_boxes[:, 0]).clamp(0) * \
                (target_boxes[:, 3] - target_boxes[:, 1]).clamp(0)
    union  = pred_area + targ_area - inter + 1e-7
    iou    = inter / union

    # Enclosing box (smallest box that contains both pred and target)
    ex1    = torch.min(pred_boxes[:, 0], target_boxes[:, 0])
    ey1    = torch.min(pred_boxes[:, 1], target_boxes[:, 1])
    ex2    = torch.max(pred_boxes[:, 2], target_boxes[:, 2])
    ey2    = torch.max(pred_boxes[:, 3], target_boxes[:, 3])
    enc    = (ex2 - ex1).clamp(0) * (ey2 - ey1).clamp(0) + 1e-7

    giou   = iou - (enc - union) / enc
    return (1 - giou).mean()


# -------------------------------------------------------
# FCOS target assignment
# -------------------------------------------------------

def _build_targets_single_image(boxes, classes, feat_h, feat_w,
                                 stride, s_min, s_max, device):
    """
    For one image and one FPN level, figure out which spatial locations
    are assigned to which ground truth box.

    The rules:
      1. A location is a candidate for a box if the location's center falls
         INSIDE that box.
      2. Among candidate locations, only keep the ones where the largest
         edge distance is within [s_min, s_max]. This is how different
         sized objects are routed to different FPN levels.
      3. If a location is inside multiple boxes, assign it to the box with
         the smallest area (prefer assigning to smaller, closer objects).

    Returns target tensors of shape [feat_h, feat_w] for this level.
    """
    N = len(boxes)

    # Pixel coordinates of each feature map location's center in image space
    ys = torch.arange(feat_h, device=device).float() * stride + stride / 2.0
    xs = torch.arange(feat_w, device=device).float() * stride + stride / 2.0
    ys_grid, xs_grid = torch.meshgrid(ys, xs, indexing='ij')  # both [H, W]

    # Initialize targets
    cls_target = torch.zeros(NUM_DET_CLASSES, feat_h, feat_w, device=device)
    reg_target = torch.zeros(4, feat_h, feat_w, device=device)
    ctr_target = torch.zeros(1, feat_h, feat_w, device=device)
    pos_mask   = torch.zeros(feat_h, feat_w, dtype=torch.bool, device=device)

    if N == 0:
        return cls_target, reg_target, ctr_target, pos_mask

    # Compute l, t, r, b from every location to every box
    # xs_grid [H, W] -> [H, W, 1], boxes [N, 4]
    xs_g = xs_grid.unsqueeze(-1)   # [H, W, 1]
    ys_g = ys_grid.unsqueeze(-1)   # [H, W, 1]

    x1 = boxes[:, 0]   # [N]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]

    l       = xs_g - x1    # [H, W, N]
    t       = ys_g - y1
    r       = x2 - xs_g
    b       = y2 - ys_g

    # Rule 1: location center must be inside the box
    inside  = (l > 0) & (t > 0) & (r > 0) & (b > 0)   # [H, W, N]

    # Rule 2: scale range check -- max(l,t,r,b) must be in [s_min, s_max]
    ltrb    = torch.stack([l, t, r, b], dim=-1)          # [H, W, N, 4]
    max_d   = ltrb.max(dim=-1).values                     # [H, W, N]
    in_range = (max_d > s_min) & (max_d <= s_max)

    valid   = inside & in_range    # [H, W, N]  True where location can predict this box

    # Rule 3: when multiple boxes are valid for a location, pick smallest area
    areas   = (x2 - x1) * (y2 - y1)   # [N]
    # Set invalid locations to inf so argmin picks valid ones
    cost    = torch.where(valid, areas.unsqueeze(0).unsqueeze(0).expand_as(valid),
                          torch.tensor(float('inf'), device=device))
    best    = cost.argmin(dim=-1)      # [H, W]  best box index per location
    has_pos = valid.any(dim=-1)        # [H, W]  True if location has any valid box

    if not has_pos.any():
        return cls_target, reg_target, ctr_target, pos_mask

    # Vectorized fill using fancy indexing
    pos_h, pos_w = torch.where(has_pos)          # [num_pos] each
    box_idx      = best[pos_h, pos_w]            # [num_pos]

    # Classification target: one-hot per positive location
    cls_target[classes[box_idx], pos_h, pos_w] = 1.0

    # Regression targets (l, t, r, b in image pixels)
    reg_target[0, pos_h, pos_w] = l[pos_h, pos_w, box_idx]
    reg_target[1, pos_h, pos_w] = t[pos_h, pos_w, box_idx]
    reg_target[2, pos_h, pos_w] = r[pos_h, pos_w, box_idx]
    reg_target[3, pos_h, pos_w] = b[pos_h, pos_w, box_idx]

    # Centerness target: sqrt(min(l,r)/max(l,r) * min(t,b)/max(t,b))
    # = 1.0 at box center, near 0 at box edges
    l_p = l[pos_h, pos_w, box_idx]
    t_p = t[pos_h, pos_w, box_idx]
    r_p = r[pos_h, pos_w, box_idx]
    b_p = b[pos_h, pos_w, box_idx]
    ctr = torch.sqrt(
        (torch.min(l_p, r_p) / (torch.max(l_p, r_p) + 1e-7)) *
        (torch.min(t_p, b_p) / (torch.max(t_p, b_p) + 1e-7))
    )
    ctr_target[0, pos_h, pos_w] = ctr
    pos_mask[pos_h, pos_w]      = True

    return cls_target, reg_target, ctr_target, pos_mask


def compute_detection_loss(cls_outs, reg_outs, ctr_outs,
                            boxes_list, classes_list, device):
    """
    Compute FCOS detection losses across all three FPN levels and all images
    in the batch.

    cls_outs   : list of [B, 8, H_i, W_i] (one per FPN level)
    reg_outs   : list of [B, 4, H_i, W_i]
    ctr_outs   : list of [B, 1, H_i, W_i]
    boxes_list : list of B tensors, each [N_i, 4]
    classes_list : list of B tensors, each [N_i]
    """
    total_cls_loss = torch.tensor(0.0, device=device)
    total_reg_loss = torch.tensor(0.0, device=device)
    total_ctr_loss = torch.tensor(0.0, device=device)
    num_levels     = len(DET_STRIDES)
    B              = cls_outs[0].shape[0]

    for lvl in range(num_levels):
        cls_p  = cls_outs[lvl]   # [B, 8, H, W]
        reg_p  = reg_outs[lvl]   # [B, 4, H, W]
        ctr_p  = ctr_outs[lvl]   # [B, 1, H, W]
        stride = DET_STRIDES[lvl]
        s_min, s_max = DET_SCALE_RANGES[lvl]
        _, _, feat_h, feat_w = cls_p.shape

        # Build targets for every image in the batch
        cls_tgts = []
        reg_tgts = []
        ctr_tgts = []
        pos_masks = []

        for b in range(B):
            boxes   = boxes_list[b].to(device)      # [N, 4]
            classes = classes_list[b].to(device)    # [N]
            c_t, r_t, ctr_t, pm = _build_targets_single_image(
                boxes, classes, feat_h, feat_w,
                stride, s_min, s_max, device
            )
            cls_tgts.append(c_t)
            reg_tgts.append(r_t)
            ctr_tgts.append(ctr_t)
            pos_masks.append(pm)

        cls_tgt  = torch.stack(cls_tgts,  dim=0)   # [B, 8, H, W]
        reg_tgt  = torch.stack(reg_tgts,  dim=0)   # [B, 4, H, W]
        ctr_tgt  = torch.stack(ctr_tgts,  dim=0)   # [B, 1, H, W]
        pos_mask = torch.stack(pos_masks, dim=0)   # [B, H, W]

        # --- Classification loss (focal loss on all locations) ---
        total_cls_loss = total_cls_loss + focal_loss(cls_p, cls_tgt)

        # --- Regression + centerness loss (positive locations only) ---
        num_pos = pos_mask.sum()
        if num_pos > 0:
            # Decode predicted boxes from (l,t,r,b) -> (x1,y1,x2,y2) for GIoU
            ys = torch.arange(feat_h, device=device).float() * stride + stride / 2
            xs = torch.arange(feat_w, device=device).float() * stride + stride / 2
            ys_g, xs_g = torch.meshgrid(ys, xs, indexing='ij')
            # xs_g, ys_g: [H, W] -> broadcast with [B, 1, H, W] needed

            # Get positive location indices across the batch
            b_idx, h_idx, w_idx = torch.where(pos_mask)   # each [num_pos_total]

            cx = xs_g[h_idx, w_idx]    # [num_pos_total]
            cy = ys_g[h_idx, w_idx]

            # Predicted box in image space
            l_p = reg_p[b_idx, 0, h_idx, w_idx]
            t_p = reg_p[b_idx, 1, h_idx, w_idx]
            r_p = reg_p[b_idx, 2, h_idx, w_idx]
            b_p = reg_p[b_idx, 3, h_idx, w_idx]
            pred_boxes = torch.stack([cx - l_p, cy - t_p, cx + r_p, cy + b_p], dim=1)

            # Target box in image space
            l_t = reg_tgt[b_idx, 0, h_idx, w_idx]
            t_t = reg_tgt[b_idx, 1, h_idx, w_idx]
            r_t = reg_tgt[b_idx, 2, h_idx, w_idx]
            b_t = reg_tgt[b_idx, 3, h_idx, w_idx]
            tgt_boxes = torch.stack([cx - l_t, cy - t_t, cx + r_t, cy + b_t], dim=1)

            total_reg_loss = total_reg_loss + giou_loss(pred_boxes, tgt_boxes)

            # Centerness loss (binary cross-entropy on positive locations only)
            ctr_pred = ctr_p[b_idx, 0, h_idx, w_idx]
            ctr_targ = ctr_tgt[b_idx, 0, h_idx, w_idx]
            total_ctr_loss = total_ctr_loss + F.binary_cross_entropy_with_logits(
                ctr_pred, ctr_targ
            )

    # Average over number of levels
    total_cls_loss = total_cls_loss / num_levels
    total_reg_loss = total_reg_loss / num_levels
    total_ctr_loss = total_ctr_loss / num_levels

    return total_cls_loss + total_reg_loss + total_ctr_loss


# -------------------------------------------------------
# Kendall multi-task loss weighting (new in Step 4)
# -------------------------------------------------------

class KendallLoss(nn.Module):
    """
    Automatically learns the weight for each task's loss.

    Instead of manually picking: total = 0.5 * seg_loss + 0.5 * det_loss,
    we learn two numbers (one per task) that represent the uncertainty of
    each task. The math (from Kendall et al. 2018) works out so that tasks
    where the model is more uncertain get lower weight automatically, and
    the learned uncertainty values are interpretable.

    In practice, early in training the detection loss will be high (new head)
    so the model learns to weight it lower until the head stabilizes.
    """

    def __init__(self, n_tasks=2):
        super().__init__()
        # log_var[i] = log(sigma_i^2). Start at 0 = sigma = 1 = equal weighting.
        self.log_var = nn.Parameter(torch.zeros(n_tasks))

    def forward(self, losses):
        """
        losses : list of scalar tensors, one per task.
        Returns: single scalar total loss.
        """
        total = torch.tensor(0.0, device=self.log_var.device)
        for i, loss in enumerate(losses):
            # Equivalent to: loss / (2*sigma^2) + log(sigma)
            precision = torch.exp(-self.log_var[i])
            total     = total + precision * loss + 0.5 * self.log_var[i]
        return total