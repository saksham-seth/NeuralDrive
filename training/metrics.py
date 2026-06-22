import torch
from data.class_info import NUM_CLASSES, IGNORE_INDEX, CLASS_NAMES


def compute_miou(pred_logits, targets):
    """
    pred_logits : [B, 19, H, W]
    targets     : [B, H, W]

    Returns: (mean_iou as float, dict of per-class IoU values)
    """
    preds = pred_logits.argmax(dim=1)  # [B, H, W] -- class with highest score

    # Flatten to 1D for easy processing
    preds   = preds.cpu().view(-1)
    targets = targets.cpu().view(-1)

    # Remove the ignore pixels
    valid   = targets != IGNORE_INDEX
    preds   = preds[valid]
    targets = targets[valid]

    # Build confusion matrix using bincount (fast, no Python loop over pixels)
    # Encode each (true_class, pred_class) pair as a single integer:
    # index = true_class * NUM_CLASSES + pred_class
    inds = NUM_CLASSES * targets.long() + preds.long()
    conf = torch.bincount(inds, minlength=NUM_CLASSES * NUM_CLASSES)
    conf = conf.reshape(NUM_CLASSES, NUM_CLASSES)
    # conf[i, j] = number of pixels that are class i but predicted as class j
    # conf[i, i] = number of pixels correctly predicted as class i (true positives)

    # Compute IoU per class
    ious = {}
    valid_ious = []

    for c in range(NUM_CLASSES):
        tp = conf[c, c].item()                        # true positives
        fp = conf[:, c].sum().item() - tp             # false positives (other classes predicted as c)
        fn = conf[c, :].sum().item() - tp             # false negatives (class c predicted as other)
        denom = tp + fp + fn

        if denom > 0:
            iou = tp / denom
            ious[CLASS_NAMES[c]] = round(iou, 4)
            valid_ious.append(iou)
        else:
            ious[CLASS_NAMES[c]] = None  # class not present in this batch

    mean_iou = sum(valid_ious) / len(valid_ious) if valid_ious else 0.0
    return mean_iou, ious