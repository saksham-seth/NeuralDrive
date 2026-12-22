import os
import numpy as np
from PIL import Image

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.neuraldrive import NeuralDrive
from data.cityscapes    import CityscapesDataset
from data.transforms    import TrainTransform, ValTransform, TrainTransformDet, ValTransformDet
from data.class_info    import CLASS_COLORS
from training.losses    import seg_loss, compute_detection_loss, KendallLoss


# -------------------------------------------------------
# Visualization helpers
# -------------------------------------------------------

def _unnormalize(img_tensor):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    img  = (img_tensor.cpu() * std + mean).permute(1, 2, 0).numpy()
    return (img * 255).clip(0, 255).astype(np.uint8)

def _seg_to_color(label_np):
    colored = np.zeros((*label_np.shape, 3), dtype=np.uint8)
    for cid, color in enumerate(CLASS_COLORS):
        colored[label_np == cid] = color
    return colored

def save_sample_predictions(model, val_dataset, device, epoch, viz_dir):
    model.eval()
    os.makedirs(viz_dir, exist_ok=True)
    indices = [i for i in (0, 100, 300) if i < len(val_dataset)]
    rows    = []

    for idx in indices:
        # val_dataset may return 2 or 4 items depending on with_detections
        sample = val_dataset[idx]
        img    = sample[0]
        label  = sample[1]

        with torch.no_grad():
            out  = model(img.unsqueeze(0).to(device))
        pred = out['seg'].squeeze(0).argmax(dim=0).cpu().numpy()

        border   = np.full((img.shape[1], 3, 3), 255, dtype=np.uint8)
        row      = np.hstack([_unnormalize(img), border,
                               _seg_to_color(label.numpy()), border,
                               _seg_to_color(pred)])
        rows.append(row)

    h_border = np.full((3, rows[0].shape[1], 3), 255, dtype=np.uint8)
    grid     = np.vstack([part for row in rows for part in (row, h_border)][:-1])
    path     = os.path.join(viz_dir, f"epoch_{epoch:03d}.png")
    Image.fromarray(grid).save(path)
    return path


def get_device():
    if torch.backends.mps.is_available(): return torch.device("mps")
    if torch.cuda.is_available():         return torch.device("cuda")
    return torch.device("cpu")


# -------------------------------------------------------
# Collate function for detection batches
# -------------------------------------------------------

def det_collate_fn(batch):
    """
    Standard DataLoader stacking fails for detection because each image has a
    different number of boxes. This collate keeps boxes as a list of tensors
    instead of trying to stack them into one tensor.
    """
    imgs        = torch.stack([b[0] for b in batch])
    seg_labels  = torch.stack([b[1] for b in batch])
    boxes       = [b[2] for b in batch]    # list of [N_i, 4], N_i varies
    det_classes = [b[3] for b in batch]    # list of [N_i]
    return imgs, seg_labels, boxes, det_classes


# -------------------------------------------------------
# Main training function
# -------------------------------------------------------

def train(config):
    device = get_device()
    print(f"Device: {device}")
    os.makedirs(config.checkpoint_dir, exist_ok=True)
    os.makedirs(config.viz_dir, exist_ok=True)

    use_detection = getattr(config, 'use_detection', False)
    print(f"Detection: {'ON' if use_detection else 'OFF'}")

    # --- Datasets ---
    if use_detection:
        train_transform = TrainTransformDet(crop_size=(config.input_height, config.input_width))
        val_transform   = ValTransformDet(size=(config.input_height, config.input_width))
    else:
        train_transform = TrainTransform(crop_size=(config.input_height, config.input_width))
        val_transform   = ValTransform(size=(config.input_height, config.input_width))

    train_dataset = CityscapesDataset(
        config.cityscapes_root, split='train',
        transform=train_transform, with_detections=use_detection
    )
    val_dataset = CityscapesDataset(
        config.cityscapes_root, split='val',
        transform=val_transform, with_detections=use_detection
    )

    collate = det_collate_fn if use_detection else None

    train_loader = DataLoader(
        train_dataset, batch_size=config.batch_size,
        shuffle=True, num_workers=config.num_workers,
        pin_memory=False, drop_last=True, collate_fn=collate
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config.batch_size,
        shuffle=False, num_workers=config.num_workers,
        pin_memory=False, collate_fn=collate
    )

    # --- Model ---
    model = NeuralDrive(dropout_p=config.dropout_p).to(device)

    # Start from the segmentation stage, if given (strict=False allows the new
    # det_head keys to be missing -- they start from random initialization)
    seg_ckpt = getattr(config, 'seg_checkpoint', None)
    if seg_ckpt and os.path.exists(seg_ckpt):
        ckpt = torch.load(seg_ckpt, map_location='cpu', weights_only=False)
        missing, unexpected = model.load_state_dict(
            ckpt['model_state_dict'], strict=False
        )
        print(f"Loaded checkpoint: {seg_ckpt}")
        if missing:
            print(f"  New keys (randomly initialized): {missing}")
    else:
        print("No checkpoint provided, training from scratch.")

    # --- Kendall loss (only needed for joint training) ---
    kendall = KendallLoss(n_tasks=2).to(device) if use_detection else None

    # --- Optimizer ---
    param_groups = [
        {'params': model.backbone.parameters(), 'lr': config.backbone_lr},
        {'params': model.seg_head.parameters(), 'lr': config.head_lr},
    ]
    if use_detection:
        param_groups.append({'params': model.det_head.parameters(), 'lr': config.head_lr})
        param_groups.append({'params': kendall.parameters(),         'lr': config.head_lr})

    optimizer = torch.optim.AdamW(param_groups, weight_decay=config.weight_decay)

    steps_per_epoch = len(train_loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.epochs * steps_per_epoch, eta_min=1e-6
    )

    # --- Sanity check ---
    print("Running sanity check...")
    model.eval()
    sample = next(iter(val_loader))
    imgs_s = sample[0].to(device)
    with torch.no_grad():
        out_s = model(imgs_s)
    print(f"  seg output: {list(out_s['seg'].shape)}")
    if use_detection:
        print(f"  det_cls[0]: {list(out_s['det_cls'][0].shape)}")
    print("Sanity check passed.")

    # --- Training loop ---
    best_miou = 0.0

    for epoch in range(1, config.epochs + 1):
        model.train()
        if use_detection and kendall is not None:
            kendall.train()
        epoch_loss = 0.0
        n_batches  = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{config.epochs}", leave=False)

        for batch in pbar:
            if use_detection:
                imgs, seg_labels, boxes_list, classes_list = batch
            else:
                imgs, seg_labels = batch
                boxes_list = classes_list = None

            imgs       = imgs.to(device)
            seg_labels = seg_labels.to(device)

            optimizer.zero_grad()
            out = model(imgs)

            loss_seg = seg_loss(out['seg'], seg_labels)

            if use_detection and boxes_list is not None:
                loss_det = compute_detection_loss(
                    out['det_cls'], out['det_reg'], out['det_ctr'],
                    boxes_list, classes_list, device
                )
                total = kendall([loss_seg, loss_det])
            else:
                total = loss_seg

            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            scheduler.step()

            epoch_loss += total.item()
            n_batches  += 1

            log_str = f"loss={total.item():.3f}"
            if use_detection and boxes_list is not None:
                log_str += f" seg={loss_seg.item():.3f} det={loss_det.item():.3f}"
            pbar.set_postfix_str(log_str)

        avg_loss   = epoch_loss / n_batches
        current_lr = scheduler.get_last_lr()[0]

        if epoch % config.val_every == 0 or epoch == config.epochs:
            # Segmentation mIoU on val
            model.eval()
            from training.metrics import compute_miou
            all_preds, all_labels = [], []

            with torch.no_grad():
                for vbatch in val_loader:
                    vimgs = vbatch[0].to(device)
                    vlbls = vbatch[1]
                    vout  = model(vimgs)
                    all_preds.append(vout['seg'].cpu())
                    all_labels.append(vlbls)

            miou, per_class = compute_miou(
                torch.cat(all_preds), torch.cat(all_labels)
            )
            key = ['road', 'car', 'person', 'sky']
            kstr = "  ".join(
                f"{c}={per_class[c]:.3f}" for c in key if per_class[c] is not None
            )
            print(f"Epoch {epoch:3d} | loss={avg_loss:.4f} | mIoU={miou:.4f} | {kstr}")

            if miou > best_miou:
                best_miou = miou
                best_path = os.path.join(config.checkpoint_dir, "best_model.pt")
                torch.save({'epoch': epoch,
                            'model_state_dict': model.state_dict(),
                            'miou': miou, 'config': config}, best_path)
                print(f"  -> New best mIoU {miou:.4f}, saved to {best_path}")

            viz = save_sample_predictions(model, val_dataset, device, epoch, config.viz_dir)
            print(f"  -> Predictions: {viz}")

        else:
            print(f"Epoch {epoch:3d} | loss={avg_loss:.4f} | lr={current_lr:.2e}")

    print(f"\nDone. Best mIoU: {best_miou:.4f}")
