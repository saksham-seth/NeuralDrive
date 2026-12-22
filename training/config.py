from dataclasses import dataclass


@dataclass
class Config:
    # Data
    cityscapes_root: str  = "data/cityscapes"
    input_height:    int  = 256
    input_width:     int  = 512
    batch_size:      int  = 4
    num_workers:     int  = 2

    # Model
    num_seg_classes: int   = 19
    dropout_p:       float = 0.1
    use_detection:   bool  = False         # joint segmentation and detection
    seg_checkpoint:  str | None = None     # backbone and segmentation head to start from

    # Learning rates
    backbone_lr:     float = 5e-5
    head_lr:         float = 5e-4
    weight_decay:    float = 1e-4

    # Schedule
    epochs:          int   = 40
    val_every:       int   = 5

    # Output
    checkpoint_dir:  str   = "training_runs"
    viz_dir:         str   = "training_runs/predictions"
