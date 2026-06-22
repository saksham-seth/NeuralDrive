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

    # Step 4: turn this on to enable joint detection training
    use_detection:   bool  = False

    # Step 4: path to the best_model.pt saved in Step 3.
    # When provided, loads backbone + seg head weights before training starts.
    seg_checkpoint:  str   = "checkpoints/best_model.pt"

    # Learning rates
    backbone_lr:     float = 5e-5
    head_lr:         float = 5e-4
    weight_decay:    float = 1e-4

    # Training schedule
    epochs:          int   = 40   # Step 4 is fine-tuning, so fewer epochs needed

    # Logging
    val_every:       int   = 5
    save_every:      int   = 10
    checkpoint_dir:  str   = "checkpoints"
    viz_dir:         str   = "training_viz"