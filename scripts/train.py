import os
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training.config  import Config
from training.trainer import train


if __name__ == "__main__":
    config = Config(
        cityscapes_root = "data/cityscapes",
        use_detection   = True,                        # <-- Step 4 switch
        seg_checkpoint  = "checkpoints/best_model.pt", # <-- from Step 3
        epochs          = 40,
        batch_size      = 4,
        num_workers     = 2,
    )

    print("Config:")
    print(f"  Detection:  {config.use_detection}")
    print(f"  Checkpoint: {config.seg_checkpoint}")
    print(f"  Epochs:     {config.epochs}")
    print()

    train(config)