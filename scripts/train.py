"""
Train the custom network on Cityscapes, in two stages:

    python scripts/train.py --stage seg          # segmentation
    python scripts/train.py --stage joint        # segmentation + detection, starting from the first stage

Each stage saves its best model and sample predictions in training_runs/<stage>/;
checkpoints/best_model.pt, the published one, is left alone.
"""
import argparse
import os
import sys

os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training.config import Config
from training.trainer import train


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--stage', required=True, choices=('seg', 'joint'))
    p.add_argument('--root', default='data/cityscapes')
    p.add_argument('--start-from', help='checkpoint to start from (joint: the seg stage by default)')
    p.add_argument('--epochs', type=int, default=Config.epochs)
    p.add_argument('--batch-size', type=int, default=Config.batch_size)
    p.add_argument('--out', help='default: training_runs/<stage>')
    args = p.parse_args(argv)
    args.out = args.out or f'training_runs/{args.stage}'
    if args.stage == 'joint' and not args.start_from:
        args.start_from = 'training_runs/seg/best_model.pt'
    for path in filter(None, [args.root, args.start_from]):
        if not os.path.exists(path):
            p.error(f'{path} not found')
    return args


if __name__ == '__main__':
    args = parse_args()
    train(Config(cityscapes_root=args.root, use_detection=args.stage == 'joint', seg_checkpoint=args.start_from,
                 epochs=args.epochs, batch_size=args.batch_size, checkpoint_dir=args.out,
                 viz_dir=os.path.join(args.out, 'predictions')))
