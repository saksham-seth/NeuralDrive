import argparse, os, sys
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from inference.engine       import DriveEngine
from inference.video        import process_video, write_video_smooth
from visualization.composer import compose_video

CHECKPOINT    = 'checkpoints/best_model.pt'
SAMPLE_CLIPS  = [
    'demo/sample_clips/vid1.mp4',
    'demo/sample_clips/vid2.mp4',
    'demo/sample_clips/vid3.mp4',
]
OUTPUT_DIR    = 'demo/precomputed'

_ap = argparse.ArgumentParser(description='Render the demo clips through the full pipeline.')
_ap.add_argument('--force', action='store_true',
                 help='overwrite existing outputs (needed after any pipeline change)')
ARGS = _ap.parse_args()
os.makedirs(OUTPUT_DIR, exist_ok=True)

DEVICE = ('mps'  if torch.backends.mps.is_available() else
           'cuda' if torch.cuda.is_available()         else 'cpu')

print(f'Loading engine on {DEVICE}...')
engine = DriveEngine(checkpoint_path=CHECKPOINT, device=torch.device(DEVICE))

for clip_path in SAMPLE_CLIPS:
    if not os.path.exists(clip_path):
        print(f'SKIP (not found): {clip_path}')
        continue

    name       = os.path.splitext(os.path.basename(clip_path))[0]
    out_path   = os.path.join(OUTPUT_DIR, f'{name}_output.mp4')

    if os.path.exists(out_path) and not ARGS.force:
        print(f'Already exists, skipping (use --force): {out_path}')
        continue

    print(f'\nProcessing: {clip_path}')
    results, src_fps, stride = process_video(clip_path, engine, max_frames=80)
    rendered = compose_video(results)
    write_video_smooth(rendered['combined'], src_fps, stride, out_path)
    print(f'Saved: {out_path}')

print('\nDone. All sample clips pre-computed.')
print('Run python demo/app.py — sample clips now load instantly.')