"""
Assemble a Hugging Face Space for the Gradio demo in a separate folder.

    python scripts/build_space.py --out ../neuraldrive-space

The repository itself can't be pushed to a Space as it is: its git history
holds files over 10 MB as plain objects (the sample clips, the custom
checkpoint), which the Hub refuses outside LFS. This copies only what the demo
runs on, taken from `git ls-files` so nothing git-ignored (datasets, results
in progress) can leak in, and adds the Space's own README (its YAML header
configures the Space), requirements.txt and packages.txt.

Then, with your own Hugging Face account (create the Space first, SDK Gradio,
or let the upload create it):

    hf upload <your-user>/neuraldrive ../neuraldrive-space . --repo-type space

The upload stores the videos through the Hub's large-file storage by itself.
The demo needs no checkpoint: D-FINE, SegFormer and MiDaS download from the
Hugging Face Hub and GitHub (torch.hub) when the Space starts.
"""
import argparse
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Python packages the demo imports, plus the data files they read
PACKAGES = ('data', 'inference', 'models', 'visualization', 'platform/api')
EXTRA = ('demo/app.py', 'LICENSE', 'models/range_intervals.json')
MEDIA = ('demo/sample_clips/', 'demo/precomputed/')

# Gradio comes from the SDK version in the README header, not from here
REQUIREMENTS = """\
torch>=2.4
torchvision>=0.19
timm>=1.0,<2
transformers>=5.0,<6
huggingface-hub>=1.0
numpy>=1.26
opencv-python-headless>=4.9
pillow>=10.0
matplotlib>=3.8
tqdm>=4.66
pandas>=2.2
sqlalchemy>=2.0.30
"""

README = """\
---
title: NeuralDrive
emoji: 🚗
colorFrom: blue
colorTo: red
sdk: gradio
sdk_version: {gradio}
python_version: "3.11"
app_file: demo/app.py
pinned: false
license: mit
short_description: Forward-collision warning from any dashcam video
---

# NeuralDrive

Forward-collision warning from a single dashcam: D-FINE detections, distance from the
ground-plane geometry, ByteTrack-style tracking with Kalman filters, and time to collision
from two cues that must agree. The three sample clips play instantly (pre-computed). An
upload is analysed live at 10 Hz: on a CPU the first 6 s (60 frames, several minutes on the
free hardware; the Space variable `NEURALDRIVE_MAX_FRAMES` changes it), on a GPU up to 15 s.

Code, evaluation (Cityscapes, KITTI, KITTI tracking) and limitations:
https://github.com/saksham-seth/NeuralDrive
"""


def tracked_files():
    out = subprocess.run(['git', 'ls-files', '-z'], cwd=ROOT, check=True, capture_output=True)
    return [p for p in out.stdout.decode().split('\0') if p]


def wanted(path):
    if path in EXTRA or path.startswith(MEDIA):
        return True
    return path.endswith('.py') and any(path.startswith(p + '/') for p in PACKAGES)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True, help='folder to write the Space into (created; must be empty)')
    ap.add_argument('--gradio', default=None,
                    help='Gradio version for the README header (default: the installed one)')
    args = ap.parse_args()

    out = os.path.abspath(args.out)
    if os.path.commonpath([out, ROOT]) == ROOT:
        sys.exit('--out must be outside the repository')
    if os.path.exists(out) and os.listdir(out):
        sys.exit(f'{out} is not empty')
    gradio = args.gradio
    if gradio is None:
        try:
            import gradio as gr
            gradio = gr.__version__
        except ImportError:
            sys.exit('gradio is not installed here: pass --gradio <version>')

    files = [p for p in tracked_files() if wanted(p)]
    missing = [p for p in EXTRA if p not in files]
    if missing:
        sys.exit(f'not tracked by git: {missing}')
    size = 0
    for p in files:
        dst = os.path.join(out, p)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(os.path.join(ROOT, p), dst)
        size += os.path.getsize(dst)
    with open(os.path.join(out, 'README.md'), 'w') as f:
        f.write(README.format(gradio=gradio))
    with open(os.path.join(out, 'requirements.txt'), 'w') as f:
        f.write(REQUIREMENTS)
    with open(os.path.join(out, 'packages.txt'), 'w') as f:
        f.write('ffmpeg\n')                     # write_video re-encodes to H.264
    print(f'{len(files)} files, {size / 1e6:.0f} MB -> {out}')
    print(f'next: hf upload <your-user>/neuraldrive {out} . --repo-type space')


if __name__ == '__main__':
    main()
