"""
Assemble a Hugging Face Space for the Gradio demo in a separate folder.

    python scripts/build_space.py --out ../neuraldrive-space

The repository itself can't be pushed to a Space as it is: its git history
holds files over 10 MB as plain objects (the sample clips, the custom
checkpoint), which the Hub refuses outside LFS. This copies only what the demo
runs on, taken from `git ls-files` so nothing git-ignored (datasets, results
in progress) can leak in, and adds the Space's own README (its YAML header
configures the Space), requirements.txt and packages.txt.

Then, with your own Hugging Face account. A free account hosts Gradio Spaces
only on ZeroGPU hardware (zero-a10g), and has to be older than 30 days:

    hf auth login
    hf repos create neuraldrive --type space --space-sdk gradio --flavor zero-a10g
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
PACKAGES = ('data', 'inference', 'models', 'visualization')
EXTRA = ('demo/app.py', 'LICENSE', 'models/range_intervals.json')
MEDIA = ('demo/sample_clips/', 'demo/precomputed/')

# The versions the demo was tested with. Gradio comes from the SDK version in
# the README header, and the version of `spaces` from the platform.
REQUIREMENTS = """\
torch==2.13.0
torchvision==0.28.0
timm==1.0.28
transformers==5.14.1
huggingface-hub==1.24.0
numpy==2.4.6
opencv-python-headless==5.0.0.93
pillow==12.3.0
matplotlib==3.11.1
tqdm==4.69.0
spaces
"""

README = """\
---
title: NeuralDrive
emoji: 🚗
colorFrom: gray
colorTo: blue
sdk: gradio
sdk_version: {gradio}
python_version: "3.12"
app_file: demo/app.py
suggested_hardware: zero-a10g
pinned: false
license: mit
short_description: Collision warning from a single dashcam
preload_from_hub:
  - ustc-community/dfine-medium-obj2coco
  - nvidia/segformer-b2-finetuned-cityscapes-1024-1024
---

# NeuralDrive

Collision warning from a single dashcam. It detects and tracks vehicles and people, estimates their
distance from the geometry of the road, and warns when the time to collision gets short.

The three samples were analysed in advance and show at once. An uploaded clip is analysed live, up
to its first 15 s.

Code, method, evaluation and limitations: https://github.com/saksham-seth/NeuralDrive

The code is under the MIT license. The segmentation model (SegFormer) has a non-commercial license
from NVIDIA.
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
