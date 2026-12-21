"""
A silent ~60 s showcase video: title, the three pre-computed demo clips with
captions, the pipeline figure, the measured numbers and the TTC chart.

    python scripts/make_showcase_video.py            # -> debug_outputs/showcase.mp4

Reads demo/precomputed/*.mp4 and docs/assets/ttc_kitti.png, so regenerate those
first (scripts/precompute_demos.py, scripts/make_ttc_figure.py).
The numbers on the cards are copied from the README; update both together.
Needs ffmpeg (H.264).
"""
import argparse
import os
import subprocess
import sys
import tempfile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W, H, FPS = 1280, 720, 30
BAR = 72                                  # caption bar under the dashboard
BG, INK, MUTED, ACCENT = (13, 15, 23), (235, 238, 245), (150, 158, 178), (167, 139, 250)
WARN = (239, 83, 80)

FONT_PATHS = ['/System/Library/Fonts/HelveticaNeue.ttc', '/System/Library/Fonts/Helvetica.ttc',
              '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf']


def font(size, bold=False):
    for p in FONT_PATHS:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size, index=1 if bold and p.endswith('.ttc') else 0)
            except OSError:
                continue
    return ImageFont.load_default()


def card(lines, image=None, image_box=None):
    """A still: lines = [(text, size, colour, bold, y)]; optional image fitted into image_box."""
    im = Image.new('RGB', (W, H), BG)
    if image is not None:
        x0, y0, x1, y1 = image_box
        pic = Image.open(image).convert('RGB')
        pic.thumbnail((x1 - x0, y1 - y0), Image.LANCZOS)
        im.paste(pic, (x0 + (x1 - x0 - pic.width) // 2, y0 + (y1 - y0 - pic.height) // 2))
    d = ImageDraw.Draw(im)
    for text, size, colour, bold, y in lines:
        f = font(size, bold)
        w = d.textlength(text, font=f)
        d.text(((W - w) / 2, y), text, font=f, fill=colour)
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


FLOW = [('Detect', 'D-FINE-M, zero-shot'),
        ('Distance', 'box bottom on the\nroad plane; camera\nself-calibrated'),
        ('Track', 'Kalman filters on\nrange and box scale'),
        ('Time to collision', 'range rate and box\nexpansion must agree'),
        ('Warn', 'object in the lane,\nTTC <= 2.5 s')]


def flow_card():
    """The pipeline as five boxes left to right (the README figure is too tall to read here)."""
    im = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(im)
    f_t, f_b, f_h = font(34, True), font(18), font(22, True)
    title = 'How it works'
    d.text(((W - d.textlength(title, font=f_t)) / 2, 120), title, font=f_t, fill=INK)
    bw, gap, top, bh = 222, 26, 260, 170
    x = (W - (len(FLOW) * bw + (len(FLOW) - 1) * gap)) // 2
    for i, (head, body) in enumerate(FLOW):
        last = i == len(FLOW) - 1
        d.rounded_rectangle((x, top, x + bw, top + bh), 14, fill=(28, 32, 46),
                            outline=WARN if last else ACCENT, width=3 if last else 2)
        d.text((x + 16, top + 18), head, font=f_h, fill=INK)
        d.multiline_text((x + 16, top + 62), body, font=f_b, fill=MUTED, spacing=6)
        if not last:
            ax = x + bw + 6
            d.line((ax, top + bh / 2, ax + gap - 12, top + bh / 2), fill=MUTED, width=3)
            d.polygon([(ax + gap - 12, top + bh / 2 - 7), (ax + gap - 4, top + bh / 2),
                       (ax + gap - 12, top + bh / 2 + 7)], fill=MUTED)
        x += bw + gap
    note = 'Segmentation and depth are shown, not used for distance. Time to collision needs no FOV.'
    d.text(((W - d.textlength(note, font=f_b)) / 2, top + bh + 70), note, font=f_b, fill=MUTED)
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


def caption_bar(text, sub=None):
    im = Image.new('RGB', (W, BAR), BG)
    d = ImageDraw.Draw(im)
    f = font(26, True)
    d.text((64, 10 if sub else 22), text, font=f, fill=INK)
    if sub:
        d.text((64, 42), sub, font=font(18), fill=MUTED)
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


def clip_frames(path, caption, sub=None):
    """The dashboard, scaled into the frame above a caption bar, resampled to FPS."""
    cap = cv2.VideoCapture(path)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    if not frames:
        sys.exit(f'cannot read {path}')
    bar = caption_bar(caption, sub)
    dw, dh = (H - BAR) * 16 // 9, H - BAR
    x0 = (W - dw) // 2
    n_out = int(len(frames) / src_fps * FPS)
    for k in range(n_out):
        f = frames[min(len(frames) - 1, int(k * src_fps / FPS))]
        canvas = np.full((H, W, 3), BG[::-1], np.uint8)
        canvas[:dh, x0:x0 + dw] = cv2.resize(f, (dw, dh), interpolation=cv2.INTER_AREA)
        canvas[dh:] = bar
        yield canvas


def still(img, seconds):
    for _ in range(int(seconds * FPS)):
        yield img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=os.path.join(ROOT, 'debug_outputs', 'showcase.mp4'))
    args = ap.parse_args()
    pre = lambda name: os.path.join(ROOT, 'demo', 'precomputed', f'{name}_output.mp4')
    asset = lambda name: os.path.join(ROOT, 'docs', 'assets', name)

    title = card([
        ('NeuralDrive', 72, ACCENT, True, 230),
        ('Forward-collision warning from any dashcam', 36, INK, False, 330),
        ('one camera, no calibration: detection, tracking, metric distance, time to collision', 22, MUTED,
         False, 400),
    ])
    how = flow_card()
    results = card([
        ('Measured on public benchmarks', 34, INK, True, 70),
        ('Distance, KITTI (13,749 vehicles): 4.4% / 5.8% / 8.2% / 15.2% median error', 24, INK, False, 165),
        ('at 0-10 / 10-20 / 20-40 / 40+ m, camera self-calibrated from car boxes', 20, MUTED, False, 200),
        ('90% distance intervals: 90.9% coverage on unseen cities, 95.9% on unseen drives', 24, INK, False,
         265),
        ('Time to collision, KITTI tracking: 9% / 12% / 17% median error at 0-2 / 2-4 / 4-8 s', 24, INK,
         False, 330),
        ('needs no camera calibration: range and closing speed scale together', 20, MUTED, False, 365),
        ('Warning: 23 of 26 ground-truth episodes, 5 false warnings in 13.3 minutes', 24, INK, False, 430),
        ('with labelled boxes; 11 false with detector-like box noise', 20, MUTED, False, 465),
        ('Detector (D-FINE-M, zero-shot): 31.4 AP on Cityscapes val', 24, INK, False, 530),
    ])
    ttc = card([('Time to collision: estimated vs true (KITTI tracking)', 30, INK, True, 40)],
               asset('ttc_kitti.png'), (40, 100, W - 40, H - 30))
    end = card([
        ('NeuralDrive', 56, ACCENT, True, 250),
        ('github.com/saksham-seth/NeuralDrive', 30, INK, False, 340),
        ('code, evaluation scripts and limitations in the README', 22, MUTED, False, 400),
    ])

    segments = [
        still(title, 3.5),
        clip_frames(pre('vid2'), 'Highway: closing on a slower car',
                    'caution, then a warning at time to collision 2.5 s (red border)'),
        still(how, 5),
        clip_frames(pre('vid3'), 'Suburban street: parked cars on both sides, a queue ahead',
                    'every object tracked with its distance; no warning as the car slows behind the queue'),
        clip_frames(pre('vid1'), 'Highway at 4K, dense traffic',
                    'distance under each vehicle; the lead car in green'),
        still(results, 8),
        still(ttc, 5),
        still(end, 3.5),
    ]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(suffix='.mp4', delete=False).name
    vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*'mp4v'), FPS, (W, H))
    n = 0
    for seg in segments:
        for f in seg:
            vw.write(f)
            n += 1
    vw.release()
    subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', tmp, '-c:v', 'libx264', '-crf', '22', '-preset', 'slow',
                    '-pix_fmt', 'yuv420p', '-movflags', '+faststart', args.out], check=True)
    os.remove(tmp)
    print(f'{n / FPS:.1f} s, {os.path.getsize(args.out) / 1e6:.1f} MB -> {args.out}')


if __name__ == '__main__':
    main()
