"""
Analyse the demo's sample clips and save what its page plays
(demo/precomputed/<name>.mp4, .json and a .jpg thumbnail).

    python scripts/precompute_demos.py --force            # after any pipeline change, ~2 min
    python scripts/precompute_demos.py --dashboard out/   # the 2x2 dashboard videos instead
"""
import argparse
import json
import os
import subprocess
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from inference.engine import DriveEngine
from inference.video import process_video, source_size, write_video
from visualization.web import ClipPacker, clip_info, write_clip_video

CLIPS = {'vid1': 2.0, 'vid2': 6.0, 'vid3': 9.0}       # name -> time of the thumbnail, s
# Horizontal field of view, where it is known. vid1 is a motorway in the UK, where the lane
# markings repeat every 9 m: they put it at 58-61 degrees. The others run on the 90 degree guess.
# vid2's markings (US, 40 ft) agree with its distances to within 5%; vid3 has none.
VIEW = {'vid1': 60.0}
OUT = 'demo/precomputed'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--force', action='store_true', help='overwrite existing results')
    ap.add_argument('--clips', nargs='+', default=list(CLIPS), choices=list(CLIPS))
    ap.add_argument('--dashboard', metavar='DIR', help='write 2x2 dashboard videos to this folder instead')
    args = ap.parse_args()

    engine = DriveEngine()
    os.makedirs(args.dashboard or OUT, exist_ok=True)
    for name in args.clips:
        clip = f'demo/sample_clips/{name}.mp4'
        base = os.path.join(args.dashboard or OUT, name)
        if os.path.exists(base + '.mp4') and not args.force:
            print(f'{base}.mp4 exists, skipped (use --force)')
            continue
        engine.set_hfov(VIEW.get(name))
        results, fps, stride = process_video(clip, engine)
        if args.dashboard:
            write_video(clip, results, stride, base + '.mp4')
            continue
        write_clip_video(clip, results, stride, base + '.mp4')
        packer = ClipPacker()
        data = clip_info(fps, stride, engine.hfov_deg, engine.fov_known, source_size(clip))
        data['frames'] = [packer.pack(r) for r in results]
        with open(base + '.json', 'w') as f:
            json.dump(data, f, separators=(',', ':'))
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-ss', str(CLIPS[name]), '-i', base + '.mp4',
                        '-frames:v', '1', '-vf', 'crop=1536:768:0:0,scale=960:480', '-q:v', '6', base + '.jpg'],
                       check=True)
        print(f'{base}: {len(results)} frames, {os.path.getsize(base + ".mp4") / 1e6:.1f} MB video, '
              f'{os.path.getsize(base + ".json") / 1e3:.0f} KB data')


if __name__ == '__main__':
    main()
