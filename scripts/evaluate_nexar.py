"""
The collision warning on real crashes and near-misses (Nexar dashcam collision
prediction, https://arxiv.org/abs/2503.03848).

    python scripts/evaluate_nexar.py --prepare train     # download, run the networks, ~6 h on an M3 Pro
    python scripts/evaluate_nexar.py --prepare test      # ~5 h
    python scripts/train_crash_risk.py                   # choose and train the crash-risk model
    python scripts/evaluate_nexar.py                     # score the test clips, once

--prepare needs access to the dataset on Hugging Face (accept its licence there,
then `hf auth login`). Videos are fetched a few at a time and deleted once the
networks have run; what they gave is kept in <root>/perception. A clip that is
already there is skipped, so an interrupted run carries on where it stopped.

The plan, written before any clip was scored:

 1. The warning as the demo runs it. A clip's score is the highest 1/TTC of the
    object the warning is about, over the clip's last second; 0 if nothing in the
    lane is closing. Reported: the challenge's mean AP, and how often the warning
    was on in the last 3 s, for clips that end in an event and for normal ones.
 2. Changes are chosen on the training videos only, by cross-validated mean AP,
    with each video cut where the challenge cuts its test clips.
 3. The test clips are scored once, with the warning as it is and with the
    chosen version. Both numbers are published, whatever they are.
"""
import argparse
import csv
import json
import os
import queue
import shutil
import sys
import threading
import time

from datetime import datetime, timezone

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.kitti_fcw import perceive_frames
from evaluation.nexar import (TIMES_TO_EVENT_S, average_precision, confidence_interval, frame_numbers,
                              mean_average_precision, pretend_events, read_frames, read_metadata, still_frames)

REPO = 'nexar-ai/nexar_collision_prediction'
FOLDERS = {'train': ('train',), 'test': ('test-public', 'test-private')}
AHEAD = 6                    # videos waiting on disk
MIN_FREE_GB = 4
STILL_WIDTH = 960


def clips(root, split):
    """[{id, file, positive, folder, ...metadata}], events and normal driving in turn."""
    out = []
    for folder in FOLDERS[split]:
        both = []
        for kind in ('positive', 'negative'):
            rows = read_metadata(os.path.join(root, folder, kind, 'metadata.csv'))
            both.append([dict(r, id=r['file_name'][:-4], file=f"{folder}/{kind}/{r['file_name']}",
                              folder=folder, positive=kind == 'positive') for r in rows])
        for i in range(max(map(len, both))):
            out += [rows[i] for rows in both if i < len(rows)]
    return out


def fetch(root, todo, ready):
    """Downloads the videos one after another into <root>/videos, into the queue."""
    from huggingface_hub import hf_hub_download
    for c in todo:
        for attempt in range(6):
            try:
                if shutil.disk_usage(root).free < MIN_FREE_GB * 1e9:
                    raise OSError(f'less than {MIN_FREE_GB} GB free on the disk')
                ready.put((c, hf_hub_download(REPO, c['file'], repo_type='dataset',
                                              local_dir=os.path.join(root, 'videos'))))
                break
            except Exception as e:
                print(f"  {c['id']}: {type(e).__name__}: {str(e)[:120]}", flush=True)
                time.sleep(20 * (attempt + 1))
        else:
            ready.put((c, None))
    ready.put(None)


def ahead(items, n=24):
    """The same items, produced in a second thread: decoding while the GPU works."""
    q = queue.Queue(maxsize=n)

    def work():
        try:
            for x in items:
                q.put((x, None))
            q.put((None, StopIteration()))
        except Exception as e:
            q.put((None, e))
    threading.Thread(target=work, daemon=True).start()
    while True:
        x, end = q.get()
        if isinstance(end, StopIteration):
            return
        if end is not None:
            raise end
        yield x


def stills_dir(root, split, clip_id):
    return os.path.join(root, 'stills', split, clip_id)


def save_stills(path, numbers, folder):
    """A few of a clip's analysed frames as JPEGs, evenly spread."""
    pick = [numbers[i] for i in still_frames(len(numbers))]
    tmp = folder + '.tmp'
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    for i, rgb in enumerate(read_frames(path, pick)):
        h, w = rgb.shape[:2]
        if w > STILL_WIDTH:
            rgb = cv2.resize(rgb, (STILL_WIDTH, round(h * STILL_WIDTH / w)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(tmp, f'{i}.jpg'), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    shutil.rmtree(folder, ignore_errors=True)
    os.replace(tmp, folder)


def analysed_frames(c, path, split, positives):
    """The frames of a video that are analysed, their spacing, and the clip's event and alert times."""
    cap = cv2.VideoCapture(path)
    n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    event, alert, end = c['time_of_event'], c['time_of_alert'], None
    if split == 'train':
        if not c['positive']:
            (event, alert), = pretend_events([n / fps], positives, seed=int(c['id']))
        end = event - TIMES_TO_EVENT_S[0]
    numbers, dt = frame_numbers(n, fps, end)
    return numbers, dt, numbers[0] / fps, (event, alert)


def missing_stills(root, split, workers=3):
    """Fetches again the videos of clips saved without stills, keeps those and deletes the video."""
    everything = clips(root, split)
    positives = [(c['time_of_event'], c['time_of_alert'], 40.0) for c in everything if c['positive']]
    todo = [c for c in everything if not os.path.isdir(stills_dir(root, split, c['id']))
            and os.path.exists(os.path.join(root, 'perception', split, c['id'] + '.npz'))]
    print(f'{split}: {len(todo)} clips without stills', flush=True)
    ready, t0 = queue.Queue(maxsize=AHEAD), time.time()
    for k in range(workers):
        threading.Thread(target=fetch, args=(root, todo[k::workers], ready), daemon=True).start()
    done, ended, failed = 0, 0, []
    while ended < workers:
        item = ready.get()
        if item is None:
            ended += 1
            continue
        c, path = item
        try:
            save_stills(path, analysed_frames(c, path, split, positives)[0], stills_dir(root, split, c['id']))
            os.remove(path)
        except Exception as e:
            failed.append(c['id'])
            print(f"  {c['id']}: {type(e).__name__}: {str(e)[:160]}", flush=True)
        done += 1
        if done % 50 == 0 or done == len(todo):
            print(f'  stills {done}/{len(todo)}, {(time.time() - t0) / done:.1f} s a clip', flush=True)
    print(f'{split}: stills done, {len(failed)} failed {failed}', flush=True)


def prepare(root, split, limit=None):
    """Runs the networks on every clip of a split that is not saved yet."""
    from inference.engine import DriveEngine

    cache = os.path.join(root, 'perception', split)
    everything = clips(root, split)
    todo = [c for c in everything[:limit] if not os.path.exists(os.path.join(cache, c['id'] + '.npz'))]
    print(f'{split}: {len(everything)} clips, {len(todo)} to do', flush=True)
    if not todo:
        return
    engine = DriveEngine()
    ready = queue.Queue(maxsize=AHEAD)
    threading.Thread(target=fetch, args=(root, todo, ready), daemon=True).start()
    positives = [(c['time_of_event'], c['time_of_alert'], 40.0) for c in everything if c['positive']]
    t0, done, failed = time.time(), 0, []
    while (item := ready.get()) is not None:
        c, path = item
        if path is None:
            failed.append(c['id'])
            continue
        try:
            numbers, dt, first, times = analysed_frames(c, path, split, positives)
            save_stills(path, numbers, stills_dir(root, split, c['id']))
            perceive_frames(engine, ahead(read_frames(path, numbers)), os.path.join(cache, c['id'] + '.npz'), dt=np.array(dt),
                            event=np.array([np.nan if v is None else v for v in times], float), first=np.array(first))
        except Exception as e:
            print(f"  {c['id']}: {type(e).__name__}: {str(e)[:160]}", flush=True)
            failed.append(c['id'])
        finally:
            os.remove(path)
        done += 1
        if done % 25 == 0 or done == 6 or done == len(todo):
            per = (time.time() - t0) / done
            print(f'  {done}/{len(todo)}, {per:.1f} s a clip, {per * (len(todo) - done) / 3600:.1f} h left, '
                  f'{shutil.disk_usage(root).free / 1e9:.0f} GB free', flush=True)
    print(f'{split}: done, {len(failed)} failed {failed}', flush=True)


def source_videos(root):
    """{test clip id: id of the video it was cut from}: up to three clips each."""
    with open(os.path.join(root, 'time_to_accident_test_map.csv'), newline='') as f:
        rows = list(csv.reader(f))[1:]
    return {clip: row[0] for row in rows for clip in row if clip}


def score_test(root, out):
    """The test clips, once: the warning as it is and the crash-risk model."""
    from inference.crash_risk import MODEL_PATH, score_trees
    from scripts.train_crash_risk import matrix, measurements

    path = os.path.join(out, 'nexar_test.json')
    if os.path.exists(path):
        sys.exit(f'{path} exists: the test clips are scored once')
    rows = measurements(root, 'test')
    expected = len(clips(root, 'test'))
    if len(rows) != expected:
        sys.exit(f'{len(rows)} of {expected} test clips are ready')
    with open(MODEL_PATH) as f:
        model = json.load(f)
    video, usage = source_videos(root), {}
    with open(os.path.join(root, 'solution.csv'), newline='') as f:
        for r in csv.DictReader(f):
            usage[r['id']] = r['Usage']
    y, t = np.array([r['positive'] for r in rows]), np.array([r['time_to_event'] for r in rows])
    part = np.array([usage[r['id']] for r in rows])
    X = matrix(rows, model['names'])
    scores = {'warning': np.array([r['urgency'] for r in rows]),
              'tallest_vehicle': X[:, model['names'].index('tallest_now')],
              'crash_risk': np.array([score_trees(model, x) for x in X])}
    warned = np.array([r['warned'] for r in rows])

    def rates(on):
        return {'normal_clips': float(on[~y].mean()),
                'events': {k: float(on[y & (t == k)].mean()) for k in TIMES_TO_EVENT_S}}

    res = {'generated': datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC'), 'clips': len(rows),
           'videos': len({video[r['id']] for r in rows}), 'scores': {}, 'caught': {'warning': rates(warned)}}
    for name, s in scores.items():
        ap, mean = mean_average_precision(y, s, t)
        res['scores'][name] = {
            'ap': ap, 'mean_ap': mean, 'interval': confidence_interval(y, s, t, [video[r['id']] for r in rows]),
            'all_clips_together': average_precision(y, s),
            **{k.lower(): mean_average_precision(y[part == k], s[part == k], t[part == k])[1]
               for k in ('Public', 'Private')}}
    for name, limit in model['thresholds'].items():
        res['caught'][f'crash risk, {name}'] = rates(scores['crash_risk'] > limit)
    normal = [r for r in rows if not r['positive'] and r['time_to_event'] == TIMES_TO_EVENT_S[0]]
    hours = sum(r['seconds'] for r in normal) / 3600
    res['normal_driving'] = {'hours': hours, 'warnings_per_hour': sum(r['episodes'] for r in normal) / hours}
    os.makedirs(out, exist_ok=True)
    with open(path, 'w') as f:
        json.dump(res, f, indent=1)
    with open(path[:-5] + '.md', 'w') as f:
        f.write(to_markdown(res))
    with open(os.path.join(root, 'test_scores.csv'), 'w') as f:
        f.write('id,score\n' + ''.join(f"{r['id']},{s}\n" for r, s in zip(rows, scores['crash_risk'])))
    print(to_markdown(res))


def to_markdown(r):
    names = {'warning': 'The collision warning (highest 1/TTC in the last second)',
             'tallest_vehicle': 'Height of the tallest vehicle', 'crash_risk': 'Crash-risk model'}
    L = ['# Real crashes and near-misses: the Nexar test clips', '',
         f"Generated {r['generated']} by `scripts/evaluate_nexar.py`. {r['clips']} clips of about 10 s from {r['videos']} "
         'videos. Half end 0.5, 1 or 1.5 s before a collision or a close call, half are normal driving. The model was '
         'chosen and trained on the training videos; these clips were scored once.', '', '## Average precision', '',
         '| | Mean | 95% interval | 0.5 s before | 1 s | 1.5 s | Public half | Private half | All clips together |',
         '|---|---|---|---|---|---|---|---|---|']
    for k, v in r['scores'].items():
        L.append(f"| {names[k]} | **{v['mean_ap']:.3f}** | {v['interval'][0]:.3f} to {v['interval'][1]:.3f} | "
                 + ' | '.join(f'{x:.3f}' for x in v['ap'].values())
                 + f" | {v['public']:.3f} | {v['private']:.3f} | {v['all_clips_together']:.3f} |")
    L += ['', '## Events caught', '', 'Thresholds are from the training videos.', '',
          '| | Normal clips set off | Events caught 0.5 s before | 1 s | 1.5 s |', '|---|---|---|---|---|']
    for k, v in r['caught'].items():
        name = 'The warning, on in the last 3 s' if k == 'warning' else k[0].upper() + k[1:]
        L.append(f"| {name} | {v['normal_clips']:.0%} | " + ' | '.join(f'{x:.0%}' for x in v['events'].values()) + ' |')
    n = r['normal_driving']
    L += ['', f"The warning came on {n['warnings_per_hour']:.0f} times an hour in the normal clips ({60 * n['hours']:.0f} "
          'min). These were recorded because the car braked hard or sped up suddenly, so they are not ordinary driving.', '']
    return '\n'.join(L)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', default='data/nexar')
    ap.add_argument('--out', default='results/crash_prediction')
    ap.add_argument('--prepare', choices=('train', 'test'))
    ap.add_argument('--stills', choices=('train', 'test'), help='only fetch the stills of clips saved without them')
    ap.add_argument('--limit', type=int, help='only the first N clips of the split')
    a = ap.parse_args()
    if a.stills:
        missing_stills(a.root, a.stills)
    elif a.prepare:
        prepare(a.root, a.prepare, a.limit)
    else:
        score_test(a.root, a.out)
