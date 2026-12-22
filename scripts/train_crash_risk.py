"""
Trains the crash-risk model (inference/crash_risk.py) on the Nexar training
videos and saves it as models/crash_risk.json.

    python scripts/evaluate_nexar.py --prepare train     # once, hours
    python scripts/train_crash_risk.py                   # ~10 min

Every video is cut 0.5, 1 and 1.5 s before its event, as the challenge cuts its
test clips. The model family and its size are chosen by five-fold
cross-validation over whole videos (three different splits, averaged) on the
challenge's score. The list below was fixed before the training set was
complete. The test clips are not touched here.

Writes results/crash_prediction/training.{json,md}.
"""
import argparse
import json
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.nexar import (TIMES_TO_EVENT_S, clip_measurements, confidence_interval, mean_average_precision,
                              stills_folder)
from inference.crash_risk import MODEL_PATH, score_trees
from scripts.evaluate_nexar import clips

FOLDS, SPLITS = 5, 3
RATE = 0.05
SIZES = [(depth, trees) for depth in (2, 3, 4) for trees in (120, 250, 400)]


def boosting(depth, trees):
    from sklearn.ensemble import GradientBoostingClassifier
    return GradientBoostingClassifier(n_estimators=trees, max_depth=depth, learning_rate=RATE, subsample=0.6,
                                      min_samples_leaf=10, max_features=0.4, random_state=0)


def logistic():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import QuantileTransformer
    return make_pipeline(QuantileTransformer(n_quantiles=50), LogisticRegression(C=0.1, max_iter=2000))


def forest():
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(400, min_samples_leaf=5, random_state=0)


def candidates():
    out = {'logistic regression': (logistic, ()), 'random forest': (forest, ())}
    return out | {f'boosted trees, depth {d}, {n} trees': (boosting, (d, n)) for d, n in SIZES}


def measurements(root, split, workers=5):
    """[{id, positive, time_to_event, measured, urgency, warned, ...}] for every
    saved clip; kept in <root>/measurements_<split>.pkl, new clips are added."""
    path = os.path.join(root, f'measurements_{split}.pkl')
    have = pickle.load(open(path, 'rb')) if os.path.exists(path) else {}
    todo = []
    for c in clips(root, split):
        file = os.path.join(root, 'perception', split, c['id'] + '.npz')
        if c['id'] not in have and os.path.exists(file) and os.path.isdir(stills_folder(file)):
            todo.append((c, file, [float(c['time_to_accident'])] if split == 'test' else None))
    if todo:
        with ProcessPoolExecutor(workers) as pool:
            rows = pool.map(clip_measurements, [f for _, f, _ in todo], [t for _, _, t in todo], chunksize=6)
            for (c, _, _), r in zip(todo, rows):
                have[c['id']] = [dict(x, id=c['id'], positive=c['positive']) for x in r]
        with open(path, 'wb') as f:
            pickle.dump(have, f)
    return [r for i in sorted(have) for r in have[i]]


def matrix(rows, names):
    return np.array([[r['measured'][k] for k in names] for r in rows])


def held_out(job):
    """Scores of the videos in one fold from a model fitted on the others."""
    make, args, X, y, fold, k = job
    return make(*args).fit(X[fold != k], y[fold != k]).predict_proba(X[fold == k])[:, 1]


def cross_validate(pool, make, args, X, y, ids):
    videos, out = np.unique(ids), np.zeros(len(y))
    jobs, where = [], []
    for s in range(SPLITS):
        of = dict(zip(np.random.default_rng(s).permutation(videos), np.arange(len(videos)) % FOLDS))
        fold = np.array([of[i] for i in ids])
        jobs += [(make, args, X, y, fold, k) for k in range(FOLDS)]
        where += [fold == k for k in range(FOLDS)]
    for w, p in zip(where, pool.map(held_out, jobs)):
        out[w] += p / SPLITS
    return out


def export(model, names):
    """The fitted trees as plain lists, read by inference/crash_risk.score_trees."""
    prior = model.init_.class_prior_[1]
    trees = []
    for (t,) in model.estimators_:
        t = t.tree_
        trees.append({'feature': [int(i) if left != right else -1 for i, left, right
                                  in zip(t.feature, t.children_left, t.children_right)],
                      'threshold': [round(float(v), 6) for v in t.threshold], 'left': t.children_left.tolist(),
                      'right': t.children_right.tolist(), 'value': [round(float(v), 6) for v in t.value[:, 0, 0]]})
    return {'names': names, 'rate': model.learning_rate, 'start': float(np.log(prior / (1 - prior))), 'trees': trees}


def caught(rows, score, share_of_normal):
    """{time to event: (share of events, share of normal clips)} above the
    threshold that sets off this share of the normal clips; and the threshold."""
    y, t = np.array([r['positive'] for r in rows]), np.array([r['time_to_event'] for r in rows])
    limit = float(np.quantile(score[~y], 1 - share_of_normal))
    return {k: (float((score[y & (t == k)] > limit).mean()), float((score[~y & (t == k)] > limit).mean()))
            for k in TIMES_TO_EVENT_S}, limit


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', default='data/nexar')
    ap.add_argument('--out', default='results/crash_prediction')
    ap.add_argument('--workers', type=int, default=5)
    ap.add_argument('--dry-run', action='store_true', help='print the comparison, save nothing')
    a = ap.parse_args()

    rows = measurements(a.root, 'train', a.workers)
    names = list(rows[0]['measured'])
    X, y = matrix(rows, names), np.array([r['positive'] for r in rows])
    ids, t = np.array([r['id'] for r in rows]), np.array([r['time_to_event'] for r in rows])
    print(f'{len(set(ids))} videos, {len(rows)} clips, {len(names)} measurements', flush=True)

    scores = {'the warning as it is': np.array([r['urgency'] for r in rows]),
              'height of the tallest vehicle': X[:, names.index('tallest_now')]}
    with ProcessPoolExecutor(a.workers) as pool:
        for name, (make, args) in candidates().items():
            scores[name] = cross_validate(pool, make, args, X, y, ids)
    table = {}
    for name, s in scores.items():
        ap_, mean = mean_average_precision(y, s, t)
        table[name] = {'ap': ap_, 'mean_ap': mean}
        print(f'{name:40s} {mean:.3f}  ' + ' '.join(f'{v:.3f}' for v in ap_.values()), flush=True)
    best = max((n for n in candidates() if n.startswith('boosted')), key=lambda n: table[n]['mean_ap'])
    warned = np.array([r['warned'] for r in rows])
    as_it_is = float(warned[~y].mean())
    result = {'generated': datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC'), 'videos': len(set(ids)),
              'clips': len(rows), 'cross_validation': table, 'chosen': best,
              'interval': confidence_interval(y, scores[best], t, ids),
              'warning_as_it_is': {'normal_clips': as_it_is, 'events': {
                  k: float(warned[y & (t == k)].mean()) for k in TIMES_TO_EVENT_S}},
              'caught': {}}
    for label, share in (('as often as the warning', as_it_is), ('one normal clip in ten', 0.1),
                         ('one normal clip in twenty', 0.05)):
        by_time, limit = caught(rows, scores[best], share)
        result['caught'][label] = {'normal_clips': share, 'threshold': limit,
                                   'events': {k: v[0] for k, v in by_time.items()}}
    make, args = candidates()[best]
    model = make(*args).fit(X, y)
    saved = export(model, names)
    ours = np.array([score_trees(saved, x) for x in X[:200]])
    if np.abs(ours - model.predict_proba(X[:200])[:, 1]).max() > 1e-4:
        sys.exit('the exported trees do not reproduce the model')
    order = np.argsort(-model.feature_importances_)
    result['most_used'] = {names[i]: float(model.feature_importances_[i]) for i in order[:12]}
    print(json.dumps({k: v for k, v in result.items() if k != 'cross_validation'}, indent=1))
    if a.dry_run:
        return
    saved['thresholds'] = {k: v['threshold'] for k, v in result['caught'].items()}
    with open(MODEL_PATH, 'w') as f:
        json.dump(saved, f, separators=(',', ':'))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, 'training.json'), 'w') as f:
        json.dump(result, f, indent=1)
    with open(os.path.join(a.out, 'training.md'), 'w') as f:
        f.write(to_markdown(result))
    print(f'wrote {MODEL_PATH} ({os.path.getsize(MODEL_PATH) / 1e3:.0f} KB) and {a.out}/training.md')


def to_markdown(r):
    L = ['# Crash risk: choosing the model on the training videos', '',
         f"Generated {r['generated']} by `scripts/train_crash_risk.py`. {r['videos']} Nexar training videos, half ending "
         f"in a collision or a close call, cut into {r['clips']} clips as the challenge cuts its test set. Average "
         'precision, five-fold cross-validation over whole videos; the first two rows need no training.', '',
         '| | Mean AP | 0.5 s before | 1 s | 1.5 s |', '|---|---|---|---|---|']
    for name, v in r['cross_validation'].items():
        b = '**' if name == r['chosen'] else ''
        L.append(f"| {b}{name}{b} | {b}{v['mean_ap']:.3f}{b} | " + ' | '.join(f'{x:.3f}' for x in v['ap'].values()) + ' |')
    lo, hi = r['interval']
    w = r['warning_as_it_is']
    L += ['', f"Chosen: {r['chosen']} (95% interval of its mean AP {lo:.2f} to {hi:.2f}, over videos).", '',
          '## Events caught', '', '| | Normal clips set off | 0.5 s before | 1 s | 1.5 s |', '|---|---|---|---|---|',
          f"| The warning, on in the last 3 s | {w['normal_clips']:.0%} | "
          + ' | '.join(f'{v:.0%}' for v in w['events'].values()) + ' |']
    for label, v in r['caught'].items():
        L.append(f"| Crash risk, {label} | {v['normal_clips']:.0%} | "
                 + ' | '.join(f'{x:.0%}' for x in v['events'].values()) + ' |')
    L += ['', 'Most used measurements: ' + ', '.join(f'{k} {v:.0%}' for k, v in r['most_used'].items()) + '.', '']
    return '\n'.join(L)


if __name__ == '__main__':
    main()
