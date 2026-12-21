import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from models.prediction.tracker    import Tracker
from models.prediction.trajectory import TrajectoryPredictor


def run():

    # --- Test the tracker ---
    print("=== Testing Tracker ===")

    tracker = Tracker()

    # Simulate a car driving from right side of frame to left side over 10 frames.
    # Box slowly moves left each frame (x1 and x2 decrease).
    # We expect the tracker to give this box the SAME track ID every frame.
    track_ids_seen = []

    for frame in range(10):
        offset = frame * 5    # box moves 5 pixels left per frame
        x1, y1, x2, y2 = 200 - offset, 100, 260 - offset, 150
        det = {
            'box':        [x1, y1, x2, y2],
            'class_id':   2, 'class_name': 'car',
            'confidence': 0.85,
            'world_x':    -1.0 + frame * 0.2,   # drifting laterally
            'world_z':    20.0 - frame * 0.5,   # coming closer
        }
        results = tracker.update([det])
        track_ids_seen.append(results[0]['track_id'])
        print(f"  Frame {frame:2d}: box=({x1},{y1},{x2},{y2})  track_id={results[0]['track_id']}")

    # All frames should have the same track ID
    assert len(set(track_ids_seen)) == 1, \
        f"Expected one consistent track ID, got: {set(track_ids_seen)}"
    print(f"  Track ID stayed consistent: {track_ids_seen[0]}")

    # Simulate a new object appearing while the first is still tracked
    tracker_2 = Tracker()
    # Frame 0: one car
    r0 = tracker_2.update([{'box': [100, 50, 180, 120], 'class_id': 2, 'class_name': 'car',
                             'confidence': 0.9, 'world_x': -3.0, 'world_z': 25.0}])
    # Frame 1: same car + a new pedestrian
    r1 = tracker_2.update([
        {'box': [105, 52, 185, 122], 'class_id': 2, 'class_name': 'car',
         'confidence': 0.88, 'world_x': -2.9, 'world_z': 24.5},
        {'box': [350, 100, 380, 200], 'class_id': 0, 'class_name': 'person',
         'confidence': 0.75, 'world_x':  5.0, 'world_z': 15.0},
    ])
    # A new object is confirmed when it is seen a second time
    r1 = tracker_2.update([
        {'box': [110, 54, 190, 124], 'class_id': 2, 'class_name': 'car',
         'confidence': 0.88, 'world_x': -2.8, 'world_z': 24.0},
        {'box': [352, 100, 382, 200], 'class_id': 0, 'class_name': 'person',
         'confidence': 0.75, 'world_x':  5.0, 'world_z': 15.0},
    ])
    ids_frame1 = {d['class_id']: d['track_id'] for d in r1}
    print(f"  Two objects: car track={ids_frame1[2]}, person track={ids_frame1[0]}")
    assert ids_frame1[2] == r0[0]['track_id'], "Car track ID changed unexpectedly"
    assert ids_frame1[0] != ids_frame1[2],     "Car and person got same track ID"
    print("  Tracker tests passed.")

    # --- Test the trajectory predictor ---
    print("\n=== Testing TrajectoryPredictor ===")

    predictor = TrajectoryPredictor(n_hypotheses=5, n_future_steps=12, dt=0.5)

    # Simulate a car moving forward at roughly 10 m/s with slight lateral drift
    history = [(i * 0.2, 30.0 - i * 0.5) for i in range(10)]
    # x drifts from 0 to 1.8m, z decreases from 30 to 25.5m (approaching)

    trajectories = predictor.predict(history)

    print(f"  Number of hypotheses : {len(trajectories)}  (expected {predictor.K})")
    print(f"  Steps per hypothesis : {trajectories[0].shape[0]}  (expected {predictor.T})")
    print(f"  Shape of each array  : {trajectories[0].shape}  (expected ({predictor.T}, 2))")

    assert len(trajectories) == predictor.K
    assert trajectories[0].shape == (predictor.T, 2)

    # The hypotheses should fan out over time (uncertainty grows)
    spread_at_step_1  = predictor.uncertainty_at_step(trajectories, 0)
    spread_at_step_12 = predictor.uncertainty_at_step(trajectories, 11)
    print(f"  Spread at step 1  : {spread_at_step_1:.4f} m")
    print(f"  Spread at step 12 : {spread_at_step_12:.4f} m")
    assert spread_at_step_12 >= spread_at_step_1, \
        "Uncertainty should grow or stay the same over time"
    print("  Trajectory predictor tests passed.")

    # Quick sanity: test with very short history (edge case)
    one_point = [(0.0, 20.0)]
    trajs_short = predictor.predict(one_point)
    assert len(trajs_short) == predictor.K
    print("  Short history edge case: passed.")

    print("\nSteps 6 and 7 passed.")


if __name__ == "__main__":
    run()