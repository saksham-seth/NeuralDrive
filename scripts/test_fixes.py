import os, sys
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from inference.engine import DriveEngine, _preprocess
from inference.fcw import ForwardCollisionWarning

def run():
    print("=== Step 12 Tests ===\n")

    # 1. Aspect ratio preprocessing
    print("1. Preprocessing aspect ratio tests")
    # Portrait 9:16 (phone in vertical)
    portrait = np.random.randint(0, 255, (1920, 1080, 3), dtype=np.uint8)
    t, r = _preprocess(portrait)
    assert t.shape == (1, 3, 256, 512), f"Portrait -> wrong shape: {t.shape}"
    print(f"   Portrait 1920x1080 -> model input: {list(t.shape)} OK")

    # Landscape 16:9 (standard dashcam)
    landscape = np.random.randint(0, 255, (1080, 1920, 3), dtype=np.uint8)
    t, r = _preprocess(landscape)
    assert t.shape == (1, 3, 256, 512), f"Landscape -> wrong shape: {t.shape}"
    print(f"   Landscape 1080x1920 -> model input: {list(t.shape)} OK")

    # 4:3 GoPro
    gopro = np.random.randint(0, 255, (2160, 2880, 3), dtype=np.uint8)
    t, r = _preprocess(gopro)
    assert t.shape == (1, 3, 256, 512), f"GoPro -> wrong shape: {t.shape}"
    print(f"   4:3 2880x2160 -> model input: {list(t.shape)} OK")

    # 2. Forward-collision warning
    print("\n2. Forward-collision warning")
    fcw = ForwardCollisionWarning()
    clear = fcw.update([], 0.0)['level']
    print(f"   No objects: {clear} (expected clear)")
    assert clear == 'clear'

    # A close car that is not closing is not a warning; one closing at TTC 2 s (both cues) is
    parked = [{'world_x': 0.5, 'world_z': 8.0, 'class_name': 'car', 'range_valid': True, 'ttc_s': None}]
    closing = [dict(parked[0], ttc_s=2.0, ttc_scale_s=2.0)]   # both cues agree
    print(f"   Car at 8 m, not closing: {fcw.update(parked, 0.1)['level']} (expected clear)")
    assert fcw.update(parked, 0.1)['level'] == 'clear'
    print(f"   Car at 8 m, TTC 2 s: {fcw.update(closing, 0.2)['level']} (expected warning)")
    assert fcw.update(closing, 0.2)['level'] == 'warning'

    print("\n3. Tracker box smoothing (Kalman)")
    from models.prediction.tracker import Tracker
    tracker = Tracker()
    # Two frames: box moves 10px right
    det1 = {'box': [100, 50, 200, 150], 'class_id': 2, 'class_name': 'car',
             'confidence': 0.8, 'world_x': 0.0, 'world_z': 20.0}
    det2 = {'box': [110, 50, 210, 150], 'class_id': 2, 'class_name': 'car',
             'confidence': 0.8, 'world_x': 0.0, 'world_z': 19.5}
    r1 = tracker.update([det1])
    r2 = tracker.update([det2])
    # The Kalman update lands between the prediction (100) and the measurement (110)
    smoothed_x1 = r2[0]['box'][0]
    print(f"   Box moved from x1=100 to 110. Smoothed x1={smoothed_x1} (expected between 100 and 110)")
    assert 100 <= smoothed_x1 <= 110, "box smoothing not working"

    print("\n=== Step 12 passed ===")
    print("Run 'python demo/app.py' to test the full demo.")

if __name__ == "__main__":
    run()