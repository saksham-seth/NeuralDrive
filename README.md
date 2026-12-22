# NeuralDrive

**Forward-collision warning from a single dashcam.** NeuralDrive detects and tracks road users,
works out how far away they are from the geometry of the road, and warns when the time to
collision gets short. Distance, time to collision and the warning itself are each measured
against ground truth on public driving datasets.

**[Try the live demo](https://huggingface.co/spaces/saksham-seth/neuraldrive)**: open a sample, or upload a clip of your own.

[![tests](https://github.com/saksham-seth/NeuralDrive/actions/workflows/tests.yml/badge.svg)](https://github.com/saksham-seth/NeuralDrive/actions/workflows/tests.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](pyproject.toml)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

[![The demo: footage with the lane and distances drawn in, the same road in 3D, and a sign that turns from green to yellow to red](docs/assets/demo.gif)](https://huggingface.co/spaces/saksham-seth/neuraldrive)

*Closing on a slower car: caution under 4 s to collision, warning at 2.5 s.*

## Results

| What | Result | Tested on | Object boxes |
|---|---|---|---|
| **Distance to vehicles** | 6.8% / 7.2% / 11.7% / 18.4% median error at 0–10 / 10–20 / 20–40 / 40+ m | Cityscapes 3D, 1,470 vehicles (95% detected) | from the detector |
| | 4.4% / 5.2% / 7.4% / 11.7% at the same distances | KITTI, 13,749 vehicles | labelled |
| **90% distance intervals** | contain the true distance 91.2% of the time | Cityscapes 3D, three cities not used for calibration | from the detector |
| **Time to collision** | 10% / 16% / 19% median error at 0–2 / 2–4 / 4–8 s | KITTI tracking, 21 drives, all closing vehicles | from the detector |
| | 15% / 24% / 14% for vehicles in the lane | same | from the detector |
| | 9% / 12% / 16% for all closing vehicles | same | labelled |
| **Collision warning** | catches 23 of 26 events, with 13 false warnings in 13.3 minutes | KITTI tracking | from the detector |
| | catches the same number, with 6 false warnings | same | labelled |
| **Tracking** | cars 70.3 HOTA, 79.6 MOTA; pedestrians 48.3 HOTA, 41.7 MOTA | KITTI tracking, middle 2:1 of the image | from the detector |
| **Detection** | 31.4 AP, 47.9 AP50 with no training on the dataset | Cityscapes, 500 images | from the detector |

Two things to know when reading these numbers:

- **Distances assume the camera's field of view is known.** Its height and horizon are estimated
  from the traffic in the video. Guessing the field of view barely changes time to collision.
- **"From the detector" means the system found the objects in the images itself**, as it does in the
  demo. "Labelled" swaps the detector for the dataset's own boxes, which shows how much of the error
  comes from the geometry, tracking and warning logic alone.

Protocols, full tables and ablations are in **[docs/EVALUATION.md](docs/EVALUATION.md)**.

## How it works

![Pipeline from video frame to detector, distance, tracker, time to collision and warning, with what each stage was measured on](docs/assets/architecture.png)

**Distance comes from geometry.** A single image has no absolute scale, so a depth network can
only guess it. The road supplies it instead. An object standing on a flat road touches it at image
row `y`, and its distance follows from the focal length `f`, the camera height `h` and the horizon
row `v`:

```
Z = f · h / (y − v)
```

**The camera calibrates itself.** Cars have a known typical height, so each detected car links its
box height to its position below the horizon. A robust line fit through many cars gives the
horizon, the camera height and how far the camera is tilted sideways, without a calibration target.

**Time to collision is measured twice.** One estimate divides distance by closing speed, from a
Kalman filter on each object's position. The other uses only how fast the object's box grows, which
needs no camera parameters at all. The system warns only when both are short.

**Distances come with calibrated intervals.** Split conformal prediction turns errors measured on
KITTI and Cityscapes into 90% intervals, which are then checked on cities left out of the calibration.

## What the evaluation revealed

- **Nearby cars read about 15% too far.** A detector's box ends at the lowest *visible* point,
  which sits behind the bumper. The gap turned out to be a fixed distance per vehicle class (0.69 m
  for cars). Correcting for it, with values fitted on training cities only, cut the error under
  10 m from 14.5% to 6.8% on validation cities.
- **Dashcams are not mounted level.** On a sample clip, far cars on one side came out 0.8 m tall at
  the distance shown, because the camera was tilted by 2.3°. Fitting the tilt from the same car boxes
  cut the error beyond 40 m on KITTI from 15.2% to 11.7%. Against KITTI's 3D labels, the fitted tilt had
  the right sign in 19 of the 21 drives where it could be checked, with a median error of 0.4°.
- **Intervals calibrated on one camera fail on another.** Calibrated on KITTI alone, the 90%
  intervals covered only 80% of vehicles on Cityscapes. Calibrating on both cameras, and keeping
  the wider of the two results, brought that to 91.2%.
- **Box growth beats distance for time to collision.** On labelled boxes its median error is 4–5%
  below 4 s, against 17–22% for distance over closing speed. Requiring both cues still pays off:
  with detector-like noise, false warnings fall to 12, from 23 with distance alone and 17 with box
  growth alone, and all three catch 23 of the 26 events.
- **The real detector adds false warnings.** It catches as many events as the labelled boxes do, but
  false warnings went from 6 to 22. The largest group, nine of them, were cars or people partly
  hidden behind something else: the box holds only the visible part, so it ends too high and grows as
  more comes into view, which looks like an approach. Setting such boxes aside, with thresholds
  chosen on Cityscapes, brought the 22 down to 18 without losing an event.
- **Weak detections kept false tracks alive.** ByteTrack uses low-score boxes to carry a track through
  gaps. Here they often kept it on a road sign, a beacon or a shop display instead of a person. Leaving
  them out was chosen on half of the KITTI drives. On the other half it cut false warnings from 11 to 9
  and raised pedestrian MOTA from 31 to 47.
- **Hidden wheels break the geometry.** When a wall or hedge hides a car's wheels, its box ends too
  high and the car reads too far away. These are 2.2% of vehicles, with a median error of 25%
  against 11% for the rest. Segmentation now flags them, and the tracker ignores their distance.

![Estimated against true time to collision on KITTI tracking, for distance over closing speed, box growth, and both combined](docs/assets/ttc_kitti.png)

*"Range rate" is distance over closing speed and "box expansion" is box growth. The dashed line is a perfect estimate.*

## Pretrained parts and original work

| Pretrained, used as is | Built in this repository |
|---|---|
| D-FINE-M (detection) | Road-plane distance, online self-calibration, contact-point correction |
| SegFormer-B2 (segmentation) | Tracker with Kalman filters on position and box size |
| MiDaS-small (depth view, display only) | Two-cue time to collision and the warning logic |
| | Conformal distance intervals |
| | Evaluation on Cityscapes, Cityscapes 3D, KITTI and KITTI tracking |
| | Web demo (canvas drawing and 3D view in plain JavaScript), and a FastAPI + Celery + Postgres [batch service](platform/README.md) |

A custom EfficientNet-B3 + FPN network was also trained here on Cityscapes, jointly for
segmentation and detection. It reaches 58.5 mIoU and 8.6 AP. The pretrained detector scored
31.4 AP on the same test, so the pipeline uses that one and keeps the custom model as a baseline.

## Limitations

- **False warnings are far too frequent for a product.** 13 in 13.3 minutes is about 60 an hour, and
  four in ten of the warnings shown are false.
- **Lens distortion is not corrected.** A wide-angle lens shrinks what is near the sides of the picture,
  so a car crossing towards the middle seems to approach. The suburban clip in the demo shows one false
  warning of this kind. KITTI and Cityscapes are published without distortion and do not show it.
- **KITTI contains no actual near-collisions.** Its 26 events are moments in normal traffic when
  something in the lane is within 2.5 s at constant speed.
- **Without the field of view, distances are only relative.** The default guess of 90° reads 13%
  short on KITTI and 55% short on Cityscapes, so the demo hides the intervals until it is given.
- **Intervals can fall short on a new camera.** Coverage ranged from 70% to 97% across held-out
  KITTI recording days.
- **The road is assumed flat.** Hills and hard braking shift the horizon faster than the
  calibration follows.
- **People are tracked much less reliably than cars.** About three in ten of the person boxes match no
  labelled pedestrian.
- **It runs offline**, at about 0.22 s per frame on an Apple M3 Pro.

## Try it

The [live demo](https://huggingface.co/spaces/saksham-seth/neuraldrive) runs on a free shared GPU and
may need a minute to wake up. To run it yourself:

```bash
git clone https://github.com/saksham-seth/NeuralDrive.git
cd NeuralDrive
pip install -e ".[demo]"
python demo/app.py          # http://localhost:7860
```

Pretrained weights download on the first run. Switch between the footage and its
segmentation, depth or uncertainty, point at a car for its distance and speed, and drag the 3D road to
look around:

![A suburban street in the demo, coloured by its segmentation, with the same road in 3D beside it](docs/assets/demo.jpg)

*The sample clips come without camera data, so their distances assume a 90° field of view.*

From Python:

```python
from inference.engine import DriveEngine

engine = DriveEngine(hfov_deg=90)           # horizontal field of view, or None
engine.reset(frame_dt=1 / 10)               # once per video: seconds between frames
result = engine.process_frame(rgb_frame)    # H×W×3 uint8 RGB
print(result["fcw"]["level"], result["fcw"]["ttc_s"])
for d in result["detections"]:
    print(d["class_name"], d["world_z"], d["range_interval_m"], d["ttc_s"])
```

## Reproduce the results

Every accuracy figure above comes from a script in [`scripts/`](scripts) whose output is saved in
[`results/`](results). After [downloading the datasets](docs/EVALUATION.md#reproducing):

```bash
python scripts/evaluate_cityscapes3d.py       # distance, end to end
python scripts/evaluate_kitti.py              # distance, KITTI
python scripts/calibrate_range_intervals.py   # distance intervals
python scripts/evaluate_kitti_ttc.py          # time to collision and warning, labelled boxes
python scripts/evaluate_kitti_fcw.py          # the same with the detector
python scripts/evaluate_kitti_tracking.py     # tracking (after the line above)
python scripts/evaluate.py                    # detection and segmentation
```

Tests run on every push: `pip install -e ".[demo,platform,dev]" && pytest`.

## Repository

| Folder | Contents |
|---|---|
| `models/` | Geometry, tracker, intervals, model wrappers, custom network |
| `inference/` | Per-frame pipeline, collision warning, video processing |
| `evaluation/`, `scripts/`, `results/` | Metrics, evaluation scripts and their saved outputs |
| `training/`, `data/` | Training of the custom network, Cityscapes loading |
| `demo/`, `visualization/` | Web app and rendering |
| `platform/` | Batch-processing service |
| `tests/` | Unit tests |

## License

Code is under the [MIT license](LICENSE). SegFormer's weights are under NVIDIA's non-commercial
license, and the datasets have their own terms. References are listed in
[docs/EVALUATION.md](docs/EVALUATION.md#references).
